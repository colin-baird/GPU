// synth_probe_warp_scheduler — standalone fit probe (P43) for the §4.3 issue
// PAIR: one `warp_scheduler` and one `scoreboard`, wired to each other exactly
// as the composed machine wires them (the four faces of their contract: the
// scheduler's set/increment writes forward, the scoreboard's committed planes
// back) with every remaining face driven from harness registers.
//
// The wiring here is the synthesizable twin of `rtl/tb/warp_scheduler/
// ws_sb_pair.sv` — same instances, same internal wires, same TB-driven
// remainder. `rtl/core/issue_cluster.sv` (P44) is the node that carries it for
// real; this probe prices the pair ALONE, with no spine and no execution unit
// in the netlist, which is what makes its 0/0/0 storage gate a rule-2 check
// and its slack number attributable to the scan cone rather than to a
// neighbour.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE STORAGE, as a rule rather than a measurement: M10K == 0,
//      MLAB == 0, DSP == 0, EXACTLY. Neither unit instantiates an
//      `rtl/prim/` wrapper, and every structure in them is flops BY
//      CONSTRUCTION — the 256-bit pending plane, the three 8x8 counter
//      files, the 278-slot writeback bitmap, the per-warp scheduling bits —
//      because each is read associatively (all eight warps' state into one
//      conjunction per cycle), the shape a RAM cannot serve. A single MLAB
//      here therefore means the fitter inferred a memory out of one of them
//      behind the design's back: a rule-2 violation, and the gate is RED.
//
//   2. THE TIMING, as a HARD gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (leaf-unit policy, standard effort). The watch classes W1-W5 and the
//      ordered schedule-free remedies are pre-registered in expected.json.
//      The lead candidate is the widest cone in the tree that is not a
//      datapath: eight warps' full gate conjunction, evaluated in parallel,
//      resolved by one round-robin first-eligible encode, and steering the
//      128-bit bundle mux — all inside one cycle, because the sim's issue
//      decision is one cycle and the §4.7 offset set is anchored to it.
//
//   3. THE FABRIC PRICE of the issue stage, measured with no bracket. The
//      plan's honest prediction is ~1.1-1.3 K DUT flops; the ALM number is
//      what the reduction campaign will size against either way.
//
// HARNESS SHAPE — the standing probe rules (the P35/P40 idiom): shift-chain
// stimulus (one narrow control chain, one wide chain sliced disjointly across
// the head-entry and active-mask faces), a `dont_merge` input re-rank so the
// launches are parallel and freely placeable, a direct output capture rank
// with zero logic levels off the pins, and a two-level XOR fold a cycle
// later. EVERY output of BOTH units enters the capture rank — including the
// scoreboard planes, which the scheduler also consumes internally — so no pin
// is trimmable and no gate can read zero for the wrong reason.
//
// THE §8 PENDING PLANE HAS NO IN-PROBE READER. The issue stage's RAW/WAW
// gate reads the per-entry `hd*_pend_q` bits the instruction buffer maintains
// (`instr_buffer`'s header), and the buffer is one level out — so here the
// pend face is stimulus off the input rank and `pending_q` reaches only the
// capture rank, which is what keeps the scoreboard's plane in the netlist.
// That is the honest shape for this probe: the plane's real consumer is a
// neighbour, and P45/P46 price it where it lives.
//
// The backward inputs are driven from harness registers here. That is the
// honest stand-in for all of them, and exact for `wb_stall_q`: the freeze is
// REGISTERED backward, so its real driver IS a flop — one replica of
// `wb_arbiter`'s stall bank. `panic_issue_inhibit` and the two shadow clears
// are combinational at their real producers (`alu_unit`'s resolve rank), and
// P44 measures those at their real sources.
module synth_probe_warp_scheduler (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    // ---- geometry ----------------------------------------------------------
    // The shipped default shape, identical to `issue_cluster`'s: a mismatch
    // between the two probes' gate geometry would make their numbers
    // incomparable.
    localparam int unsigned NW       = issue_pkg::NUM_WARPS;      // 8
    localparam int unsigned WARP_W   = issue_pkg::WARP_W;         // 3
    localparam int unsigned DEST_W   = dispatch_pkg::DEST_W;      // 5
    localparam int unsigned NUM_REGS = dispatch_pkg::NUM_REGS;    // 32
    localparam int unsigned LANES    = dispatch_pkg::LANES;       // 32
    localparam int unsigned BUNDLE_W = dispatch_pkg::BUNDLE_W;    // 128
    localparam int unsigned IB_W     = issue_pkg::IB_ENTRY_W;     // 110
    localparam int unsigned OC_W     = issue_pkg::OUTCOME_W;      // 5
    localparam int unsigned OS_W     = issue_pkg::OUTSTANDING_W;  // 8
    localparam int unsigned PD_W     = issue_pkg::IB_PEND_W;      // 3

    localparam int unsigned GATHER_ENTRIES    = 4;
    localparam int unsigned LDST_FIFO_ENTRIES = issue_pkg::LDST_FIFO_ENTRIES;
    localparam int unsigned SMEM_FIFO_DEPTH   = issue_pkg::SMEM_FIFO_DEPTH;
    localparam int unsigned TENSOR_FIFO_DEPTH = issue_pkg::TENSOR_FIFO_DEPTH;
    localparam int unsigned COPY_FIFO_DEPTH   = issue_pkg::COPY_FIFO_DEPTH;
    localparam int unsigned LC_W              = 16;

    localparam int unsigned TSZ_W = $clog2(TENSOR_FIFO_DEPTH + 1);      // 8
    localparam int unsigned TPU_W = $clog2(TENSOR_FIFO_DEPTH + 1) + 1;  // 9
    localparam int unsigned CSZ_W = $clog2(COPY_FIFO_DEPTH + 1);        // 5
    localparam int unsigned CPU_W = $clog2(COPY_FIFO_DEPTH + 1) + 1;    // 6
    localparam int unsigned LSZ_W = $clog2(LDST_FIFO_ENTRIES + 1);      // 3
    localparam int unsigned LPU_W = $clog2(LDST_FIFO_ENTRIES + 1) + 1;  // 4
    localparam int unsigned SSZ_W = $clog2(SMEM_FIFO_DEPTH + 1);        // 3
    localparam int unsigned SCP_W = $clog2(SMEM_FIFO_DEPTH + 1) + 1;    // 4

    // ---- narrow stimulus: one control chain, disjoint slices per field -----
    localparam int unsigned F_HDV    = 0;
    localparam int unsigned F_HD1V   = F_HDV    + NW;
    localparam int unsigned F_BSC    = F_HD1V   + NW;
    localparam int unsigned F_RDZ    = F_BSC    + NW;
    localparam int unsigned F_RCH    = F_RDZ    + NW;
    localparam int unsigned F_RCC    = F_RCH    + NW;
    localparam int unsigned F_DEACTW = F_RCC    + NW;
    localparam int unsigned F_TSZ    = F_DEACTW + WARP_W;
    localparam int unsigned F_TPU    = F_TSZ    + TSZ_W;
    localparam int unsigned F_CSZ    = F_TPU    + TPU_W;
    localparam int unsigned F_CPU    = F_CSZ    + CSZ_W;
    localparam int unsigned F_LSZ    = F_CPU    + CPU_W;
    localparam int unsigned F_LPU    = F_LSZ    + LSZ_W;
    localparam int unsigned F_SSZ    = F_LPU    + LPU_W;
    localparam int unsigned F_SCP    = F_SSZ    + SSZ_W;
    localparam int unsigned F_PAR    = F_SCP    + SCP_W;
    localparam int unsigned F_CMTW   = F_PAR    + 2;
    localparam int unsigned F_CMTD   = F_CMTW   + WARP_W;
    localparam int unsigned F_TCW    = F_CMTD   + DEST_W;
    localparam int unsigned F_CCW    = F_TCW    + WARP_W;
    localparam int unsigned F_GDW    = F_CCW    + WARP_W;
    localparam int unsigned F_GXW    = F_GDW    + WARP_W;
    localparam int unsigned F_ERW    = F_GXW    + WARP_W;
    localparam int unsigned F_LCHW   = F_ERW    + WARP_W;
    localparam int unsigned CTRL_W   = F_LCHW   + NW;              // 126

    logic [CTRL_W-1:0] ctrl_q;

    // The single-bit faces launch in PARALLEL off the chain (the P35/P40
    // idiom): each is its own flop with a distinct D-function, never a chain
    // member, so a valid and its payload are independently placeable.
    logic deact_v_q;
    logic panic_q;
    logic flush_q;
    logic dv_busy_q;
    logic cp_full_q;
    logic sm_quiet_q;
    logic stall_q;
    logic cmt_v_q;
    logic lch_v_q;
    logic tcomp_v_q;
    logic ccomp_v_q;
    logic gdec_v_q;
    logic gxd_v_q;
    logic eret_v_q;
    // §4.9.1's release grant, a parallel launch of its own: the plane clear it
    // drives is not on the pick's tail, and a chain member would pin its
    // placement to the chain.
    logic gbar_rel_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q     <= '0;
            deact_v_q  <= 1'b0;
            panic_q    <= 1'b0;
            flush_q    <= 1'b0;
            dv_busy_q  <= 1'b0;
            cp_full_q  <= 1'b0;
            sm_quiet_q <= 1'b0;
            stall_q    <= 1'b0;
            cmt_v_q    <= 1'b0;
            lch_v_q    <= 1'b0;
            tcomp_v_q  <= 1'b0;
            ccomp_v_q  <= 1'b0;
            gdec_v_q   <= 1'b0;
            gxd_v_q    <= 1'b0;
            eret_v_q   <= 1'b0;
            gbar_rel_q <= 1'b0;
        end else begin
            ctrl_q     <= {ctrl_q[CTRL_W-2:0], din};
            deact_v_q  <= ctrl_q[1]  ^ din;
            panic_q    <= ctrl_q[3]  ^ din;
            flush_q    <= ctrl_q[5]  ^ din;
            dv_busy_q  <= ctrl_q[7]  ^ din;
            cp_full_q  <= ctrl_q[9]  ^ din;
            sm_quiet_q <= ctrl_q[11] ^ din;
            stall_q    <= ctrl_q[13] ^ din;
            cmt_v_q    <= ctrl_q[15] ^ din;
            lch_v_q    <= ctrl_q[25] ^ din;
            tcomp_v_q  <= ctrl_q[17] ^ din;
            ccomp_v_q  <= ctrl_q[19] ^ din;
            gdec_v_q   <= ctrl_q[21] ^ din;
            gxd_v_q    <= ctrl_q[27] ^ din;
            gbar_rel_q <= ctrl_q[29] ^ din;
            eret_v_q   <= ctrl_q[23] ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per face ----------------
    // Both face entries ride the wide chain in DISJOINT slices, exactly as the
    // single face did: the two-deep head face is two independent 872-bit
    // stimulus bodies, not one replicated body, so the fitter cannot collapse
    // hd1's cone into hd0's and flatter the scan's real fan-in.
    localparam int unsigned D_HDE  = 0;
    localparam int unsigned D_HD1E = D_HDE  + NW * IB_W;           // 872
    localparam int unsigned D_MASK = D_HD1E + NW * IB_W;           // 1744
    // The §8 pending bits that ride beside each entry: the buffer's per-entry
    // maintenance is one level out, so here they are stimulus like the entry
    // vectors they belong to, in their own disjoint slices for the same reason
    // (a shared body would let the fitter collapse the two entries' cones).
    localparam int unsigned D_PD0  = D_MASK + NW * LANES;          // 2000
    localparam int unsigned D_PD1  = D_PD0  + NW * PD_W;           // 2024
    localparam int unsigned DATA_W = D_PD1  + NW * PD_W;           // 2048

    logic [DATA_W-1:0] data_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
        end else begin
            data_q <= {data_q[DATA_W-2:0], ctrl_q[CTRL_W-1]};
        end
    end

    // ---- the input re-rank: parallel, freely placeable ---------------------
    // dont_merge is LOAD-BEARING: rank bit i and chain bit i+1 share the same
    // D-input, so without it the fitter merges the rank back into the chain
    // and the DUT launches from mid-chain flops whose placement is pinned by
    // the chain (the P25/P35 harness class). The real launches — the
    // instruction buffers' head registers, the producers' occupancy counters,
    // the arbiter's stall rank — are all freely placeable.
    (* dont_merge *) logic [CTRL_W-1:0] ctrl_r_q;
    (* dont_merge *) logic [DATA_W-1:0] data_r_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_r_q <= '0;
            data_r_q <= '0;
        end else begin
            ctrl_r_q <= ctrl_q;
            data_r_q <= data_q;
        end
    end

    logic [NW-1:0][LANES-1:0] mask_in;
    assign mask_in = data_r_q[D_MASK +: NW * LANES];

    // ---- DUT: the pair, wired as ws_sb_pair / issue_cluster wire it --------
    logic [NW-1:0]                      hd_pop;
    logic                               is_valid_q;
    dispatch_pkg::dispatch_bundle_t     is_bundle_q;
    logic [11:0]                        tmrow_q;
    logic                               cps_valid_q;
    logic                               swb_valid_q;
    logic [LC_W-1:0]                    swb_deadline_q;
    logic [LC_W-1:0]                    logical_cycle_q;
    logic                               pf_valid_q;
    logic [WARP_W-1:0]                  pf_warp_q;
    logic [3:0]                         pf_cause_q;
    logic [NW-1:0][OC_W-1:0]            diag_q;
    logic                               gbar_all_arrived_q;

    // The once-delayed set face the instruction buffers consume (§8): an
    // output here, because the buffer that reads it is one level out — the
    // capture rank below is what keeps it in the netlist.
    logic                               set_prev_valid_q;
    logic [WARP_W-1:0]                  set_prev_warp_q;
    logic [DEST_W-1:0]                  set_prev_reg_q;

    // The pair's own four faces (§8): the scheduler writes, the scoreboard
    // publishes. They are internal here AND captured below — an internal wire
    // that is also observed cannot be optimized to its consumer's convenience.
    logic [NW-1:0]                      sb_set_oh;
    logic [NW-1:0][DEST_W-1:0]          sb_set_reg_w;
    logic [NW-1:0]                      tinc_oh;
    logic [NW-1:0]                      cinc_oh;
    logic [NW-1:0]                      linc_oh;
    // The §2.6 arm face out (the ACT rank's export to `reconv_stack`).
    logic                               ar_valid;
    logic [WARP_W-1:0]                  ar_warp;
    logic                               ar_setrpc;
    logic                               ar_hold;
    logic [31:0]                        ar_pc;
    logic [31:0]                        ar_imm;

    logic [NW-1:0][NUM_REGS-1:0]        pending_q;
    logic [NW-1:0][OS_W-1:0]            outstanding_tensor_q;
    logic [NW-1:0][OS_W-1:0]            outstanding_copy_q;
    logic [NW-1:0][OS_W-1:0]            outstanding_lsu_q;

    warp_scheduler #(
        .NUM_WARPS         (NW),
        .GATHER_ENTRIES    (GATHER_ENTRIES),
        .LDST_FIFO_ENTRIES (LDST_FIFO_ENTRIES),
        .SMEM_FIFO_DEPTH   (SMEM_FIFO_DEPTH),
        .TENSOR_FIFO_DEPTH (TENSOR_FIFO_DEPTH),
        .COPY_FIFO_DEPTH   (COPY_FIFO_DEPTH),
        .LC_W              (LC_W)
    ) u_sched (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .hd0_valid_q               (ctrl_r_q[F_HDV  +: NW]),
        .hd0_entry_q               (data_r_q[D_HDE  +: NW*IB_W]),
        .hd1_valid_q               (ctrl_r_q[F_HD1V +: NW]),
        .hd1_entry_q               (data_r_q[D_HD1E +: NW*IB_W]),
        .hd0_pend_q                (data_r_q[D_PD0  +: NW*PD_W]),
        .hd1_pend_q                (data_r_q[D_PD1  +: NW*PD_W]),
        .mask_q                    (mask_in),
        .hd_pop                    (hd_pop),
        .deact_valid_q             (deact_v_q),
        .deact_warp_q              (ctrl_r_q[F_DEACTW +: WARP_W]),
        .bs_clear                  (ctrl_r_q[F_BSC +: NW]),
        .rdz_clear                 (ctrl_r_q[F_RDZ +: NW]),
        .rc_hold                   (ctrl_r_q[F_RCH +: NW]),
        .rc_clear                  (ctrl_r_q[F_RCC +: NW]),
        .lch_valid                 (lch_v_q),
        .lch_warps                 (ctrl_r_q[F_LCHW +: NW]),
        .gbar_all_arrived_q        (gbar_all_arrived_q),
        .gbar_release              (gbar_rel_q),
        .ar_valid                  (ar_valid),
        .ar_warp                   (ar_warp),
        .ar_setrpc                 (ar_setrpc),
        .ar_hold                   (ar_hold),
        .ar_pc                     (ar_pc),
        .ar_imm                    (ar_imm),
        .panic_issue_inhibit       (panic_q),
        .fl_flush                  (flush_q),
        .dv_busy_q                 (dv_busy_q),
        .ten_size_q                (ctrl_r_q[F_TSZ +: TSZ_W]),
        .ten_pushes_q              (ctrl_r_q[F_TPU +: TPU_W]),
        .cp_size_q                 (ctrl_r_q[F_CSZ +: CSZ_W]),
        .cp_pushes_q               (ctrl_r_q[F_CPU +: CPU_W]),
        .cp_full_q                 (cp_full_q),
        .st_fifo_count_q           (ctrl_r_q[F_LSZ +: LSZ_W]),
        .st_fifo_pushes_q          (ctrl_r_q[F_LPU +: LPU_W]),
        .sm_fifo_size_q            (ctrl_r_q[F_SSZ +: SSZ_W]),
        .sm_completions_q          (ctrl_r_q[F_SCP +: SCP_W]),
        .sm_store_path_quiescent_q (sm_quiet_q),
        .par_conflict              (ctrl_r_q[F_PAR +: 2]),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q),
        .sb_set_oh                 (sb_set_oh),
        .sb_set_reg_w              (sb_set_reg_w),
        .tinc_oh                   (tinc_oh),
        .cinc_oh                   (cinc_oh),
        .linc_oh                   (linc_oh),
        .set_prev_valid_q          (set_prev_valid_q),
        .set_prev_warp_q           (set_prev_warp_q),
        .set_prev_reg_q            (set_prev_reg_q),
        .is_valid_q                (is_valid_q),
        .is_bundle_q               (is_bundle_q),
        .tmrow_q                   (tmrow_q),
        .cps_valid_q               (cps_valid_q),
        .swb_valid_q               (swb_valid_q),
        .swb_deadline_q            (swb_deadline_q),
        .logical_cycle_q           (logical_cycle_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .diag_q                    (diag_q),
        .wb_stall_q                (stall_q)
    );

    scoreboard #(
        .NUM_WARPS (NW)
    ) u_sb (
        .clk                  (clk),
        .rst_n                (rst_n),
        .sb_set_oh            (sb_set_oh),
        .sb_set_reg_w         (sb_set_reg_w),
        .cmt_valid_q          (cmt_v_q),
        .cmt_warp_q           (ctrl_r_q[F_CMTW +: WARP_W]),
        .cmt_dest_q           (ctrl_r_q[F_CMTD +: DEST_W]),
        .tinc_oh              (tinc_oh),
        .tcomp_valid          (tcomp_v_q),
        .tcomp_warp           (ctrl_r_q[F_TCW +: WARP_W]),
        .cinc_oh              (cinc_oh),
        .ccomp_valid_q        (ccomp_v_q),
        .ccomp_warp_q         (ctrl_r_q[F_CCW +: WARP_W]),
        .linc_oh              (linc_oh),
        .gdec_valid           (gdec_v_q),
        .gdec_warp            (ctrl_r_q[F_GDW +: WARP_W]),
        .gxd_valid_q          (gxd_v_q),
        .gxd_warp_q           (ctrl_r_q[F_GXW +: WARP_W]),
        .eret_valid_q         (eret_v_q),
        .eret_warp_q          (ctrl_r_q[F_ERW +: WARP_W]),
        .pending_q            (pending_q),
        .outstanding_tensor_q (outstanding_tensor_q),
        .outstanding_copy_q   (outstanding_copy_q),
        .outstanding_lsu_q    (outstanding_lsu_q)
    );

    // ---- output capture rank -----------------------------------------------
    // EVERY output of BOTH units, captured DIRECTLY with zero logic levels off
    // the pins: the issue face's capture stands where `opcol`'s input rank
    // stands (§4.4), the pop pulses' where the buffers' pop gates stand, and
    // the committed planes' where the scan's own next-cycle read stands. A
    // reduction tree hung straight on any of them would add XOR levels no real
    // consumer pays (the P32/P33 round-history lesson).
    localparam int unsigned CAP_W = NW                       // hd_pop
                                  + 1 + BUNDLE_W             // issue face
                                  + 12 + 1                   // tmrow_q + cps marker
                                  + 1 + LC_W + LC_W          // SHLD deadline
                                  + 1 + WARP_W + 4           // fault face
                                  + NW * OC_W                // diagnostics
                                  + 1                        // §4.9.1 ready
                                  + NW + NW * DEST_W         // sb set face
                                  + 1 + WARP_W + DEST_W       // its delayed set twin
                                  + 1 + WARP_W + 2 + 32 + 32 // §2.6 arm face
                                  + 3 * NW                   // the increments
                                  + NW * NUM_REGS            // pending plane
                                  + 3 * NW * OS_W;           // counter files
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {hd_pop,
                          is_valid_q, BUNDLE_W'(is_bundle_q),
                          tmrow_q, cps_valid_q,
                          swb_valid_q, swb_deadline_q, logical_cycle_q,
                          pf_valid_q, pf_warp_q, pf_cause_q,
                          diag_q, gbar_all_arrived_q,
                          sb_set_oh, sb_set_reg_w,
                          set_prev_valid_q, set_prev_warp_q, set_prev_reg_q,
                          ar_valid, ar_warp, ar_setrpc, ar_hold,
                          ar_pc, ar_imm,
                          tinc_oh,
                          cinc_oh,
                          linc_oh,
                          pending_q,
                          outstanding_tensor_q, outstanding_copy_q,
                          outstanding_lsu_q};
        end
    end

    // ---- output fold -------------------------------------------------------
    localparam int unsigned FOLD_PARTS  = 8;
    localparam int unsigned FOLD_PART_W = (CAP_W + FOLD_PARTS - 1)
                                          / FOLD_PARTS;
    localparam int unsigned FOLD_PAD_W  = FOLD_PARTS * FOLD_PART_W;

    logic [FOLD_PAD_W-1:0] fold_src;
    assign fold_src = {{(FOLD_PAD_W - CAP_W){1'b0}}, out_cap_q};

    logic [FOLD_PARTS-1:0] fold_p_q;
    logic                  fold_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fold_p_q <= '0;
            fold_q   <= 1'b0;
        end else begin
            for (int unsigned k = 0; k < FOLD_PARTS; k++) begin
                fold_p_q[k] <= ^fold_src[k*FOLD_PART_W +: FOLD_PART_W];
            end
            fold_q <= ^fold_p_q;
        end
    end

    assign dout = fold_q;

endmodule
