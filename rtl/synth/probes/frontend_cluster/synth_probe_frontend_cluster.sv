// synth_probe_frontend_cluster — standalone fit probe (P46) for the WHOLE
// front end: one `frontend_cluster`, i.e. `fetch_unit` (the per-warp PC file,
// the round-robin eligibility scan, the static branch predictor, the redirect
// apply and the fetch→decode register's sideband) + `instr_mem` (the §4.1
// preloaded image and its load-time write port) + `decode_cluster` (the decode
// map, the pending slot and the eight shift-style per-warp buffers that
// present the two-deep head face), with every face driven from harness
// registers.
//
// THE ASYMMETRY WITH THE DECODE-HALF PROBE, stated because it changes what the
// resource gates mean. That probe's file set carried neither an `rtl/prim/`
// wrapper nor an `rtl/common/` member, so its storage gates read zero as a
// RULE. This one carries BOTH: `prim_ram_sdp`, because the instruction image
// is storage and storage lives in a wrapper (contract rule 2), and
// `prio_lowest_oh`, because the fetch scan's first-eligible encode is the
// shared block. So the M10K gate here is an exact POSITIVE number, and its
// file list is the dedup'd union of `frontend_cluster.f` plus this top.
//
// WHAT THIS PROBE EXISTS TO ANSWER. Three things.
//
//   1. THE STORAGE, as an exact RULE: M10K == 32, MLAB == 0, DSP == 0. The
//      blocks are the instruction image ALONE. 8192 x 32 = 262,144 bits; a
//      deep image is sliced by WIDTH (the rule the 2048-word image's fit
//      established at ceil(32 / 5) = 7), and at 8,192 deep the M10K's simple-
//      dual-port mode is 8K x 1, so 32 blocks each carry one bit of every
//      word, every block 100% filled (a geometry estimate until a fit at this
//      depth agrees). FEWER means the image did not map the way the wrapper
//      says it does. MORE means something else inferred
//      memory behind the design's back — the PC file, the buffers, the pending
//      slot — and every one of those is fabric BY CONSTRUCTION (the head face
//      is sixteen simultaneous addressless reads; the PC file is read through
//      an 8:1 AND-OR and written by three arms in one cycle). Either way the
//      finding is a rule-2 violation and the gate is RED. The count is the
//      cross-check on `fpga_resource_budget.md`'s IMEM row, which is a
//      geometry estimate until this fit agrees with it.
//
//   2. THE TIMING, as a HARD gate — worst_setup_slack_ns >= 0 at 150 MHz
//      (6.667 ns, leaf-unit policy, standard effort). The honest prediction is
//      NOT positive: the decode half inside this DUT is the shape parked at
//      −0.616, its violating family is unchanged here, and the exports that
//      joined it to fetch are fan-out of existing flops rather than logic. So
//      the pre-registered expectation is RED AT OR NEAR THAT INHERITED FLOOR,
//      and the question this probe actually decides is a comparative one:
//      among the paths the COMPOSITION ADDS, is the next-PC bypass the lead
//      family, and does it displace the inherited decode chain as the worst?
//      The full watch list, each entry with its remedy named before the run,
//      is pre-registered in expected.json.
//
//   3. THE FABRIC PRICE of the composed front end, split PER ENTITY so the
//      fetch half and the decode half read apart in the fit report's by-entity
//      table. The decode half has a measured price already; quoting the fetch
//      half means subtracting that, and subtracting the harness, which is a
//      large fraction of this probe.
//
// HARNESS SHAPE — the standing probe rules: shift-chain stimulus (one narrow
// control chain, one wide chain sliced disjointly across the three 32-bit
// input words), a `dont_merge` input re-rank so the launches are parallel and
// freely placeable, a direct output capture rank with zero logic levels off
// the DUT pins, and a two-level XOR fold a cycle later. EVERY output of the
// cluster enters the capture rank — both head faces in full, both valid
// vectors, `ib_full_q`, `rdz_clear`, the residency pair, the whole exported
// fetch→decode face and the prediction and skip observability pins — so no
// pin is trimmable and the fitter cannot optimise any part of the DUT away
// through an unloaded output. The exported fetch→decode face is fan-out of
// flops the DUT already holds, so capturing it costs the harness ~100 flops
// and the DUT nothing; leaving it dangling would let the fitter trim the
// prediction rank, which is the very thing being priced.
//
// The backward-combinational inputs (`hd_pop`, `rdr_valid`/`rdr_warp`/
// `rdr_target`) are driven from harness registers, and so are the two host-
// side faces (`lch_*`, `im_we`/`im_waddr`/`im_wdata`). That is the honest
// stand-in for all four: the redirect's real producer is the ALU's resolve
// rank, `hd_pop`'s is the scheduler's issue decision, and the launch and load
// ports' producers are the CSR block and the DMA engine, which do not exist
// yet. All four therefore arrive EARLY here and late in the machine; the
// composed measurement is read against that stated expectation.
//
// THE §8 MAINTENANCE PORTS ARE PART OF THE PRICE. The buffers keep three
// pending bits beside every entry they hold and maintain them from the
// scoreboard's set and clear ports (`instr_buffer`'s header), so the probe
// drives all three sources — the committed plane on the wide chain, the two
// narrow ports on the control chain — and captures both exported faces. In
// the machine those three arrive from `issue_cluster`, one cluster boundary
// away and all three registered, which is what the harness ranks stand in for.
//
// `hd_pop` off a shift chain sets several bits at once, which the machine
// never does but the buffer explicitly permits — it puts every warp's shift
// and write-select network in play on the same cycle. `im_we` off the same
// chain likewise overlaps loads with fetches, which §4.1's "idle during
// execution" load port never does; the wrapper leaves same-address
// read-during-write undefined, and nothing here reads a value, so the effect
// is purely to keep both RAM ports in play for the fitter.
module synth_probe_frontend_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    // ---- geometry ----------------------------------------------------------
    // The shipped default shape, and the same head-face geometry the issue and
    // decode-half probes use: a mismatch would make the numbers incomparable
    // and would price a face that does not exist.
    localparam int unsigned NW       = issue_pkg::NUM_WARPS;      // 8
    localparam int unsigned WARP_W   = issue_pkg::WARP_W;         // 3
    localparam int unsigned IB_W     = issue_pkg::IB_ENTRY_W;     // 110
    localparam int unsigned PD_W     = issue_pkg::IB_PEND_W;      // 3
    localparam int unsigned DEST_W   = issue_pkg::DEST_W;         // 5
    localparam int unsigned NUM_REGS = issue_pkg::NUM_REGS;       // 32
    localparam int unsigned IB_DEPTH = 3;                         // §4.2 default
    localparam int unsigned IM_WORDS = 8192;                      // §4.1 default
    localparam int unsigned IM_AW    = $clog2(IM_WORDS);          // 13

    // ---- narrow stimulus: one control chain, disjoint slices per field -----
    localparam int unsigned F_LCHW   = 0;
    localparam int unsigned F_IMWA   = F_LCHW + NW;               // 8
    localparam int unsigned F_POP    = F_IMWA + IM_AW;            // 19
    localparam int unsigned F_RDRW   = F_POP + NW;                // 27
    localparam int unsigned F_DEACTW = F_RDRW + WARP_W;           // 30
    // The §8 scoreboard ports the buffers maintain their per-entry pending
    // bits from: the arbiter's committed-writeback clear and the issue
    // stage's set face delayed one cycle, both narrow and both registered at
    // their real producers.
    localparam int unsigned F_CMTW   = F_DEACTW + WARP_W;         // 33
    localparam int unsigned F_CMTD   = F_CMTW + WARP_W;           // 36
    localparam int unsigned F_SPW    = F_CMTD + DEST_W;           // 41
    localparam int unsigned F_SPR    = F_SPW + WARP_W;            // 44
    localparam int unsigned CTRL_W   = F_SPR + DEST_W;            // 49

    logic [CTRL_W-1:0] ctrl_q;

    // The single-bit faces launch in PARALLEL off the chain: each is its own
    // flop with a distinct D-function, never a chain member, so a valid and
    // the payload it qualifies are independently placeable.
    logic lch_valid_q;
    logic im_we_q;
    logic rdr_valid_q;
    logic deact_valid_q;
    logic cmt_v_q;
    logic set_prev_v_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctrl_q        <= '0;
            lch_valid_q   <= 1'b0;
            im_we_q       <= 1'b0;
            rdr_valid_q   <= 1'b0;
            deact_valid_q <= 1'b0;
            cmt_v_q       <= 1'b0;
            set_prev_v_q  <= 1'b0;
        end else begin
            ctrl_q        <= {ctrl_q[CTRL_W-2:0], din};
            lch_valid_q   <= ctrl_q[1]  ^ din;
            im_we_q       <= ctrl_q[9]  ^ din;
            rdr_valid_q   <= ctrl_q[20] ^ din;
            deact_valid_q <= ctrl_q[28] ^ din;
            cmt_v_q       <= ctrl_q[31] ^ din;
            set_prev_v_q  <= ctrl_q[39] ^ din;
        end
    end

    // ---- wide stimulus: one chain, disjoint slices per word ----------------
    // The launch PC, the load word and the redirect target ride DISJOINT
    // slices rather than one replicated body: they are independent 32-bit
    // stimuli in the machine (the launch PC lands in every named warp's PC
    // register, the load word lands in the image, the redirect target lands in
    // one warp's PC), and sharing bits between them would let the fitter
    // collapse cones that are genuinely separate.
    localparam int unsigned D_LCHPC = 0;
    localparam int unsigned D_IMWD  = D_LCHPC + 32;               // 32
    localparam int unsigned D_RDRT  = D_IMWD + 32;                // 64
    // The committed §8 pending plane, the buffers' ONE indexed read
    // (`instr_buffer`'s header). Its real producer, the scoreboard's plane
    // register, is a rank of freely placeable flops exactly like this one.
    localparam int unsigned D_PEND  = D_RDRT + 32;                // 96
    localparam int unsigned DATA_W  = D_PEND + NW * NUM_REGS;     // 352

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
    // the chain. The real launches — the ALU's resolve rank, the scheduler's
    // issue decision, the host block's launch and load registers — are all
    // freely placeable.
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

    // ---- DUT ---------------------------------------------------------------
    logic [NW-1:0]      hd0_valid_q;
    logic [NW*IB_W-1:0] hd0_entry_q;
    logic [NW-1:0]      hd1_valid_q;
    logic [NW*IB_W-1:0] hd1_entry_q;
    logic [NW-1:0]      ib_full_q;
    logic [NW-1:0]      rdz_clear;
    logic [NW-1:0]      active_q;
    logic               all_inactive;
    logic               fd_valid_q;
    logic [WARP_W-1:0]  fd_warp_q;
    logic [31:0]        fd_pc_q;
    logic [31:0]        fd_instr_q;
    logic               busy_q;
    logic               arr_taken;
    logic [31:0]        arr_next_pc;
    logic               skip_backpressure;
    logic               skip_all_full;
    logic [NW*PD_W-1:0] hd0_pend_q;
    logic [NW*PD_W-1:0] hd1_pend_q;

    logic [NW-1:0][NUM_REGS-1:0] pending_in;
    assign pending_in = data_r_q[D_PEND +: NW * NUM_REGS];

    frontend_cluster #(
        .NUM_WARPS         (NW),
        .WARP_W            (WARP_W),
        .IB_DEPTH          (IB_DEPTH),
        .IMEM_WORDS        (IM_WORDS)
    ) u_dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .lch_valid         (lch_valid_q),
        .lch_pc            (data_r_q[D_LCHPC +: 32]),
        .lch_warps         (ctrl_r_q[F_LCHW +: NW]),
        .im_we             (im_we_q),
        .im_waddr          (ctrl_r_q[F_IMWA +: IM_AW]),
        .im_wdata          (data_r_q[D_IMWD +: 32]),
        .pending_q         (pending_in),
        .cmt_valid_q       (cmt_v_q),
        .cmt_warp_q        (ctrl_r_q[F_CMTW +: WARP_W]),
        .cmt_dest_q        (ctrl_r_q[F_CMTD +: DEST_W]),
        .set_prev_valid_q  (set_prev_v_q),
        .set_prev_warp_q   (ctrl_r_q[F_SPW +: WARP_W]),
        .set_prev_reg_q    (ctrl_r_q[F_SPR +: DEST_W]),
        .hd0_valid_q       (hd0_valid_q),
        .hd0_entry_q       (hd0_entry_q),
        .hd1_valid_q       (hd1_valid_q),
        .hd1_entry_q       (hd1_entry_q),
        .hd0_pend_q        (hd0_pend_q),
        .hd1_pend_q        (hd1_pend_q),
        .ib_full_q         (ib_full_q),
        .hd_pop            (ctrl_r_q[F_POP +: NW]),
        .rdr_valid         (rdr_valid_q),
        .rdr_warp          (ctrl_r_q[F_RDRW +: WARP_W]),
        .rdr_target        (data_r_q[D_RDRT +: 32]),
        .rdz_clear         (rdz_clear),
        .deact_valid_q     (deact_valid_q),
        .deact_warp_q      (ctrl_r_q[F_DEACTW +: WARP_W]),
        .active_q          (active_q),
        .all_inactive      (all_inactive),
        .fd_valid_q        (fd_valid_q),
        .fd_warp_q         (fd_warp_q),
        .fd_pc_q           (fd_pc_q),
        .fd_instr_q        (fd_instr_q),
        .busy_q            (busy_q),
        .arr_taken          (arr_taken),
        .arr_next_pc        (arr_next_pc),
        .skip_backpressure (skip_backpressure),
        .skip_all_full     (skip_all_full)
    );

    // ---- output capture rank -----------------------------------------------
    // EVERY output of the cluster, captured DIRECTLY with zero logic levels off
    // the pins. The head face's capture stands exactly where the scheduler's
    // eligibility conjunction reads it, and `rdz_clear`'s where the scheduler's
    // branch-shadow bit stands. A reduction tree hung straight on the head face
    // would add XOR levels no real consumer pays and would report them as the
    // front end's timing.
    localparam int unsigned CAP_W = 1                // busy_q
                                  + NW               // hd0_valid_q
                                  + NW * IB_W        // hd0_entry_q
                                  + NW               // hd1_valid_q
                                  + NW * IB_W        // hd1_entry_q
                                  + NW               // ib_full_q
                                  + NW               // rdz_clear
                                  + NW               // active_q
                                  + 1                // all_inactive
                                  + 1                // fd_valid_q
                                  + WARP_W           // fd_warp_q
                                  + 32               // fd_pc_q
                                  + 32               // fd_instr_q
                                  + 1                // arr_taken
                                  + 32               // arr_next_pc
                                  + 1                // skip_backpressure
                                  + 1                // skip_all_full
                                  + 2 * NW * PD_W;   // the two pend faces
    logic [CAP_W-1:0] out_cap_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_cap_q <= '0;
        end else begin
            out_cap_q <= {busy_q,
                          hd0_valid_q, hd0_entry_q,
                          hd1_valid_q, hd1_entry_q,
                          ib_full_q, rdz_clear,
                          active_q, all_inactive,
                          fd_valid_q, fd_warp_q, fd_pc_q, fd_instr_q,
                          arr_taken, arr_next_pc,
                          skip_backpressure, skip_all_full,
                          hd0_pend_q, hd1_pend_q};
        end
    end

    // ---- output fold -------------------------------------------------------
    // 16 parts rather than eight: the capture rank is ~1.9 K bits, almost all
    // of it the two head faces, and a 16-way first level keeps each part's XOR
    // tree at the depth the narrower probes' parts have. An under-parted fold
    // would put the harness's own reduction into the violating families beside
    // the DUT's, which is exactly the confusion this probe cannot afford: the
    // question here is WHICH cone leads, not only how negative the number is.
    localparam int unsigned FOLD_PARTS  = 16;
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
