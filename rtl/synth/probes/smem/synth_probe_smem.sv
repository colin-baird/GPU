// synth_probe_smem — standalone fit-assertion top for smem_unit at its default
// shape (spec §5.7: 16 banks x 512 words x 32 b served in two lane phases, a
// 4-entry SIMT decoupling FIFO of 2,089-bit records plus their routing
// verdict). The DUT transitively pins smem_bank_array (the 16 prim_ram_sdp
// wrappers), smem_route_detect, the two butterfly_net instances and
// smem_serial_drain, so this one fit covers the whole scratchpad tree.
//
// ENG_WRITE_CLIENT selects which engine write path is measured: 1 (default)
// shares the write network with the copy engine, 0 gives the engine dedicated
// bank write ports. The delta between the two runs is what prices the
// consolidation.
//
// RESOURCES ARE THE FIRST QUESTION, and unusually so for a unit probe: this is
// the tree's second storage unit and the first whose bank count the budget
// ledger still carries as a geometry estimate. 32 M10K is the claim — 16 banks
// of 512 x 32 b, each depth-cascaded across TWO blocks because the M10K's
// widest simple-dual-port mode at depth 512 is x20. Two ways it could come back
// wrong, and they mean opposite things:
//
//   - FEWER than 32 is an OPEN QUESTION rather than a failure, and the reason
//     it is open is the read side: all 16 banks share ONE row address and
//     differ only in their enables, which is exactly the same-control shape
//     that let the fitter pack TMEM from 64 blocks into 52 (P6). If it packs
//     here the count drops and the budget ledger's SMEM row changes; the write
//     ports still carry a row per bank, which is what may keep it from
//     applying at all. Either answer is a finding.
//   - MORE than 32 is a rule-2 violation, and there are now two structures
//     that could produce it. The SIMT decoupling FIFO is 4 x 2,089 b,
//     deliberately an rtl/common/fifo_reg (flops) rather than a fifo_ram,
//     because 4 entries in block RAM would burn ~53 M10K at ~1.5% occupancy;
//     if the fitter infers memory for it anyway the count lands near 85. The
//     verdict SIDECAR is the smaller one, 4 x 29 b, and it is written as a flat
//     packed vector with a decoded enable per slot precisely because the
//     unpacked-array form with a variable write index is the inference pattern.
//
// TIMING IS THE SECOND QUESTION, and three candidate paths carry it:
//
//   1. THE DETECTOR CONE. smem_route_detect folds 32 lanes x 30 word bits into
//      per-bit disagreement masks, 4 control values and a row + range verdict
//      PER LANE PHASE. It sits at the FIFO's INPUT, so it is a push-to-flop
//      path and never in the bank-access path — but it is the widest reduction
//      in the unit, which is why it terminates in its own intermediate rank
//      beside the detector rather than in the sidecar slots: the verdict is
//      combined out of the folds on the sidecar's ARM cycle, one cycle later,
//      and the admission distance is unchanged at push + 2.
//   2. THE WORD-SERIAL STEP. smem_serial_drain broadcasts the leader's 30-bit
//      word to 32 comparators and folds the result back into the residual:
//      residual_q -> serve -> residual_q is the loop that must close in one
//      cycle, and the write network's select values hang off the same step.
//   3. THE TWO BUTTERFLIES' SELECT FAN-OUT, now with the lane-phase mux rank
//      ahead of each. Eight control bits reach 16 x 4 2:1 muxes on the read
//      side and 16 x 4 on the (42-bit) write side. The levels are few; the
//      fan-out is what to watch, and it is the named suspect the P11 routing
//      failure makes worth watching.
//
// A miss on any of them costs a pipeline stage inside an occupancy the spec
// fixes at shared_mem_bram_latency_cycles + n, which is a spec renegotiation
// rather than a local fix — so the answer is wanted before anything pins
// against this unit's schedule.
//
// Secondary: the ALM total. The ledger predicts a ~5.7 K ALM FLOOR from
// register count alone (~11.6 K FF, dominated by the 4 x 2,089 b decoupling
// FIFO at ~2 registers per ALM) before the detector, the two butterflies and
// the drain step, and nothing has measured what that logic adds.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — the P9/P10 lessons, applied from the start.
//
//   - THE STIMULUS DECODE IS REGISTERED. Every DUT input is a flop output. The
//     four exceptions are single flop-to-flop gates, each the structural
//     obligation a real driver carries rather than a decode: fifo_push
//     qualified by !fifo_full_q, wb_take by wb_valid_q, and the two acquire
//     wires by their own port-busy predicates (smem_unit's INPUT CONTRACTS
//     list). The two enables are qualified by their grants for the same
//     reason: an enable outside its grant window would silently preempt an
//     in-flight drain step, which is the one input violation that changes what
//     the measured circuit does.
//   - THERE IS NO STALL STORM, and its absence is structural rather than an
//     omission. smem_unit is THE ONE UNIT IN THE TREE WITH NO `stall` PORT
//     (spec §4.7's exemption bullet; the unit header's section of that name),
//     so the CE-network artifact that cost P10 its first pass cannot arise
//     here — there is no CE network.
//   - THE GRANTS ARE REAL REGISTERS, not tied-off inputs. strm_owned_q and
//     eng_owned_q are set by their own acquire wires and released from the
//     control shifter, which is the requester shape §5.7 specifies (the
//     requester holds the grant; this unit holds none). Tying either high
//     would starve one of the two pop gates and let the fitter fold half the
//     drain away; tying either low would remove the acquire race the pop gate
//     exists to resolve.
//   - THE STIMULUS MUST BE 2,089 DISTINCT BITS. The lane addresses ARE the
//     routing decision: a replicated or constant entry would collapse the
//     detector's folds, the word-serial step and both networks' payloads at
//     once — every structure this probe exists to measure.
//   - active_mask IS FORCED NON-ZERO by ORing lane 0's bit to 1 — one gate on
//     one bit of the entry. The mask being non-zero is an unguarded input
//     contract (§2.6): a zero mask leaves the residual empty, so no election
//     ever runs and the occupancy never ends.
//   - THE DUT'S COMBINATIONAL OUTPUTS GET A PER-BIT CAPTURE STAGE: one flop
//     per bit, wired 1:1 with ZERO logic in between. That is their real
//     consumer shape — each terminates in one register (the streamer's grant
//     decision, the engine's, the scheduler's barrier-release AND, the
//     writeback arbiter's tag registers) — and it keeps every output
//     register-terminated for STA without stacking a fold tree on the DUT's
//     combinational cone.
//   - THE OUTPUT FOLD IS PIPELINED, and every wide bus is folded in 128-bit
//     partials rather than one tree — EIGHT for the 1,024-bit writeback bus,
//     FOUR for the 512-bit bank row: a single 1,024-input XOR is ~10 LUT levels
//     of pure harness artifact, which is exactly the failure mode that cost P9
//     two fits.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_smem #(
    // Forwarded to the DUT: 1 shares the write network with the copy engine,
    // 0 gives the engine dedicated bank write ports.
    parameter bit ENG_WRITE_CLIENT = 1'b1
) (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int LANES    = smem_pkg::LANES;                    // 32
    localparam int BANKS    = smem_pkg::BANKS;                    // 16
    localparam int WORD_W   = smem_pkg::WORD_W;                   // 32
    localparam int ADDR_W   = smem_pkg::ADDR_W;                   // 15
    localparam int WARP_W   = smem_pkg::WARP_W;                   // 3
    localparam int DEST_W   = smem_pkg::DEST_W;                   // 5
    localparam int ROW_BITS = smem_pkg::BANK_ROW_BITS;            // 512
    localparam int FIFO_W   = smem_pkg::FIFO_ENTRY_W;             // 2089
    localparam int SIZE_W   = $clog2(smem_pkg::FIFO_DEPTH + 1);   // 3
    localparam int SEL_W    = smem_pkg::BANK_SEL_W;               // 4
    localparam int WREC_W   = smem_pkg::WREC_W;                   // 42
    localparam int CL_REC_W = BANKS * WREC_W;                     // 672

    // Bit position of active_mask inside smem_fifo_entry_t: the two
    // LANES x WORD_W payload fields (lane_addr, st_data) sit below it.
    localparam int MASK_LSB = 2 * LANES * WORD_W;                 // 2048

    // Partial folds of 128 bits each: the writeback bus is one word per lane,
    // the bank-row bus one word per bank.
    localparam int PART_W    = 128;
    localparam int WB_PARTS  = (LANES * WORD_W) / PART_W;         // 8
    localparam int RD_PARTS  = ROW_BITS / PART_W;                 // 4

    // ---- stimulus ---------------------------------------------------------
    // One FIFO-record-wide shift register supplies the whole decoupling FIFO
    // entry (all distinct bits — see the header), the copy-engine write
    // payload and the two external addresses; a small control shifter supplies
    // the request levels.
    logic [FIFO_W-1:0] data_q;
    logic [5:0]        ctrl_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
            ctrl_q <= '0;
        end else begin
            data_q <= {data_q[FIFO_W-2:0], din};
            ctrl_q <= {ctrl_q[4:0], data_q[FIFO_W-1] ^ din};
        end
    end

    // The entry, with lane 0's active bit forced high: one OR gate on one bit
    // of a flop output, discharging the non-zero-mask input contract.
    logic [FIFO_W-1:0] entry_bits;
    assign entry_bits = {data_q[FIFO_W-1 : MASK_LSB+LANES],
                         data_q[MASK_LSB +: LANES]
                             | {{(LANES-1){1'b0}}, 1'b1},
                         data_q[MASK_LSB-1 : 0]};

    smem_pkg::smem_fifo_entry_t fifo_entry;
    assign fifo_entry = entry_bits;

    // Registered stimulus decode: every DUT input below is a flop output.
    logic              push_req_q;
    logic              wb_take_en_q;
    logic              strm_rd_req_q;
    logic              strm_acq_req_q;
    logic              strm_rel_q;
    logic              eng_wr_req_q;
    logic              eng_acq_req_q;
    logic              eng_rel_q;
    logic [ADDR_W-1:0]   strm_addr_q;
    logic [ADDR_W-1:0]   eng_addr_q;
    logic [BANKS-1:0]    eng_mask_q;
    logic [CL_REC_W-1:0] eng_rec_q;
    logic [SEL_W-1:0]    eng_mode_q;
    logic [SEL_W-1:0]    eng_value_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            push_req_q     <= 1'b0;
            wb_take_en_q   <= 1'b0;
            strm_rd_req_q  <= 1'b0;
            strm_acq_req_q <= 1'b0;
            strm_rel_q     <= 1'b0;
            eng_wr_req_q   <= 1'b0;
            eng_acq_req_q  <= 1'b0;
            eng_rel_q      <= 1'b0;
            strm_addr_q    <= '0;
            eng_addr_q     <= '0;
            eng_mask_q     <= '0;
            eng_rec_q      <= '0;
            eng_mode_q     <= '0;
            eng_value_q    <= '0;
        end else begin
            push_req_q     <= ctrl_q[0];
            wb_take_en_q   <= ctrl_q[1];
            strm_rd_req_q  <= ctrl_q[2];
            strm_acq_req_q <= ctrl_q[3] && data_q[5];
            strm_rel_q     <= ctrl_q[3] && data_q[7] && data_q[11];
            eng_wr_req_q   <= ctrl_q[4];
            eng_acq_req_q  <= ctrl_q[5] && data_q[13];
            eng_rel_q      <= ctrl_q[5] && data_q[17] && data_q[19];
            strm_addr_q    <= data_q[ROW_BITS +: ADDR_W];
            eng_addr_q     <= data_q[ROW_BITS+ADDR_W +: ADDR_W];
            eng_mask_q     <= data_q[ROW_BITS+2*ADDR_W +: BANKS];
            eng_rec_q      <= data_q[CL_REC_W-1:0];
            eng_mode_q     <= data_q[CL_REC_W +: SEL_W];
            eng_value_q    <= data_q[CL_REC_W+SEL_W +: SEL_W];
        end
    end

    // ---- DUT --------------------------------------------------------------
    logic                    fifo_push;
    logic                    fifo_full_q;
    logic [SIZE_W-1:0]       fifo_size_q;
    logic                    wb_valid_q;
    logic [WARP_W-1:0]       wb_warp_q;
    logic [DEST_W-1:0]       wb_dest_q;
    logic [LANES*WORD_W-1:0] wb_data_q;
    logic                    wb_take;
    logic                    strm_rd_en;
    logic [ROW_BITS-1:0]     strm_rd_data_q;
    logic                    strm_owned_q;
    logic                    strm_acquire;
    logic                    strm_port_busy_q;
    logic                    eng_wr_en;
    logic                    eng_cl_en;
    logic                    eng_owned_q;
    logic                    eng_acquire;
    logic                    eng_wr_port_busy_q;
    logic [SIZE_W:0]         completions_q;
    logic                    store_path_quiescent_q;

    // The four legality gates, each one flop-to-flop term (see the header).
    assign fifo_push    = push_req_q   && !fifo_full_q;
    assign wb_take      = wb_take_en_q && wb_valid_q;
    assign strm_acquire = strm_acq_req_q && !strm_port_busy_q;
    assign eng_acquire  = eng_acq_req_q  && !eng_wr_port_busy_q;
    assign strm_rd_en   = strm_rd_req_q && strm_owned_q;
    assign eng_wr_en    = eng_wr_req_q  && eng_owned_q;
    assign eng_cl_en    = eng_wr_en;

    // The requester-side grant registers §5.7 puts on this side of each edge.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            strm_owned_q <= 1'b0;
            eng_owned_q  <= 1'b0;
        end else begin
            if (strm_acquire) begin
                strm_owned_q <= 1'b1;
            end else if (strm_rel_q) begin
                strm_owned_q <= 1'b0;
            end
            if (eng_acquire) begin
                eng_owned_q <= 1'b1;
            end else if (eng_rel_q) begin
                eng_owned_q <= 1'b0;
            end
        end
    end

    smem_unit #(
        .ENG_WRITE_CLIENT(ENG_WRITE_CLIENT)
    ) u_smem (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .fifo_push             (fifo_push),
        .fifo_entry            (fifo_entry),
        .fifo_full_q           (fifo_full_q),
        .fifo_size_q           (fifo_size_q),
        .wb_valid_q            (wb_valid_q),
        .wb_warp_q             (wb_warp_q),
        .wb_dest_q             (wb_dest_q),
        .wb_data_q             (wb_data_q),
        .wb_take               (wb_take),
        .strm_rd_en            (strm_rd_en),
        .strm_rd_addr          (strm_addr_q),
        .strm_rd_data_q        (strm_rd_data_q),
        .strm_owned_q          (strm_owned_q),
        .strm_acquire          (strm_acquire),
        .strm_port_busy_q      (strm_port_busy_q),
        .eng_cl_en             (eng_cl_en),
        .eng_cl_rec            (eng_rec_q),
        .eng_cl_mode           (eng_mode_q),
        .eng_cl_value          (eng_value_q),
        .eng_wr_en             (eng_wr_en),
        .eng_wr_addr           (eng_addr_q),
        .eng_wr_mask           (eng_mask_q),
        .eng_wr_data           (data_q[ROW_BITS-1:0]),
        .eng_owned_q           (eng_owned_q),
        .eng_acquire           (eng_acquire),
        .eng_wr_port_busy_q    (eng_wr_port_busy_q),
        .completions_q         (completions_q),
        .store_path_quiescent_q(store_path_quiescent_q)
    );

    // ---- output capture + fold --------------------------------------------
    // Stage 1a: per-bit capture of the outputs that leave the unit as
    // zero-logic functions of committed state, with nothing between the DUT
    // pin and the flop.
    localparam int CTL_W = 1 + 1 + 1 + WARP_W + DEST_W;
    logic [CTL_W-1:0] ctl_cap_q;

    // Stage 1b: partial folds over the registered outputs. Each wide bus is
    // split into PART_W-bit partials so no fold exceeds ~3 LUT levels.
    logic [WB_PARTS-1:0] fold_wb_q;
    logic [RD_PARTS-1:0] fold_rd_q;
    logic                fold_reg_q;

    // Stage 2: one combine flop, which drives the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctl_cap_q  <= '0;
            fold_wb_q  <= '0;
            fold_rd_q  <= '0;
            fold_reg_q <= 1'b0;
            fold_q     <= 1'b0;
        end else begin
            ctl_cap_q  <= {strm_port_busy_q, eng_wr_port_busy_q,
                           store_path_quiescent_q, wb_warp_q, wb_dest_q};
            for (int unsigned k = 0; k < WB_PARTS; k++) begin
                fold_wb_q[k] <= ^wb_data_q[k*PART_W +: PART_W];
            end
            for (int unsigned k = 0; k < RD_PARTS; k++) begin
                fold_rd_q[k] <= ^strm_rd_data_q[k*PART_W +: PART_W];
            end
            fold_reg_q <= ^{fifo_full_q, fifo_size_q, completions_q,
                            wb_valid_q};
            fold_q     <= (^fold_wb_q) ^ (^fold_rd_q) ^ fold_reg_q
                          ^ (^ctl_cap_q);
        end
    end

    assign dout = fold_q;

endmodule
