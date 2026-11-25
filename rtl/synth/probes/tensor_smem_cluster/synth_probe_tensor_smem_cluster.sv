// synth_probe_tensor_smem_cluster — standalone fit-assertion top for
// tensor_smem_cluster at its default shape: CMD_DEPTH 128, SLOTS 2,
// ADMIT_DEPTH 12 (DIM 16 / BANKS 16 from the packages), wrapping one
// tensor_core_cluster and one smem_unit with the §5.7 streamer edge closed
// between them.
//
// RESOURCES are the easy half and are pinned as equalities, because every part
// has already been fit alone: 112 DSP (the array's 256 MACs, three-per-block
// packed, P4) and 86 M10K = 54 on the tensor side (52 for tensor_mem's
// row-parity slices, P6, plus 2 for the command queue's fifo_ram backing
// store, P7/P8) + 32 for the scratchpad's banks (two depth-cascaded blocks
// per 32b x 512 bank, P5's smem configuration / P14). Anything else means the
// fitter inferred storage behind the design's
// back — the tensor half's staging buffer, admit / in-flight / descriptor
// fifo_regs and counters, and the scratchpad's 4 x 2,089 b decoupling FIFO,
// all of which must stay in flops (rule 2). The composition node itself adds
// no storage: it contains no logic at all beyond an elaboration-time geometry
// check that produces no hardware.
//
// TIMING is the question, and this fit is the first that can ask it: THE
// STREAMER EDGE IS NOW A REAL CROSS-MODULE ROUTE. At P10 both halves met a
// top-level pin there — tensor_core_cluster's smem_rd_en/addr went to a
// virtual pin and its smem_rd_data_q came from the probe's shift register;
// smem_unit had not been fit at all. Three legs become measurable only here:
//
//   1. FILL ADDRESS OUT. tensor_stage's read-out port drives smem_rd_en and
//      smem_rd_addr combinationally out of its committed fill state, across
//      the module boundary, into smem_bank_array's per-bank row decode and the
//      2:1 port mux that selects it over a drain step. It terminates in the
//      banks' address registers, so it is one flop-to-M10K-address path — but
//      it is a 15-bit address fanning to 32 blocks, and the two endpoints are
//      in different placement regions by construction.
//   2. FILL DATA BACK. strm_rd_data_q is the bank array's registered output,
//      1,024 bits wide, landing on tensor_stage's fill write fan-out into the
//      ~8 Kb staging buffer. M10K-output-to-fabric with a 1,024-bit spread
//      across a block that also holds 112 DSP is the widest single route in
//      the design.
//   3. THE ACQUISITION ROUND TRIP. smem_unit's strm_port_busy_q leaves as a
//      zero-logic function of its committed state, reaches tensor_stage's
//      acquire decision, and smem_acquire comes back combinationally into the
//      scratchpad's load pop gate. Each end is thin by design and there is no
//      loop (neither backward signal has a path from the forward ones), but
//      the round trip crosses the pair twice in one cycle.
//
// The gate is the same 133 MHz two-tier form P10 landed on and for the same
// reason — see clocks.sdc, which is this probe's own, and the slack floor in
// expected.json. The tensor half's known residual is the global `stall` CE
// broadcast, an SM-level question deferred to full-SM floorplanning; the
// scratchpad is structurally exempt from that freeze and adds nothing to it.
// What the SMEM half CAN move is placement: 86 M10K, 112 DSP and ~48 K
// registers is by a wide margin the largest thing fit on this device so far,
// and P9's staging-buffer margin was already thin before the scratchpad's
// ~11.5 K FF and 32 blocks joined the floor.
//
// Secondary questions the same fit answers: the ALM total for the composed
// node (the budget ledger's row is a sum-of-parts prediction until this
// lands), and whether smem_unit's own three candidate paths — the detector
// cone, the word-serial step loop, the two butterflies' select fan-out (see
// the scratchpad probe's header) — survive placement next to the array.
//
// ---------------------------------------------------------------------
// HARNESS SHAPE — P10's, extended over the scratchpad's three TB-driven edges.
//
//   - The stimulus decode is REGISTERED. Every DUT input is a flop output.
//     The exceptions are single flop-to-flop gates, each the structural
//     obligation a real driver carries: disp_valid_q qualified by the DUT's
//     own full_q (§4.3's occupancy gate), fifo_push by fifo_full_q, wb_take by
//     wb_valid_q, eng_acquire by eng_wr_port_busy_q and eng_cl_en by the
//     harness's own grant register (driving it outside the grant window would
//     silently preempt an in-flight SIMT store drain).
//   - `stall` ESPECIALLY is a flop output, and this is not a formality. It is
//     the signal that fans into every CE pin in the TENSOR half, so driving it
//     as a bare top-level input makes the port-to-CE-network delay the
//     harness's own, not the design's: P10's first pass measured exactly that
//     at -1.438 ns. It is also driven as a STORM rather than a constant —
//     frozen cycles must actually occur, or the fitter folds the CE cone away.
//     It reaches only the tensor half; the scratchpad has no `stall` port, by
//     the §4.7 exemption its header describes.
//
//     It is now a REPLICA BANK, one flop per bit, matching the bank the SM
//     drives it from: the whole point of the replication is that no single
//     driver carries the tensor half's clock-enable fan-out, so a probe that
//     fanned one flop across the bus would price the circuit the replication
//     exists to avoid. `dont_merge` keeps the fitter from collapsing the
//     identical flops back into one, and every bit is folded into the output
//     capture so that a replica whose consumer cone the fitter simplifies is
//     still not swept.
//   - THE FILL DATA IS NOT DRIVEN BY THE HARNESS ANY MORE. At P10 the staging
//     buffer's 1,024-bit fill came from the probe's shift register and had to
//     be all distinct bits or the read mux would collapse. Here it comes out
//     of the real banks, which the harness keeps loaded through the
//     copy-engine write edge from the same shift register — so the
//     distinctness requirement moves to the engine's write-network records,
//     and the fill path is measured through the M10K rather than around it.
//   - The SIMT entry's 2,089 bits are likewise all distinct: the lane
//     addresses ARE the routing decision. active_mask is forced non-zero
//     by ORing lane 0's bit — one gate on one bit, discharging the §2.6 input
//     contract the scratchpad carries unguarded.
//   - The DUT's COMBINATIONAL outputs get a per-bit CAPTURE stage: one flop
//     per bit, wired 1:1 with ZERO logic in between. That is their in-SM
//     consumer shape — each terminates in one register (the scoreboard's
//     counter, the TMEMRD requester's hold, the scheduler's barrier-release
//     AND, the writeback arbiter's tag registers) — and it keeps every output
//     register-terminated for STA without stacking a fold tree on the DUT's
//     combinational cone.
//   - The output fold is PIPELINED, and each 1,024-bit bus is folded in EIGHT
//     128-bit partials rather than one tree: a single 1,024-input XOR is ~10
//     LUT levels of pure harness artifact, the failure mode that cost P9 two
//     fits.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_tensor_smem_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int CMD_DEPTH = tensor_pkg::TENSOR_FIFO_DEPTH;        // 128
    localparam int SLOTS     = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS;  // 2
    localparam int CMD_W     = tensor_pkg::TENSOR_CMD_W;             // 48
    localparam int TROW_W    = tensor_pkg::TMEM_ROW_W;               // 12
    localparam int FULL_W    = tensor_pkg::TMEM_FULL_ROW_BITS;       // 1024
    localparam int TWARP_W   = tensor_pkg::TENSOR_WARP_W;            // 3
    localparam int SIZE_W    = $clog2(CMD_DEPTH + 1);                // 8
    localparam int PUSH_W    = SIZE_W + 1;                           // 9

    localparam int LANES     = smem_pkg::LANES;                      // 32
    localparam int BANKS     = smem_pkg::BANKS;                      // 32
    localparam int WORD_W    = smem_pkg::WORD_W;                     // 32
    localparam int WARP_W    = smem_pkg::WARP_W;                     // 3
    localparam int DEST_W    = smem_pkg::DEST_W;                     // 5
    localparam int FIFO_W    = smem_pkg::FIFO_ENTRY_W;               // 2089
    localparam int FSIZE_W   = $clog2(smem_pkg::FIFO_DEPTH + 1);     // 3
    localparam int SEL_W     = smem_pkg::BANK_SEL_W;                 // 5
    localparam int WREC_W    = smem_pkg::WREC_W;                     // 41
    localparam int CL_REC_W  = BANKS * WREC_W;                       // 1312

    // Bit position of active_mask inside smem_fifo_entry_t: the two
    // LANES x WORD_W payload fields (lane_addr, st_data) sit below it.
    localparam int MASK_LSB  = 2 * LANES * WORD_W;                   // 2048

    // Number of 128-bit partial folds over each 1,024-bit bus.
    localparam int RD_PARTS  = 8;
    localparam int RD_PART_W = FULL_W / RD_PARTS;                    // 128
    // The §4.7 freeze replica bank the SM drives this node from: one copy per
    // freeze-domain consumer, the array's dot-product units and tensor_stage's own
    // per-tile-store slice included (the cluster's FREEZE map holds the
    // assignment, and tensor_stage's holds the map inside it).
    localparam int STALL_REPL = tensor_pkg::TENSOR_ARRAY_DIM + 5
                              + (2 * SLOTS + 1);

    // ---- stimulus ---------------------------------------------------------
    // One FIFO-record-wide shift register supplies the whole SIMT entry (all
    // distinct bits), the copy-engine write payload that keeps the banks
    // loaded, the tensor command record and the TMEMRD row; a small control
    // shifter supplies the request levels.
    logic [FIFO_W-1:0] data_q;
    logic [7:0]        ctrl_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
            ctrl_q <= '0;
        end else begin
            data_q <= {data_q[FIFO_W-2:0], din};
            ctrl_q <= {ctrl_q[6:0], data_q[FIFO_W-1] ^ din};
        end
    end

    tensor_pkg::tensor_cmd_t disp_cmd_q;
    assign disp_cmd_q = data_q[CMD_W-1:0];

    // The SIMT entry, with lane 0's active bit forced high: one OR gate on one
    // bit of a flop output, discharging the non-zero-mask input contract.
    logic [FIFO_W-1:0] entry_bits;
    assign entry_bits = {data_q[FIFO_W-1 : MASK_LSB+LANES],
                         data_q[MASK_LSB +: LANES]
                             | {{(LANES-1){1'b0}}, 1'b1},
                         data_q[MASK_LSB-1 : 0]};

    smem_pkg::smem_fifo_entry_t fifo_entry;
    assign fifo_entry = entry_bits;

    // Registered stimulus decode: every DUT input below is a flop output.
    logic               disp_req_q;
    logic               rd_valid_q;
    logic [TROW_W-1:0]  rd_row_q;
    logic               zero_start;
    (* dont_merge *) logic [STALL_REPL-1:0] stall;
    logic               push_req_q;
    logic               wb_take_en_q;
    logic               eng_wr_req_q;
    logic               eng_acq_req_q;
    logic               eng_rel_q;
    logic [CL_REC_W-1:0] eng_rec_q;
    logic [SEL_W-1:0]    eng_mode_q;
    logic [SEL_W-1:0]    eng_value_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            disp_req_q    <= 1'b0;
            rd_valid_q    <= 1'b0;
            zero_start    <= 1'b0;
            stall <= '0;
            push_req_q    <= 1'b0;
            wb_take_en_q  <= 1'b0;
            eng_wr_req_q  <= 1'b0;
            eng_acq_req_q <= 1'b0;
            eng_rel_q     <= 1'b0;
            rd_row_q      <= '0;
            eng_rec_q     <= '0;
            eng_mode_q    <= '0;
            eng_value_q   <= '0;
        end else begin
            disp_req_q    <= ctrl_q[0];
            rd_valid_q    <= ctrl_q[1] && data_q[3];
            zero_start    <= ctrl_q[2] && data_q[5] && data_q[9];
            // Stall storm: bursty, and REAL. The term must actually go high
            // often enough that the CE cone is exercised rather than
            // constant-folded, and it must come off a flop (see the header).
            stall <= {STALL_REPL{ctrl_q[3] || (data_q[11] && data_q[23])}};
            push_req_q    <= ctrl_q[4];
            wb_take_en_q  <= ctrl_q[5];
            eng_wr_req_q  <= ctrl_q[6];
            eng_acq_req_q <= ctrl_q[7] && data_q[13];
            eng_rel_q     <= ctrl_q[7] && data_q[17] && data_q[19];
            rd_row_q      <= data_q[CMD_W +: TROW_W];
            eng_rec_q     <= data_q[CL_REC_W-1:0];
            eng_mode_q    <= data_q[CL_REC_W +: SEL_W];
            eng_value_q   <= data_q[CL_REC_W+SEL_W +: SEL_W];
        end
    end

    // ---- DUT --------------------------------------------------------------
    logic                    disp_valid_q;
    logic                    full_q;
    logic [SIZE_W-1:0]       size_q;
    logic [PUSH_W-1:0]       pushes_q;
    logic                    drain_parity_valid_q;
    logic                    drain_parity_q;
    logic                    rd_data_valid_q;
    logic [FULL_W-1:0]       rd_data_q;
    logic                    zero_busy_q;
    logic                    smem_req;
    logic                    comp_valid;
    logic [TWARP_W-1:0]      comp_warp;
    tensor_pkg::tensor_op_e  comp_op;
    logic                    rd_stall;
    logic                    fifo_push;
    logic                    fifo_full_q;
    logic [FSIZE_W-1:0]      fifo_size_q;
    logic [FSIZE_W:0]        completions_q;
    logic                    wb_valid_q;
    logic [WARP_W-1:0]       wb_warp_q;
    logic [DEST_W-1:0]       wb_dest_q;
    logic [LANES*WORD_W-1:0] wb_data_q;
    logic                    wb_take;
    logic                    eng_cl_en;
    logic                    eng_owned_q;
    logic                    eng_acquire;
    logic                    eng_wr_port_busy_q;
    logic                    store_path_quiescent_q;

    // The legality gates, each one flop-to-flop term (see the header).
    assign disp_valid_q = disp_req_q   && !full_q;
    assign fifo_push    = push_req_q   && !fifo_full_q;
    assign wb_take      = wb_take_en_q && wb_valid_q;
    assign eng_acquire  = eng_acq_req_q && !eng_wr_port_busy_q;
    assign eng_cl_en    = eng_wr_req_q  && eng_owned_q;

    // The copy engine's grant register — the requester side of §5.7's write
    // handshake, which lives outside the scratchpad. The streamer's twin is
    // inside the DUT now: tensor_stage holds it.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            eng_owned_q <= 1'b0;
        end else if (eng_acquire) begin
            eng_owned_q <= 1'b1;
        end else if (eng_rel_q) begin
            eng_owned_q <= 1'b0;
        end
    end

    tensor_smem_cluster #(
        .CMD_DEPTH    (CMD_DEPTH),
        .SLOTS        (SLOTS),
        .ADMIT_DEPTH  (12),
        .TC_STALL_REPL(STALL_REPL)
    ) u_cluster (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .disp_valid_q          (disp_valid_q),
        .disp_cmd_q            (disp_cmd_q),
        .rd_valid_q            (rd_valid_q),
        .rd_row_q              (rd_row_q),
        .zero_start            (zero_start),
        .full_q                (full_q),
        .size_q                (size_q),
        .pushes_q              (pushes_q),
        .drain_parity_valid_q  (drain_parity_valid_q),
        .drain_parity_q        (drain_parity_q),
        .rd_data_valid_q       (rd_data_valid_q),
        .rd_data_q             (rd_data_q),
        .zero_busy_q           (zero_busy_q),
        .smem_req              (smem_req),
        .comp_valid            (comp_valid),
        .comp_warp             (comp_warp),
        .comp_op               (comp_op),
        .rd_stall              (rd_stall),
        .stall                 (stall),
        .fifo_push             (fifo_push),
        .fifo_entry            (fifo_entry),
        .fifo_full_q           (fifo_full_q),
        .fifo_size_q           (fifo_size_q),
        .completions_q         (completions_q),
        .wb_valid_q            (wb_valid_q),
        .wb_warp_q             (wb_warp_q),
        .wb_dest_q             (wb_dest_q),
        .wb_data_q             (wb_data_q),
        .wb_take               (wb_take),
        .eng_cl_en             (eng_cl_en),
        .eng_cl_rec            (eng_rec_q),
        .eng_cl_mode           (eng_mode_q),
        .eng_cl_value          (eng_value_q),
        .eng_owned_q           (eng_owned_q),
        .eng_acquire           (eng_acquire),
        .eng_wr_port_busy_q    (eng_wr_port_busy_q),
        .store_path_quiescent_q(store_path_quiescent_q)
    );

    // ---- output capture + fold --------------------------------------------
    // Stage 1a: per-bit capture of the outputs that leave the node as
    // COMBINATIONAL wires or as zero-logic functions of committed state, with
    // nothing between the DUT pin and the flop.
    localparam int CTL_W = 1 + TWARP_W + tensor_pkg::TENSOR_OP_W + 1 + 1
                         + 1 + 1 + WARP_W + DEST_W;
    logic [CTL_W-1:0] ctl_cap_q;

    // Stage 1b: partial folds over the registered outputs. Each 1,024-bit bus
    // is split RD_PARTS ways so no fold exceeds ~3 LUT levels.
    logic [RD_PARTS-1:0] fold_rd_q;
    logic [RD_PARTS-1:0] fold_wb_q;
    logic                fold_reg_q;

    // Stage 2: one combine flop, which drives the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctl_cap_q  <= '0;
            fold_rd_q  <= '0;
            fold_wb_q  <= '0;
            fold_reg_q <= 1'b0;
            fold_q     <= 1'b0;
        end else begin
            ctl_cap_q  <= {comp_valid, comp_warp, comp_op, rd_stall, smem_req,
                           eng_wr_port_busy_q, store_path_quiescent_q,
                           wb_warp_q, wb_dest_q};
            for (int unsigned k = 0; k < RD_PARTS; k++) begin
                fold_rd_q[k] <= ^rd_data_q[k*RD_PART_W +: RD_PART_W];
                fold_wb_q[k] <= ^wb_data_q[k*RD_PART_W +: RD_PART_W];
            end
            // Every stall replica is folded in as well: a replica the fitter
            // could sweep is a replica this probe did not price.
            fold_reg_q <= ^{full_q, size_q, pushes_q, drain_parity_valid_q,
                            drain_parity_q, rd_data_valid_q, zero_busy_q,
                            fifo_full_q, fifo_size_q, completions_q,
                            wb_valid_q, stall};
            fold_q     <= (^fold_rd_q) ^ (^fold_wb_q) ^ fold_reg_q
                          ^ (^ctl_cap_q);
        end
    end

    assign dout = fold_q;

endmodule
