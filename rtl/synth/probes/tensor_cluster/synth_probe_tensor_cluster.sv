// synth_probe_tensor_cluster — standalone fit-assertion top for
// tensor_core_cluster at its default shape: CMD_DEPTH 128, SLOTS 2,
// ADMIT_DEPTH 12 (DIM 16 / BANKS 16 from tensor_pkg).
//
// RESOURCES are the easy half and are pinned as equalities, because every part
// has already been fit alone: 112 DSP (the array's 256 MACs, three-per-block
// packed, P4) and 54 M10K — 52 for tensor_mem's row-parity slices (P6) plus 2
// for the command queue's fifo_ram backing store (P7/P8). Anything else means
// the fitter inferred storage behind the design's back somewhere in the
// orchestrator (a rule-2 violation: tensor_stage's 8 Kb buffer, the admit /
// in-flight / descriptor fifo_regs and every counter here must stay in flops).
//
// TIMING is the question. Two watch items, both of which only exist once the
// six units share a placement:
//
//   1. THE SEQUENCER -> STAGE INDEX LEG, measured here for the first time.
//      tensor_stage's read-out port takes its address COMBINATIONALLY (its
//      header's read-out section: the port's registers sit inside it, so the
//      address arrives unregistered). So the real path is tensor_seq's beat
//      counters and slot mux -> across the module boundary -> tensor_stage's
//      INDEX CAPTURE flops, which is where that leg now terminates. P9
//      measured the SELECT decode from a register inside a lone tensor_stage;
//      nothing has ever measured the leg that drives it. Both units were
//      designed to keep it thin — tensor_seq's index legs are counter-direct
//      with at most one 2:1 mux, by explicit design decision — and this fit is
//      the check.
//
//   2. TENSOR_STAGE'S OWN MARGIN UNDER CLUSTER PLACEMENT PRESSURE. P9 closed
//      at +0.067 ns standalone, which is thin enough that placement is a real
//      variable: in the cluster the fitter is also placing 256 PEs across 112
//      DSP blocks (P4's note that three-per-block sharing scatters PE fabric)
//      and 54 M10K of TMEM and command queue, so the staging buffer's ~8 Kb of
//      registers and its two 32:1 x 128 b read muxes no longer get their pick
//      of the fabric. A regression here is a placement result, not a logic
//      one, and it is the reason P9's harvest entry says "re-check at the
//      cluster fit".
//
// Secondary questions the same fit answers: the ALM total for the whole
// cluster (the budget ledger's cluster row is a sum-of-parts prediction until
// this lands), whether tensor_drain's 13-bit sweep + two-cycle lookahead and
// tensor_cmd_fe's two-queue handoff add anything to the critical path, and
// whether the node's own 1,024-bit overwrite mux matters (it should not — one
// gate on the select of a 1,024-bit 2:1, whose low half now comes from the
// streamer's assembly register instead of straight off the return bus).
//
// HARNESS SHAPE — the P9 lesson, applied from the start: no fold logic on a
// measured path.
//
//   - The stimulus decode is REGISTERED. Every DUT input is a flop output; the
//     sole exception is disp_valid_q, which is qualified by the DUT's own
//     full_q because "disp_valid_q while full_q" is undefined behavior and the
//     §4.3 occupancy gate is the structural obligation a real dispatch side
//     carries. That is one flop-to-flop AND, not a decode.
//   - `stall` ESPECIALLY is a flop output, and this is not a formality. It is
//     the signal that fans into every CE pin in the cluster, so driving it as a
//     bare top-level input makes the port-to-CE-network delay the harness's
//     own, not the design's: the first P10 pass measured `stall -> w_rd_sel_q[*]`
//     at -1.438 ns, a pure probe artifact. It is also driven as a STORM rather
//     than a constant — frozen cycles must actually occur, or the fitter folds
//     the CE cone away and the measurement covers a circuit the SM will not
//     build.
//
//     It is now a REPLICA BANK, one flop per bit, matching the bank the SM
//     drives it from: the whole point of the replication is that no single
//     driver carries the cluster's clock-enable fan-out, so a probe that fanned
//     one flop across the bus would price the circuit the replication exists to
//     avoid. `dont_merge` keeps the fitter from collapsing the identical flops
//     back into one, and every bit is folded into the output capture so that a
//     replica whose consumer cone the fitter simplifies is still not swept.
//   - The stimulus MUST be 512 distinct bits — one whole scratchpad bank row.
//     smem_rd_data_q is both the staging buffer's fill write and the last beat
//     of the TMEMLD overwrite payload; a replicated or constant fill would let
//     the fitter collapse the very read mux and write fan-out this probe
//     exists to measure.
//   - The DUT's COMBINATIONAL outputs get a per-bit CAPTURE stage: one flop
//     per bit, wired 1:1 with ZERO logic in between. That is their in-cluster
//     consumer shape — each terminates in one register (the scoreboard's
//     counter, the bank address register, the SMEM unit's pop gate, the
//     TMEMRD requester's hold) — and it keeps every output register-terminated
//     for STA without stacking a fold tree on the DUT's combinational cone.
//   - The output fold is PIPELINED, and the 1,024-bit TMEMRD return is folded
//     in EIGHT 128-bit partials rather than one tree: a single 1,024-input XOR
//     is ~10 LUT levels of pure harness artifact, which is exactly the failure
//     mode that cost P9 two fits.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_tensor_cluster (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int CMD_DEPTH = tensor_pkg::TENSOR_FIFO_DEPTH;         // 128
    localparam int SLOTS     = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS;   // 2
    localparam int BANKS     = tensor_pkg::SMEM_BANKS;                // 16
    localparam int CMD_W     = tensor_pkg::TENSOR_CMD_W;              // 48
    localparam int FILL_W    = BANKS * 32;                            // 512
    localparam int ROW_W     = tensor_pkg::TMEM_ROW_W;                // 12
    localparam int FULL_W    = tensor_pkg::TMEM_FULL_ROW_BITS;        // 1024
    localparam int ADDR_W    = tensor_pkg::SMEM_ADDR_W;               // 15
    localparam int WARP_W    = tensor_pkg::TENSOR_WARP_W;             // 3
    localparam int SIZE_W    = $clog2(CMD_DEPTH + 1);                 // 8
    localparam int PUSH_W    = SIZE_W + 1;                            // 9

    // Number of 128-bit partial folds over the TMEMRD return.
    localparam int RD_PARTS  = 8;
    localparam int RD_PART_W = FULL_W / RD_PARTS;                     // 128
    // The §4.7 freeze replica bank the SM drives this node from: one copy per
    // freeze-domain consumer, the array's dot-product units and tensor_stage's own
    // per-tile-store slice included (the cluster's FREEZE map holds the
    // assignment, and tensor_stage's holds the map inside it).
    localparam int STALL_REPL = tensor_pkg::TENSOR_ARRAY_DIM + 5
                              + (2 * SLOTS + 1);

    // ---- stimulus ---------------------------------------------------------
    // One 512-bit shift register supplies the scratchpad return (all
    // distinct bits), the command record and the TMEMRD row; a small control
    // shifter supplies the request levels.
    logic [FILL_W-1:0] data_q;
    logic [4:0]        ctrl_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
            ctrl_q <= '0;
        end else begin
            data_q <= {data_q[FILL_W-2:0], din};
            ctrl_q <= {ctrl_q[3:0], data_q[FILL_W-1] ^ din};
        end
    end

    tensor_pkg::tensor_cmd_t disp_cmd_q;
    assign disp_cmd_q = data_q[CMD_W-1:0];

    // Registered stimulus decode: every DUT input below is a flop output.
    logic             disp_req_q;
    logic             rd_valid_q;
    logic [ROW_W-1:0] rd_row_q;
    logic             zero_start;
    logic             smem_port_busy_q;
    (* dont_merge *) logic [STALL_REPL-1:0] stall;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            disp_req_q       <= 1'b0;
            rd_valid_q       <= 1'b0;
            zero_start       <= 1'b0;
            smem_port_busy_q <= 1'b0;
            stall <= '0;
            rd_row_q         <= '0;
        end else begin
            disp_req_q       <= ctrl_q[0];
            rd_valid_q       <= ctrl_q[1] && data_q[3];
            zero_start       <= ctrl_q[2] && data_q[5] && data_q[9];
            smem_port_busy_q <= ctrl_q[3] && data_q[7];
            // Stall storm: bursty, and REAL. The term must actually go high
            // often enough that the CE cone is exercised rather than
            // constant-folded, and it must come off a flop (see the header).
            stall <= {STALL_REPL{ctrl_q[4] || (data_q[11] && data_q[23])}};
            rd_row_q         <= data_q[CMD_W +: ROW_W];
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
    logic                    smem_rd_en;
    logic [ADDR_W-1:0]       smem_rd_addr;
    logic                    smem_req;
    logic                    smem_owned_q;
    logic                    comp_valid;
    logic [WARP_W-1:0]       comp_warp;
    tensor_pkg::tensor_op_e  comp_op;
    logic                    smem_acquire;
    logic                    rd_stall;

    // The one legality gate: the §4.3 occupancy gate's obligation, restated as
    // the structural guard a real dispatch side carries.
    assign disp_valid_q = disp_req_q && !full_q;

    tensor_core_cluster #(
        .CMD_DEPTH    (CMD_DEPTH),
        .SLOTS        (SLOTS),
        .ADMIT_DEPTH  (12),
        .TC_STALL_REPL(STALL_REPL)
    ) u_cluster (
        .clk                 (clk),
        .rst_n               (rst_n),
        .disp_valid_q        (disp_valid_q),
        .disp_cmd_q          (disp_cmd_q),
        .rd_valid_q          (rd_valid_q),
        .rd_row_q            (rd_row_q),
        .zero_start          (zero_start),
        .smem_rd_data_q      (data_q),
        .smem_port_busy_q    (smem_port_busy_q),
        .full_q              (full_q),
        .size_q              (size_q),
        .pushes_q            (pushes_q),
        .drain_parity_valid_q(drain_parity_valid_q),
        .drain_parity_q      (drain_parity_q),
        .rd_data_valid_q     (rd_data_valid_q),
        .rd_data_q           (rd_data_q),
        .zero_busy_q         (zero_busy_q),
        .smem_rd_en          (smem_rd_en),
        .smem_rd_addr        (smem_rd_addr),
        .smem_req            (smem_req),
        .smem_owned_q        (smem_owned_q),
        .comp_valid          (comp_valid),
        .comp_warp           (comp_warp),
        .comp_op             (comp_op),
        .smem_acquire        (smem_acquire),
        .rd_stall            (rd_stall),
        .stall               (stall)
    );

    // ---- output capture + fold --------------------------------------------
    // Stage 1a: per-bit capture of the COMBINATIONAL outputs, zero logic
    // between the DUT pin and the flop.
    localparam int CTL_W = 1 + WARP_W + tensor_pkg::TENSOR_OP_W + 1 + 1
                         + 1 + ADDR_W + 1;
    logic [CTL_W-1:0] ctl_cap_q;

    // Stage 1b: partial folds over the registered outputs. The 1,024-bit
    // TMEMRD return is split RD_PARTS ways so no fold exceeds ~3 LUT levels.
    logic [RD_PARTS-1:0] fold_rd_q;
    logic                fold_reg_q;

    // Stage 2: one combine flop, which drives the (virtual) output pin.
    logic fold_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctl_cap_q  <= '0;
            fold_rd_q  <= '0;
            fold_reg_q <= 1'b0;
            fold_q     <= 1'b0;
        end else begin
            ctl_cap_q  <= {comp_valid, comp_warp, comp_op, smem_acquire,
                           rd_stall, smem_rd_en, smem_rd_addr, smem_req};
            for (int unsigned k = 0; k < RD_PARTS; k++) begin
                fold_rd_q[k] <= ^rd_data_q[k*RD_PART_W +: RD_PART_W];
            end
            // Every stall replica is folded in as well: a replica the fitter
            // could sweep is a replica this probe did not price.
            fold_reg_q <= ^{full_q, size_q, pushes_q, drain_parity_valid_q,
                            drain_parity_q, rd_data_valid_q, zero_busy_q,
                            smem_owned_q, stall};
            fold_q     <= (^fold_rd_q) ^ fold_reg_q ^ (^ctl_cap_q);
        end
    end

    assign dout = fold_q;

endmodule
