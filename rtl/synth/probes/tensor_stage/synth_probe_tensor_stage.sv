// synth_probe_tensor_stage — standalone fit-assertion top for tensor_stage at
// its default shape: SLOTS = 2, DIM = 16, BANKS = 16, ADMIT_DEPTH = 12.
//
// The probe question is the READ-OUT PATH. The staging buffer is a flop array
// by decision (no RAM, no wrapper — see the unit header's geometry rationale),
// so the storage itself is uninteresting: ~8 Kb of registers that must land as
// 0 M10K and 0 DSP, and anything else means the fitter inferred memory behind
// the design's back. What is not obvious is whether the read-out closes
// 150 MHz on this device.
//
// The first pass answered that: it did NOT. The single-cycle read-out missed
// by -0.267 ns on {a,w}_swz_q -> {a,w}_rd_data_q — the swizzle-key XOR, the
// 32:1 select, the 128-bit mux and the bypass qualification all in one cycle.
// The unit now splits that into a registered one-hot SELECT stage and a flat
// AND-OR MUX stage, so this probe re-asks the question of the split form: does
// the SELECT stage (key forward mux -> XOR -> 5:32 decode -> flop, plus the
// bypass compare against the in-flight fill) and does the MUX stage (40-term
// one-hot AND-OR over 128 bits -> flop) each close, and what does the buffer
// plus its 512-bit write fan-out cost in ALMs?
//
// What this probe does NOT measure: the cross-module path from the sequencer's
// start decision into the (combinational) index port. The stimulus here comes
// straight off flops, so the SELECT stage is measured from a register, which
// is the unit's own truth; the sequencer-side leg is a cluster-fit question.
//
// Secondary questions the same fit answers: the ALM cost of ~8 Kb of buffer
// plus its 512-bit-wide write path (the ledger row in
// resources/fpga_resource_budget.md), and whether the fill address generator,
// the slot lifetime counters and the ownership handshake add anything to the
// critical path.
//
// Reading the numbers: the register count includes this probe's own 512-bit
// stimulus shift register, which is ~0.5 K flops of scaffolding on top of the
// unit's ~8 K of buffer. The stimulus MUST be 512 distinct bits — a
// replicated or constant fill would let the fitter collapse the very read mux
// the probe exists to measure.
//
// Everything is registered on both sides so nothing can be trimmed and STA
// sees real reg->reg paths. Two harness details matter, both because the first
// pass's WORST path (-0.341 ns) was the harness itself, not the DUT:
//
//   - The stimulus decode is REGISTERED. Every DUT input is a flop output, not
//     a gate on top of one; the sole exception is str_take, which must be
//     qualified by the DUT's own str_valid to stay interface-legal.
//   - `stall` is a REPLICA BANK, one flop per bit, matching the bank the SM
//     drives it from. The whole point of the replication is that no single
//     driver carries the staging buffer's clock-enable load — thousands of CE
//     pins — so a probe that fanned one flop across the bus would price the
//     circuit the replication exists to avoid. `dont_merge` keeps the fitter
//     from collapsing the identical flops back into one, and every bit is
//     folded into the output capture so that a replica whose consumer cone the
//     fitter simplifies is still not swept.
//   - The output fold is PIPELINED: per-group partial XOR registers, then a
//     second-stage combine into one output register, keeping I/O at 4 pins
//     under VIRTUAL_PIN. A single ~350-bit XOR tree stacked on the DUT's
//     combinational outputs was the harness's own critical path and told us
//     nothing about the design.
//
// The fold's first stage is still the capture flop for the DUT's COMBINATIONAL
// outputs (seq_take, smem_acquire, smem_rd_en/addr, the str_* view): they leave
// the unit unregistered by design, and the probe — not the unit — provides the
// endpoint that makes them real reg->reg paths, which is what the sequencer and
// the SMEM banks will do.
//
// The requests are gated by the DUT's own legality flags — str_take by
// str_valid — which is the structural obligation a real consumer carries.
//
// start_gap is driven from the stimulus rather than tied off. Tying it low
// would leave `!start_gap` constant-true and let the fitter collapse the
// SMEM request condition's qualified TMEMLD term back to its unqualified
// form, dropping the very gate the cluster composition depends on out of
// the measured cone. In the cluster it comes from tensor_seq's flops, so a
// flop output is the faithful shape.
//
// Synthesis-only: never simulated, never part of the SM. Probe assertions live
// in expected.json, checked by ../common/parse_fit.py. Written to the
// conservative multi-frontend subset (explicit widths, no apostrophe casts):
// Quartus Lite is one of the consumers.
module synth_probe_tensor_stage (
    input  logic clk,
    input  logic rst_n,
    input  logic din,
    output logic dout
);

    localparam int SLOTS   = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS;  // 2
    localparam int DIM     = tensor_pkg::TENSOR_ARRAY_DIM;         // 16
    localparam int BANKS   = tensor_pkg::SMEM_BANKS;               // 16
    localparam int CMD_W   = tensor_pkg::TENSOR_CMD_W;             // 48
    localparam int FILL_W  = BANKS * 32;                           // 512
    localparam int CHUNK_W = DIM * tensor_pkg::TENSOR_ACT_W;       // 128
    localparam int SLOT_W  = $clog2(SLOTS);                        // 1
    localparam int ROW_W   = $clog2(DIM);                          // 4
    localparam int ADDR_W  = tensor_pkg::SMEM_ADDR_W;              // 15
    localparam int FULL_W  = tensor_pkg::TMEM_FULL_ROW_BITS;       // 1024
    // The TMEMLD assembly register: every burst beat but the last, mirroring
    // the unit's port width.
    localparam int HOLD_W  = (FULL_W > FILL_W) ? (FULL_W - FILL_W) : FILL_W;
    // Number of 128-bit partial folds over it: a wide XOR tree in one stage is
    // harness critical path, even off a registered output.
    localparam int HOLD_PARTS = HOLD_W / CHUNK_W;                  // 4
    // The §4.7 freeze replica bank the cluster drives this unit from: one copy
    // per tile store — weight and activation, per pair slot — plus one for the
    // control state (the unit's FREEZE map holds the assignment).
    localparam int STALL_REPL = 2 * SLOTS + 1;                     // 5

    // ---- stimulus ---------------------------------------------------------
    // One 512-bit shift register supplies the fill return (all distinct
    // bits), the command record, and the read indices; a small control shifter
    // supplies the handshake requests.
    logic [FILL_W-1:0] data_q;
    logic [7:0]        ctrl_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            data_q <= '0;
            ctrl_q <= '0;
        end else begin
            data_q <= {data_q[FILL_W-2:0], din};
            ctrl_q <= {ctrl_q[6:0], data_q[FILL_W-1] ^ din};
        end
    end

    tensor_pkg::tensor_cmd_t seq_cmd_q;
    assign seq_cmd_q = data_q[CMD_W-1:0];

    // Registered stimulus decode: every DUT input below is a flop output.
    logic                seq_valid_q;
    logic                inflight_full_q;
    logic                w_rd_en;
    logic [SLOT_W-1:0]   w_rd_slot;
    logic [ROW_W-1:0]    w_rd_row;
    logic                a_rd_en;
    logic [SLOT_W-1:0]   a_rd_slot;
    logic [ROW_W-1:0]    a_rd_row;
    logic                smem_port_busy_q;
    (* dont_merge *) logic [STALL_REPL-1:0] stall;
    logic                take_en_q;
    logic                start_gap;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            seq_valid_q      <= 1'b0;
            inflight_full_q  <= 1'b0;
            w_rd_en          <= 1'b0;
            a_rd_en          <= 1'b0;
            smem_port_busy_q <= 1'b0;
            stall <= '0;
            take_en_q        <= 1'b0;
            start_gap        <= 1'b0;
            w_rd_slot        <= '0;
            a_rd_slot        <= '0;
            w_rd_row         <= '0;
            a_rd_row         <= '0;
        end else begin
            seq_valid_q      <= ctrl_q[0];
            inflight_full_q  <= ctrl_q[1] && data_q[3];
            w_rd_en          <= ctrl_q[2];
            a_rd_en          <= ctrl_q[3];
            smem_port_busy_q <= ctrl_q[4] && data_q[5];
            // Stall storm: bursty, and REAL. The term must actually go high
            // often enough that the CE cone is exercised rather than
            // constant-folded, and every replica must come off its own flop
            // (see the header).
            stall <= {STALL_REPL{ctrl_q[5] && data_q[7]}};
            take_en_q        <= ctrl_q[6];
            start_gap        <= ctrl_q[7] && data_q[13];
            w_rd_slot        <= data_q[CMD_W +: SLOT_W];
            a_rd_slot        <= data_q[CMD_W+SLOT_W +: SLOT_W];
            w_rd_row         <= data_q[CMD_W+2*SLOT_W +: ROW_W];
            a_rd_row         <= data_q[CMD_W+2*SLOT_W+ROW_W +: ROW_W];
        end
    end

    // ---- DUT --------------------------------------------------------------
    logic                str_valid;
    logic                str_queued;
    tensor_pkg::tensor_cmd_t str_cmd;
    logic [SLOT_W-1:0]   str_w_slot;
    logic [SLOT_W-1:0]   str_a_slot;
    logic                str_uses_slot;
    logic                str_ready;
    logic                str_ready_next3;
    logic                w_rd_valid_q;
    logic [CHUNK_W-1:0]  w_rd_data_q;
    logic                a_rd_valid_q;
    logic [CHUNK_W-1:0]  a_rd_data_q;
    logic                smem_rd_en;
    logic [ADDR_W-1:0]   smem_rd_addr;
    logic                burst_data_valid_q;
    logic [HOLD_W-1:0]   burst_hold_q;
    logic                smem_req;
    logic                smem_owned_q;
    logic                smem_acquire;
    logic                seq_take;
    logic                str_take;

    assign str_take = take_en_q && str_valid;

    tensor_stage #(
        .SLOTS        (SLOTS),
        .DIM          (DIM),
        .BANKS        (BANKS),
        .ADMIT_DEPTH  (12),
        .TS_STALL_REPL(STALL_REPL)
    ) u_stage (
        .clk               (clk),
        .rst_n             (rst_n),
        .seq_valid_q       (seq_valid_q),
        .seq_cmd_q         (seq_cmd_q),
        .inflight_full_q   (inflight_full_q),
        .str_valid         (str_valid),
        .str_queued        (str_queued),
        .str_cmd           (str_cmd),
        .str_w_slot        (str_w_slot),
        .str_a_slot        (str_a_slot),
        .str_uses_slot     (str_uses_slot),
        .str_ready         (str_ready),
        .str_ready_next3   (str_ready_next3),
        .w_rd_en           (w_rd_en),
        .w_rd_slot         (w_rd_slot),
        .w_rd_row          (w_rd_row),
        .a_rd_en           (a_rd_en),
        .a_rd_slot         (a_rd_slot),
        .a_rd_row          (a_rd_row),
        .w_rd_valid_q      (w_rd_valid_q),
        .w_rd_data_q       (w_rd_data_q),
        .a_rd_valid_q      (a_rd_valid_q),
        .a_rd_data_q       (a_rd_data_q),
        .smem_rd_en        (smem_rd_en),
        .smem_rd_addr      (smem_rd_addr),
        .smem_rd_data_q    (data_q),
        .burst_data_valid_q(burst_data_valid_q),
        .burst_hold_q      (burst_hold_q),
        .smem_req          (smem_req),
        .smem_owned_q      (smem_owned_q),
        .smem_port_busy_q  (smem_port_busy_q),
        .seq_take          (seq_take),
        .smem_acquire      (smem_acquire),
        .str_take          (str_take),
        .start_gap         (start_gap),
        .stall             (stall)
    );

    // ---- output capture + fold --------------------------------------------
    // The DUT's COMBINATIONAL outputs get a per-bit CAPTURE stage: one flop
    // per bit, wired 1:1 with ZERO logic in between. That is exactly their
    // in-cluster consumer shape — each terminates in one register (the grant
    // register, tensor_cmd_fe's pop path, the bank address register) — and it
    // keeps every output register-terminated for STA without stacking the
    // probe's own fold tree on top of the DUT's combinational cone. Folding
    // them in the same cycle added 2-3 ALM levels of pure harness artifact,
    // which is what the second P9 pass measured on the admission cone.
    localparam int CTL_W = 4 + ADDR_W + 2 + CMD_W + 2*SLOT_W + 3;   // str_valid + str_queued
    logic [CTL_W-1:0] ctl_cap_q;

    // Registered outputs and the wide data buses keep the partial-fold form:
    // they are already flop-to-flop, so no capture stage is owed.
    logic                  fold_w_q;
    logic                  fold_a_q;
    logic                  fold_reg_q;
    logic [HOLD_PARTS-1:0] fold_hold_q;
    logic                  fold_q;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ctl_cap_q   <= '0;
            fold_w_q    <= 1'b0;
            fold_a_q    <= 1'b0;
            fold_reg_q  <= 1'b0;
            fold_hold_q <= '0;
            fold_q      <= 1'b0;
        end else begin
            ctl_cap_q  <= {seq_take, smem_acquire, smem_req, smem_rd_en,
                           smem_rd_addr, str_valid, str_queued, str_cmd, str_w_slot,
                           str_a_slot, str_uses_slot, str_ready,
                           str_ready_next3};
            fold_w_q   <= ^w_rd_data_q;
            fold_a_q   <= ^a_rd_data_q;
            // Every stall replica is folded in as well: a replica the
            // fitter could sweep is a replica this probe did not price.
            fold_reg_q <= ^{w_rd_valid_q, a_rd_valid_q, burst_data_valid_q,
                            smem_owned_q, stall};
            for (int unsigned k = 0; k < HOLD_PARTS; k++) begin
                fold_hold_q[k] <= ^burst_hold_q[k*CHUNK_W +: CHUNK_W];
            end
            fold_q     <= fold_w_q ^ fold_a_q ^ fold_reg_q ^ (^ctl_cap_q)
                        ^ (^fold_hold_q);
        end
    end
    assign dout = fold_q;

endmodule
