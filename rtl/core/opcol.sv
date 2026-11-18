// opcol -- the §4.4 operand-collect stage: one registered sideband rank beside the GPRF's own
// read pipeline, collecting both operands in one cycle so it never stalls issue (§4.3).
//
// Spec: §4.4 (operand collect), §4.5 (pull-model dispatch), §4.7 (freeze), §6.5 (ECALL).
// Sim mirror: timing/operand_collector.cpp (OperandCollector); timing_discipline rows 6/7/18.
//
// Ports:
//   is_*        REGISTERED forward in: warp_scheduler's issue face, held through a freeze.
//   gr_*        COMBINATIONAL forward out: gprf_file read addresses, captured at the edge.
//   dp_*        REGISTERED forward out: the dispatch sideband; the operands stand beside it on
//               gprf_file's read-data registers the same cycle. No per-unit valid, no accept.
//   deact_*     REGISTERED forward out: the §6.5 ECALL warp deactivation, to warp_scheduler.
//   wb_stall_q  REGISTERED backward in: wb_arbiter's stall; high = this cycle is frozen.
//
// Schedule (N = the issue stage's evaluate cycle): the issue face stands during N+3 and drives
// the read addresses; the dispatch face (dp_* plus operands) stands during N+4, and units accept
// at its end. Every §4.7 offset (issue_pkg::WB_OFF_*) is 4 plus the unit's depth from accept.
//
// Invariants:
//   1. A frozen cycle holds dp_* and the read data; the next cycle re-reads the same addresses.
//   2. deact_valid_q iff the dispatched unit is UNIT_SYSTEM: ECALL; others are issue-consumed.
//   3. deact_valid_q stands for exactly one unfrozen cycle per dispatched ECALL.
//   4. Panic-drain occupancy (timing_discipline row 3) is dp_valid_q.
module opcol (
    input  logic                          clk,
    input  logic                          rst_n,

    // Issue face in (REGISTERED forward, §4.3): warp_scheduler's flop outputs.
    input  logic                          is_valid_q,
    input  dispatch_pkg::dispatch_bundle_t is_bundle_q,

    // GPRF read drive out (COMBINATIONAL forward): both ports read on every issue; an unused
    // operand slot reads harmlessly (§4.4).
    output logic                          gr_en_a,
    output logic [dispatch_pkg::WARP_W-1:0] gr_warp_a,
    output logic [dispatch_pkg::DEST_W-1:0] gr_reg_a,
    output logic                          gr_en_b,
    output logic [dispatch_pkg::WARP_W-1:0] gr_warp_b,
    output logic [dispatch_pkg::DEST_W-1:0] gr_reg_b,

    // Dispatch face out (REGISTERED forward): consumers self-select on dp_bundle_q.unit (§4.5);
    // the scheduler's issue bookkeeping guarantees the target can take it (§4.3).
    output logic                          dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t dp_bundle_q,

    // Warp deactivation out (REGISTERED forward, §6.5): stands while a dispatched ECALL presents.
    output logic                          deact_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0] deact_warp_q,

    // §4.7 registered writeback stall: high = this cycle is frozen.
    input  logic                          wb_stall_q
);

    // Read drive off the issue face, gated by the freeze so the read data holds.
    logic issue_go;
    assign issue_go  = is_valid_q && !wb_stall_q;
    assign gr_en_a   = issue_go;
    assign gr_en_b   = issue_go;
    assign gr_warp_a = is_bundle_q.warp;
    assign gr_warp_b = is_bundle_q.warp;
    assign gr_reg_a  = is_bundle_q.rs1;
    assign gr_reg_b  = is_bundle_q.rs2;

    // The sideband rank; deact_valid_q is gated and frozen with it.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dp_valid_q    <= 1'b0;
            deact_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            dp_valid_q    <= is_valid_q;
            deact_valid_q <= is_valid_q
                          && (is_bundle_q.unit == dispatch_pkg::UNIT_SYSTEM);
        end
    end

    // no-reset: dp_bundle_q is only consumed when dp_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (issue_go) begin
            dp_bundle_q <= is_bundle_q;
        end
    end

    // Valid while deact_valid_q, which is set only on an edge that also captured dp_bundle_q.
    assign deact_warp_q = dp_bundle_q.warp;

endmodule
