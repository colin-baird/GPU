// opcol — the operand-collect stage (spec §4.4): the single-slot pipeline
// stage between issue and functional-unit dispatch. Every instruction reads
// at most two GPRF operands and completes operand collection in ONE cycle,
// so the slot is free for the next issue every cycle and the stage imposes
// no cooldown on the scheduler (§4.3) — structurally, the stage is one
// registered sideband rank riding beside the GPRF's own read pipeline.
//
// SCHEDULE (the sim's edge-for-edge mirror, timing_discipline rows 6/7).
// The issue face presents during cycle N+1 (the producer's registered output
// of an issue decision at N). This stage drives the GPRF read addresses
// straight off that face during N+1 — the banks capture them at the edge —
// and pipes the bundle through its one flop rank, so during N+2 the dispatch
// face stands complete: dp_valid_q/dp_bundle_q out of this module, the two
// operand vectors out of gprf_file's read-data registers beside it (the
// cluster's dispatch face is the pair). A consuming unit's accept register
// captures at the end of N+2, so a 1-cycle unit's result would reach the
// arbiter at N+3: every §4.7 offset is these three registered issue-path
// edges plus the unit's own depth (the 4-stage ALU lands at offset 6).
//
// FREEZE (§4.7 writeback stall). wb_stall gates BOTH the sideband rank and
// the GPRF read enables, so a frozen cycle holds dp_* and the banks' read
// data alike (the wrapper's hold clause) and the re-presented cycle after
// the stall re-reads the identical addresses. The safe-re-read invariant —
// the stall-cycle's load writeback can never alias a held read address — is
// the §8 scoreboard guarantee (gprf_file header).
//
// TMMA needs no special case here: rs2 already carries the rd-field source
// (decode-side field mux, §4.4 / dispatch_pkg).
//
// The panic-drain occupancy query (timing row 3 — never an issue gate) is
// dp_valid_q itself: the stage is drained iff no dispatch presentation
// stands.
module opcol (
    input  logic                          clk,
    input  logic                          rst_n,

    // Issue face in (REGISTERED forward: the warp scheduler's — for now the
    // TB's — flop outputs, spec §4.3; PROVISIONAL until scheduler bring-up).
    // The producer holds the face frozen through a wb_stall cycle.
    input  logic                          is_valid_q,
    input  dispatch_pkg::dispatch_bundle_t is_bundle_q,

    // GPRF read drive out (COMBINATIONAL forward: the synchronous-RAM
    // address-port shape — gprf_file's banks capture these at the edge;
    // nothing else reads them). Both ports are driven on every issue
    // (§4.4: at most two operands, unused slots read harmlessly).
    output logic                          gr_en_a,
    output logic [dispatch_pkg::WARP_W-1:0] gr_warp_a,
    output logic [dispatch_pkg::DEST_W-1:0] gr_reg_a,
    output logic                          gr_en_b,
    output logic [dispatch_pkg::WARP_W-1:0] gr_warp_b,
    output logic [dispatch_pkg::DEST_W-1:0] gr_reg_b,

    // Dispatch face out (REGISTERED forward): the sideband half — the
    // operand vectors stand beside it on gprf_file's read-data ports, valid
    // the same cycle. Consumers self-select on dp_bundle_q.unit (§4.5 pull
    // model); there is no per-unit valid and no accept backpressure (§4.3:
    // the scheduler's issue bookkeeping guarantees the target can take it).
    output logic                          dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t dp_bundle_q,

    // Backward control (COMBINATIONAL: producer wb_arbiter, §4.7 writeback
    // stall; asserted = blocking — freezes this rank and the GPRF reads).
    input  logic                          wb_stall
);

    // GPRF read drive: straight off the registered issue face, gated by the
    // freeze so a stalled cycle re-presents identical reads after the hold.
    assign gr_en_a   = is_valid_q && !wb_stall;
    assign gr_warp_a = is_bundle_q.warp;
    assign gr_reg_a  = is_bundle_q.rs1;
    assign gr_en_b   = is_valid_q && !wb_stall;
    assign gr_warp_b = is_bundle_q.warp;
    assign gr_reg_b  = is_bundle_q.rs2;

    // The sideband rank: the stage's one flop group.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dp_valid_q <= 1'b0;
        end else if (!wb_stall) begin
            dp_valid_q <= is_valid_q;
        end
    end

    // no-reset: dp_bundle_q is only consumed when dp_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (is_valid_q && !wb_stall) begin
            dp_bundle_q <= is_bundle_q;
        end
    end

endmodule
