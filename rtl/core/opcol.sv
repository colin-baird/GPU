// opcol — the operand-collect stage (spec §4.4): the single-slot pipeline
// stage between issue and functional-unit dispatch. Every instruction reads
// at most two GPRF operands and completes operand collection in ONE cycle,
// so the slot is free for the next issue every cycle and the stage imposes
// no cooldown on the scheduler (§4.3) — structurally, the stage is one
// registered sideband rank riding beside the GPRF's own read pipeline.
//
// SCHEDULE (the sim's edge-for-edge mirror, timing_discipline rows 6/7).
// The issue face presents during cycle N+3 (the issue stage evaluates a
// candidate at N — its ELIG rank — selects at N+1 and its act rank registers
// the face at N+2's edge, §4.3). This stage drives the GPRF read addresses
// straight off that face during N+3 — the banks capture them at the edge — and
// pipes the bundle through its one flop rank, so during N+4 the dispatch face
// stands complete: dp_valid_q/dp_bundle_q out of this module, the two operand
// vectors out of gprf_file's read-data registers beside it (the cluster's
// dispatch face is the pair). A consuming unit's accept register captures at
// the end of N+4, so a 1-cycle unit's result would reach the arbiter at N+5:
// every §4.7 offset is these five registered issue-path edges plus the unit's
// own depth (the 4-stage ALU lands at offset 8).
//
// FREEZE (§4.7 writeback stall). wb_stall_q — the arbiter's REGISTERED
// stall, high on the frozen cycle itself — gates BOTH the sideband rank and
// the GPRF read enables, so a frozen cycle holds dp_* and the banks' read
// data alike (the wrapper's hold clause) and the re-presented cycle after
// the freeze re-reads the identical addresses. The safe-re-read invariant —
// the stall-cycle's load writeback can never alias a held read address — is
// the §8 scoreboard guarantee (gprf_file header).
//
// TMMA needs no special case here: rs2 already carries the rd-field source
// (decode-side field mux, §4.4 / dispatch_pkg).
//
// ECALL DEACTIVATION (§6.5: "At dispatch, the hardware marks the warp
// inactive"). This stage owns the dispatch point, so the retirement event is
// this stage's output: `deact_valid_q` / `deact_warp_q` stand beside the
// dispatch face, and the warp scheduler's residency bits consume them
// (timing_discipline row 18's RTL twin — the sim runs the same event as a
// wire between opcol's and fetch's evaluate). The trigger is
// `unit == UNIT_SYSTEM` on the dispatched bundle, which identifies ECALL
// exactly: every other SYSTEM-opcode instruction the ISA defines — BARRIER,
// TWAIT, CPWAIT, TMEMBASE, EBREAK and an INVALID decode — is ISSUE-CONSUMED
// by the scheduler (§4.3) and never reaches a dispatch face at all, so no
// second decode is needed here to separate them.
//
// The face is the dp_* rank's own: it is set by the same gated edge, held by
// the same freeze, and therefore stands for exactly one NON-frozen cycle per
// dispatched ECALL — which is exactly one consumption, because the scheduler
// that reads it is frozen by the same wb_stall_q. `deact_warp_q` is the
// dispatched bundle's own warp field rather than a second register.
//
// The panic-drain occupancy query (timing row 3 — never an issue gate) is
// dp_valid_q itself: the stage is drained iff no dispatch presentation
// stands.
module opcol (
    input  logic                          clk,
    input  logic                          rst_n,

    // Issue face in (REGISTERED forward: `warp_scheduler`'s flop outputs,
    // spec §4.3 — composed in `issue_cluster`; the TB stands in for it in
    // this unit's own and the spine's testbenches). The producer holds the
    // face frozen through a frozen cycle.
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

    // Warp-deactivation face out (REGISTERED forward, §6.5): a pulse on the
    // cycle a dispatched ECALL presents, naming the warp the hardware marks
    // inactive. Consumer: the warp scheduler's residency bits (its
    // `deact_valid_q`/`deact_warp_q` inputs). Frozen with the dispatch rank,
    // so it stands for exactly one non-frozen cycle (header).
    output logic                          deact_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0] deact_warp_q,

    // Backward control (REGISTERED backward: the arbiter's registered stall,
    // §4.7; asserted = blocking, "this cycle is frozen" — freezes this rank
    // and the GPRF reads).
    input  logic                          wb_stall_q
);

    // GPRF read drive: straight off the registered issue face, gated by the
    // freeze so a stalled cycle re-presents identical reads after the hold.
    assign gr_en_a   = is_valid_q && !wb_stall_q;
    assign gr_warp_a = is_bundle_q.warp;
    assign gr_reg_a  = is_bundle_q.rs1;
    assign gr_en_b   = is_valid_q && !wb_stall_q;
    assign gr_warp_b = is_bundle_q.warp;
    assign gr_reg_b  = is_bundle_q.rs2;

    // The sideband rank: the stage's one flop group. `deact_valid_q` belongs
    // to it — the §6.5 retirement is an attribute of the dispatch this rank
    // presents, gated and frozen identically (header).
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
        if (is_valid_q && !wb_stall_q) begin
            dp_bundle_q <= is_bundle_q;
        end
    end

    // The retiring warp is the dispatched bundle's own warp field, not a
    // second register — deact_valid_q is only ever set on an edge that also
    // captured that bundle, which is what qualifies the read.
    assign deact_warp_q = dp_bundle_q.warp;

endmodule
