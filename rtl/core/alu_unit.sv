// alu_unit — the ALU and its local dispatch controller (spec §4.5/§4.6): the
// fully pipelined 32-lane integer unit, the branch-resolver home
// (§4.2/§2.6), and the §4.7 FIXED_ALU writeback client. One module is both
// the unit and its dispatch controller: the ALU is warp-wide, so "drain 32
// threads" is a single pass down the pipeline and the controller reduces to
// the dispatch-face self-select plus the single-entry result buffer.
//
// STRUCTURE — FOUR STAGES, FULL PIPELINING (1 op/cycle, iteration latency
// 0; no input-side structural gate — the writeback bitmap is the only
// limiter, §4.3).
//   EX0 — face decode and the BROADCAST rank. It lands the operands —
//     operand B WITH THE SRC2 SELECT ALREADY RESOLVED, so what the rank
//     holds is the muxed operand, not rs2 beside a select, and operand A
//     BIT-REVERSED under an ARITH-class SLL, which is what lets EX1 run ONE
//     shared right shifter per lane — plus FOUR dont_merge-banded register
//     copies of the remaining broadcast controls (imm, fn, the SLL/SRA shift
//     modes, cond, the jump select, the pc adders' results) into the e0_*
//     rank; the stage exists to give the control/imm fan-out into 1,024 bits
//     of datapath its own cycle (P35 rounds 3–6: ~9.5 ns of route from any
//     launch topology). The rank also lands the FOUR BAND-PARTIAL JALR base
//     ORs — the masked OR of the active lanes' rs1 split across the rank,
//     eight lanes per partial, so EX1 reduces four registered words instead
//     of gathering 32 rs1 slices across the datapath.
//   EX1 — LANE COMPUTE. Every result CANDIDATE and every RAW compare is
//     evaluated in parallel off BAND-LOCAL e0 flops — its datapath therefore
//     starts from a band-local OPERAND, not from a mux — and each lands in
//     its own e1_* rank slot: add/sub, the logic ops, the ONE shared shift
//     (a single 33-bit arithmetic right shifter per lane serves SRL, SRA and
//     — over EX0's reversed operand — SLL), the band-copy pass-through
//     (jump link / LUI / AUIPC), and the three compares. Nothing selects here; the fn/cond selects are PRE-DECODED
//     into banded one-hots and re-registered beside the candidates, so the
//     wide fn result-select chain never stands behind the datapath that
//     feeds it. The JALR target reduces and registers here too.
//   EX2 — SELECT + REDUCE. The per-lane result is a flat AND-OR of the five
//     registered candidates under the band-local one-hot; the per-lane taken
//     bit is a cond select over the registered compares. The warp-wide
//     reduction (taken & mask, divergence, uniformity) and the two JALR PC
//     equalities are computed here and REGISTERED as scalars, which leaves
//     the resolve stage pure scalar LUT logic.
//   EX3 — RESOLVE. The flush decision, the redirect/shadow-clear/push side
//     effects, and the JOIN outcome, all off the registered e2 scalars — and
//     the capture of the §4.7 result buffer, whose data is a three-way
//     select over the EX2 result, the §4.6 TMEMRD row and the §6.4 CSR
//     constant vector.
//
// SCHEDULE, and the unit's DIVERGENCE LEDGER (the standing small-divergence
// policy: registered here, sim + spec realign once at convergence).
// Evaluate at N (the issue stage's ELIG rank) → the dispatch face stands
// during N+4 (opcol's dp_* rank plus gprf_file's read-data registers) = EX0 →
// EX1 during N+4 → EX2 during N+5 → EX3 during N+6 → fx_* presents during
// N+7, where the arbiter consumes it.
//   D1 (P35 rounds 3+7, USER-AUTHORIZED 2026-08-13) — **ADOPTED into the
//       sim and the spec at the convergence realignment (same day)**: §4.7
//       issue→arbiter offset 5 — the EX1/EX2 rank (round 3) bought the
//       resolve cones and the EX0 broadcast stage (round 7, user decision)
//       bought the fan-out class after two schedule-free rounds and two
//       harness rounds proved it real. Full pipelining is preserved.
//   D2 (USER-AUTHORIZED 2026-08-13) — **ADOPTED into the sim, the spec and
//       the reference traces at the convergence realignment (same day)**:
//       §4.7 issue→arbiter offset 5 → 6 — the EX2 SELECT/REDUCE rank,
//       splitting the three P35 residual families that all ran
//       compute-and-select in one cycle (the fn result-select chain behind
//       the shifter, the branch compares in series with the cond select, and
//       the reduce→flush→output cone). Full pipelining is preserved. The
//       §4.2 redirect asserts during EX3 = N+6, the branch shadow spans the
//       six issue→resolve edges, and the scheduler's writeback bitmap
//       reserves at offset 8 (TMEMRD included).
// Ledger state: EMPTY — D1 and D2 both ADOPTED; sim, spec §4.6/§4.7 and the
// reference traces all carry the four-stage offset-6 schedule.
//
// SELF-SELECT (§4.5 pull model). The unit acts iff dp_valid_q and
// dp_bundle_q.unit == dispatch_pkg::UNIT_ALU. There is no accept
// backpressure: the scheduler's issue bookkeeping guarantees the face
// never presents an ALU op the unit cannot take.
//
// FREEZE (§4.7 writeback stall). wb_stall_q is the arbiter's REGISTERED
// stall: high means THIS cycle's edge is frozen. It gates ALL FOUR ranks,
// the skid rank and the JOIN drain's advance, so a frozen cycle holds every
// in-flight op and the re-presented EX3 cycle recomputes identically.
//
// WRITEBACK FACE — ONE PRESENTED FACE OVER TWO RANKS, NO TAKE PIN. The
// result rank fx_*_q is overwritten on every unfrozen edge: that overwrite
// IS the consume, since the arbiter's read is pure (no fx_take pin exists
// here). The skid rank fxs_*_q runs one cycle behind on the same unfrozen
// edges and therefore holds whatever the overwrite would otherwise have
// discarded. The unit presents its SELECTED face on fx_*: the skid rank
// while this cycle is frozen — the cycle on which the entry the overwrite
// preempted is exactly what the skid rank holds — and the result rank on
// every other cycle. The select is one LUT level between two adjacent local
// flops, keyed by the unit's own registered stall pin, so the arbiter needs
// no skid knowledge and sees one fixed face per unit. The skid costs no
// latency: on an unfrozen run fx_* is the result rank, and the
// issue-to-writeback offset stays 6 (ledger D2).
//
// ONCE-PER-BRANCH SIDE EFFECTS (§4.2). EX3's resolution re-runs on a
// re-presented cycle, so every observable side effect — the redirect, the
// shadow clear, the divergence push, the JOIN drain arm — is gated on
// !was_frozen_q, the arbiter's registered PREVIOUS-EDGE-FROZEN bit
// (timing_discipline row 17): was_frozen_q high exactly identifies a
// repeat evaluation, because a frozen edge holds opcol's hand-off and every
// internal rank alike.
//
// BRANCH RESOLUTION (§4.2/§2.6). EX1's per-lane RAW compares and EX2's cond
// select produce taken_mask over the two operand vectors; EX2 reduces it
// against the bundle's active_mask into registered scalars and EX3 decides —
// uniform (redirect iff predicted next-PC != actual next-PC — a PC compare,
// not a direction compare; both candidates are pc+imm/pc+4, so the compare
// reduces to direction ^ prediction qualified by imm != 4, a 1-bit EX0
// term) or DIVERGENT (always flush to the fall-through pc+4, the §2.6 pinned
// policy, and pulse the push face). The static prediction is reconstructed
// from op[7] and pc+imm (§4.5 encoding). JAL/JALR redirect through the same
// rule, their flush fully pre-resolved by EX2; the JALR base is the masked
// OR of the ACTIVE lanes' rs1 values — sound because §4.8.3 panics a JALR
// whose active lanes disagree, so active lanes carry one value (an inactive
// lane's stale word never enters; on a contract-violating warp the base is
// UNDEFINED and the machine has already panicked at issue).
//
// PROVISIONAL FACES (flagged until their owners land; TB-driven at
// bring-up):
//   jn_*        JOIN outcome in — the future reconvergence-stack unit's
//               resolve answer (§2.6). INPUT CONTRACT: jn_valid stands
//               during every JOIN's RESOLVE cycle (EX3 — the third cycle
//               after the dispatch face presented it) with the outcome
//               fields beside it, held through a re-presentation on a
//               frozen cycle (the opcol hold discipline).
//   dv_push_*   divergence push out — the future stack unit's write
//               ({other_pc, other_mask, restore_mask}; it adds the armed
//               rpc itself, §2.6).
//   rdr_*       the §4.2 redirect, asserted during EX3 (ledger D2) as a
//               one-cycle transient. The front end REGISTERS it once at its
//               boundary (`frontend_cluster`): the flush, the PC write and
//               `rdz_clear` land the cycle after EX3. `reconv_stack`'s
//               walk redirect shares the channel behind this one
//               (`rdr_busy`), out of its own registered slot.
//   bs_clear    per-warp shadow-clear pulses to the scheduler's tracker
//               (§4.3). One bit per warp: a JOIN multi-merge drain's final
//               pop can land on the same cycle as another warp's resolve
//               (the sim fires both in one tick). Cleared-on-flush warps
//               are NOT pulsed here — a flushed warp's shadow clear rides
//               the redirect consumer (§4.2, FetchStage-equivalent).
//   tm_req/tm_row  the §4.6 TMEMRD side-file read. tm_req/tm_req_row
//               present during EX0; tm_row stands during EX3 — the
//               producer's window is EX0→EX3, three full cycles — held
//               through a stall re-presentation. The §4.3 parity-port
//               schedule is the tensor front end's at composition.
//
//               tm_req_row is `tmrow_dp_q`, NOT the bundle's `imm`. §2.5's
//               per-warp `TMEMBASE` applies to `TMEMRD` exactly as it does to
//               the three TMEM writers, and §4.5 states that decode ships the
//               RAW row literal in `imm[11:0]` while the ISSUE stage performs
//               the add — so the resolved row reaches this unit on the
//               scheduler's sideband and the literal is never a row. Taking
//               `imm` here would read a based warp's rows as if its base were
//               zero, which is another warp's accumulator region under §9.1's
//               set-once idiom.
//
// IDENTITY CSR READS (§6.4, encoded as the §4.5 special class's CSR sub-op).
// Every one of the three values is a CONSTANT VECTOR: lane i's lane_id is
// the literal i, num_warps is the launch-latched resident-warp count on the
// `nwarps_q` port broadcast to every lane, and warp_id is the dispatched
// bundle's own warp tag broadcast to every lane. `num_warps` is the LAUNCHED
// count, not the elaborated geometry (§6.4) — a two-warp launch reads 2 — and
// it is constant for the kernel, so the port is read where the vector is
// built rather than pipelined. The read costs no operand, no GPRF port and no
// result candidate — only the narrow control (the class bit and the 2-bit
// id) rides the e0→e2 ranks, and the 1,024-bit vector is built where it is
// consumed, in the EX3 result-buffer mux. Pipelining the vector instead
// would flop three ranks of a constant. A CSR op takes the ordinary has_rd
// writeback path and resolves nothing.
//
// JOIN MULTI-MERGE DRAIN (§2.6/§4.2). An N≥2-entry merge models the
// RAM-backed reconvergence stack's N sequential pops: the shadow clear is
// DEFERRED N−1 cycles through the drain counter (advance gated on
// !wb_stall_q; the arm is NOT freeze-gated, because an op's FIRST EX3
// evaluation may itself be a frozen cycle and the once-per-op arm must load
// on that first presentation — the sim's unconditionally-committed Reg). A
// merge arriving while a drain is in flight falls back to a one-cycle
// resolve (clears its shadow immediately) — a minor timing under-count,
// never a hang.
//
// PANIC-DRAIN QUERY (§4.5/§4.8, timing row 3): e0_valid_q || e1_valid_q ||
// e2_valid_q || fx_valid_q || fxs_valid_q is the unit's occupancy — an op in
// EX0's face cycle is still opcol's dp_valid_q, and a preempted result held
// in the skid rank is still in flight. No dedicated busy port.
//
// x0 / NO-WRITEBACK (§4.7): an op with !has_rd or rd == x0 (branches,
// SETRPC, CPSHAPE, a TMEMRD to x0) leaves the result buffer invalid — it
// reserved no bitmap slot and must occupy no port cycle. Resolution still
// runs.
module alu_unit (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // Dispatch face in (REGISTERED forward: opcol's sideband rank + the
    // GPRF read-data registers, spec §4.4/§4.5; held through a stall by the
    // producers' own freeze).
    input  logic                                   dp_valid_q,
    input  dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs1_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     dp_rs2_q,

    // JOIN outcome face in (PROVISIONAL — future reconvergence-stack unit;
    // REGISTERED forward by its producer, TB-driven at bring-up; header
    // input contract: stands during the JOIN's EX3 cycle).
    input  logic                                   jn_valid,
    input  dispatch_pkg::alu_join_e                jn_outcome,
    input  logic [31:0]                            jn_next_pc,
    input  logic [dispatch_pkg::JOIN_N_W-1:0]      jn_drain_n,

    // TMEMRD row face (PROVISIONAL — tensor composition; header note).
    // tm_req/tm_req_row out (COMBINATIONAL forward, EX0); tm_row in (the
    // row's 32 words, standing during EX3).
    //
    // tmrow_dp_q in (REGISTERED forward, §2.2/§2.5/§7.1): the issue-resolved
    // effective TMEM row `(tmem_base[warp] + imm12) & 0xFFF`, already delayed
    // by the composition to stand ALIGNED WITH THE DISPATCH FACE — the
    // scheduler's `tmrow_q` rides one rank ahead, beside the issue face, and
    // the operand-collect rank between the two faces belongs to the
    // composition (`warp_scheduler`'s sideband port comment). Meaningful only
    // while the dispatched bundle is a TMEMRD; this unit qualifies it with
    // its own decode below.
    input  logic [11:0]                            tmrow_dp_q,
    output logic                                   tm_req,
    output logic [11:0]                            tm_req_row,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     tm_row,

    // §6.4 `num_warps` identity value in (REGISTERED forward, launch-latched
    // by the composition): the count of warps the §6.2 launch pulse made
    // resident, NOT the elaborated NUM_WARPS geometry. Constant for the whole
    // kernel, so it needs no alignment with any pipeline rank — it is read
    // combinationally where the CSR vector is built.
    input  logic [dispatch_pkg::WARP_W:0]          nwarps_q,

    // §6.4 `sm_id` / `num_sms` identity values in (strap constants: tied per
    // instance by the composition — `soc_top` ties sm_id to the instance
    // index; a single-SM top ties 0 and 1). Like `nwarps_q` they are
    // constant for the whole kernel and read combinationally where the CSR
    // vector is built.
    input  logic [7:0]                             sm_id,
    input  logic [7:0]                             num_sms,

    // Redirect out (§4.2/ledger D2): a one-cycle transient asserted during
    // EX3, registered ONCE at the front end's boundary (`frontend_cluster`)
    // — the flush, the PC write and `rdz_clear` land the cycle after.
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,

    // Branch-shadow clear out (COMBINATIONAL backward to the scheduler's
    // tracker, §4.3; per-warp pulse — PROVISIONAL TB-observed).
    output logic [dispatch_pkg::NUM_WARPS-1:0]     bs_clear,

    // Divergence push out (PROVISIONAL — future reconvergence-stack unit,
    // §2.6: one pulse per DIVERGE_PUSH with the entry's ALU-computable
    // fields).
    output logic                                   dv_push,
    output logic [dispatch_pkg::WARP_W-1:0]        dv_push_warp,
    output logic [31:0]                            dv_push_other_pc,
    output logic [dispatch_pkg::LANES-1:0]         dv_push_other_mask,
    output logic [dispatch_pkg::LANES-1:0]         dv_push_restore_mask,

    // §4.7 FIXED_ALU client face out, the SELECTED face (wb_arbiter's
    // fx_*[FIXED_ALU] slice). COMBINATIONAL forward: a registered pair
    // behind one select — the skid rank while this cycle is frozen (it holds
    // exactly the entry the arbiter did not take last cycle), the result
    // rank otherwise; one LUT level from flops, no other logic.
    output logic                                   fx_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        fx_warp,
    output logic [dispatch_pkg::DEST_W-1:0]        fx_dest,
    output logic [dispatch_pkg::LANES-1:0]         fx_mask,
    output logic [dispatch_pkg::OPERAND_W-1:0]     fx_data,

    // The freeze in (REGISTERED backward: wb_arbiter's §4.7 registered
    // stall; asserted = THIS cycle's edge is frozen — it gates every rank,
    // the skid rank and the drain advance).
    input  logic                                   wb_stall_q,
    // The freeze's skid-select replicas (REGISTERED backward: WB_SKID_REPL
    // more copies of the same one-rank stall, one per eight-lane band of the
    // presented face). The data and mask selects read their band's copy so
    // that no replica steers more than a band of the 1,024-bit face; the
    // control fields read `wb_stall_q`. Same value on every cycle — invisible
    // to the contract.
    input  logic [dispatch_pkg::WB_SKID_REPL-1:0]  wb_stall_skid_q,
    // Freeze history in (REGISTERED backward: wb_arbiter's was_frozen_q —
    // the once-per-branch dedup, timing row 17).
    input  logic                                   was_frozen_q
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int LANES     = dispatch_pkg::LANES;
    localparam int WORD_W    = dispatch_pkg::WORD_W;
    localparam int WARP_W    = dispatch_pkg::WARP_W;
    localparam int DEST_W    = dispatch_pkg::DEST_W;
    localparam int OPERAND_W = dispatch_pkg::OPERAND_W;
    localparam int JOIN_N_W  = dispatch_pkg::JOIN_N_W;

    // =========================================================================
    // EX0 — face decode + the broadcast stage (ledger D1: the stage exists
    // to give the control/imm fan-out into the 32-lane datapath its own
    // cycle; P35 rounds 3-6 measured that broadcast at ~9.5 ns of route
    // from ANY launch topology, banding and free placement included)
    // =========================================================================

    // ---- self-select + field decode (§4.5 encoding) -------------------------
    // cls stays a plain 2-bit vector compared against the enum literals: an
    // enum-typed variable would need an apostrophe cast from the op field,
    // which is outside the pinned frontend-intersection subset
    // (rtl_coding_standard.md — probes are the recorded exception).
    logic       exec;
    logic [1:0] cls;
    logic       pred_taken;
    logic [2:0] cond;
    logic       src2_imm;
    logic [2:0] sp_sub;
    logic [2:0] csr_id;
    logic [3:0] fn;
    logic       is_branch;
    logic       is_jump;
    logic       is_jalr;
    logic       is_tmemrd;
    logic       is_join;
    logic       is_csr;

    assign exec       = dp_valid_q && (dp_bundle_q.unit == dispatch_pkg::UNIT_ALU);
    assign cls        = dp_bundle_q.op[9:8];
    assign pred_taken = dp_bundle_q.op[7];
    assign cond       = dp_bundle_q.op[6:4];
    assign src2_imm   = dp_bundle_q.op[4];
    assign sp_sub     = dp_bundle_q.op[6:4];
    assign csr_id     = dp_bundle_q.op[2:0];
    assign fn         = dp_bundle_q.op[3:0];
    assign is_branch  = (cls == dispatch_pkg::ALU_CLS_BRANCH);
    assign is_jump    = (cls == dispatch_pkg::ALU_CLS_JUMP);
    assign is_jalr    = is_jump && dp_bundle_q.op[4];
    // The special class carries three unrelated ops, so each is a FULL
    // compare against the 3-bit sub-op: a 1-bit test on op[4] would decode
    // CSR (010) as TMEMRD (000) and fire the row query underneath it.
    assign is_tmemrd  = (cls == dispatch_pkg::ALU_CLS_SPECIAL)
                        && (sp_sub == dispatch_pkg::ALU_SP_TMEMRD);
    assign is_join    = (cls == dispatch_pkg::ALU_CLS_SPECIAL)
                        && (sp_sub == dispatch_pkg::ALU_SP_JOIN);
    assign is_csr     = (cls == dispatch_pkg::ALU_CLS_SPECIAL)
                        && (sp_sub == dispatch_pkg::ALU_SP_CSR);

    // pc+4 and pc+imm are warp-scalar: one adder each, evaluated here off
    // the face; the banded rank below carries their values to the lanes.
    logic [31:0] pc4;
    logic [31:0] pci;
    assign pc4 = dp_bundle_q.pc + 32'd4;
    assign pci = dp_bundle_q.pc + dp_bundle_q.imm;

    logic imm_ne_4;
    assign imm_ne_4 = (dp_bundle_q.imm != 32'd4);   // pci != pc4, exactly

    // Operand B, src2 select resolved HERE so the EX1 datapath reads a plain
    // band-local slice. src2_imm (op[4]) is meaningful ONLY for the arith
    // class — a branch is never I-typed (there op[4] aliases cond[0]), and
    // jumps/specials never read operand B from the datapath — so a branch
    // registers rs2 unconditionally, exactly what the EX1 compares need.
    logic                 opb_sel_imm;
    logic [OPERAND_W-1:0] opb;
    assign opb_sel_imm = (cls == dispatch_pkg::ALU_CLS_ARITH) && src2_imm;

    always_comb begin
        opb = '0;
        for (int i = 0; i < LANES; i++) begin
            opb[i*WORD_W +: WORD_W] = opb_sel_imm ? dp_bundle_q.imm
                                                  : dp_rs2_q[i*WORD_W +: WORD_W];
        end
    end

    // Operand A, likewise resolved HERE: under an ARITH-class SLL the lane
    // word is BIT-REVERSED on the way into the rank, which is the whole of
    // the shared-shifter trick — SLL(a, s) == reverse(SRL(reverse(a), s)),
    // so EX1 needs only the one right shifter (SRL/SRA share it directly
    // through a fill bit) instead of a left shifter beside it.
    //
    // The reversal is CLASS-GATED, and the gate is LOAD-BEARING. Outside the
    // arith class fn (op[3:0]) is a don't-care the unit is not entitled to
    // assume any value of, while `a` is still a LIVE operand there: the
    // branch class reads rs1 raw through the EX1 compares. An ungated
    // reversal would corrupt a branch whose op[3:0] happened to read SLL.
    //
    // Reversing the rank itself is sound because e0_rs1_q has exactly ONE
    // consumer: the lane operand `a`. Under an ARITH-class SLL every reader
    // of `a` other than the shifter is a don't-care — the compares serve
    // only the branch class and SLT/SLTU, and the addsub/logic/pass
    // candidates are deselected by EX2's one-hot, which lands on SEL_SHIFT.
    // The JALR base partials below read dp_rs1_q ahead of the rank, so they
    // never see the reversed word.
    //
    // It lands in EX0 rather than EX1 because EX0 already carries a 2:1
    // operand mux (opb) at this fan-out, while EX1's shift candidate is the
    // unit's NEAREST timing family — a mux added there is spent where there
    // is no slack to spend.
    logic                 sll_rev;
    logic [OPERAND_W-1:0] opa;
    assign sll_rev = (cls == dispatch_pkg::ALU_CLS_ARITH)
                     && (fn == dispatch_pkg::ALU_FN_SLL);

    always_comb begin
        opa = '0;
        for (int unsigned i = 0; i < LANES; i++) begin
            for (int unsigned k = 0; k < WORD_W; k++) begin
                opa[i*WORD_W + k] = sll_rev
                                        ? dp_rs1_q[i*WORD_W + (WORD_W - 1 - k)]
                                        : dp_rs1_q[i*WORD_W + k];
            end
        end
    end

    // TMEMRD row query, during EX0 — header note: the producer has the full
    // EX0→EX3 span for its read. The row is the ISSUE-RESOLVED effective row
    // off the sideband (§2.2/§2.5), never the bundle's raw literal.
    assign tm_req     = exec && is_tmemrd;
    assign tm_req_row = tmrow_dp_q;

    // ---- the EX0 rank (gated by the freeze) ---------------------------------
    // LANE_REPL: the broadcast controls land in FOUR REGISTERED band
    // copies, each serving eight lanes — the copy_engine LOAD_REPL idiom
    // promoted from derived combinational copies (rounds 4/6, insufficient)
    // to the stage's own rank, so EX1's datapath reads BAND-LOCAL flops.
    // dont_merge is LOAD-BEARING on the copies: all four share a D-input,
    // and an unmarked rank merges back to one net (the round-5 lesson).
    // Band 0 also serves the non-per-lane consumers (the resolve scalars
    // piped downstream, the JALR adder) — the P30 band-0 convention.
    localparam int unsigned LANE_REPL  = 4;
    localparam int unsigned BAND_LANES = LANES / LANE_REPL;   // 8

    // JALR base, first half: FOUR BAND PARTIALS off the dispatch face, one
    // per eight-lane band — the masked OR of that band's ACTIVE lanes' rs1
    // words. EX1 finishes the reduce over the registered partials. The split
    // is exact because OR is associative and an all-inactive band's partial
    // is '0, which ORs harmlessly; the whole masked OR is sound because
    // §4.8.3 makes a JALR whose active lanes disagree a fatal
    // issue-registered panic (cause 0x4), so the active lanes provably carry
    // ONE value and OR-ing equal values yields that value. On a
    // contract-violating warp the base is UNDEFINED — the machine has
    // already panicked and the redirect is moot.
    logic [LANE_REPL-1:0][31:0] jbp;

    always_comb begin
        jbp = '0;
        for (int unsigned b = 0; b < LANE_REPL; b++) begin
            for (int unsigned i = 0; i < BAND_LANES; i++) begin
                if (dp_bundle_q.active_mask[b*BAND_LANES + i]) begin
                    jbp[b] = jbp[b]
                           | dp_rs1_q[(b*BAND_LANES + i)*WORD_W +: WORD_W];
                end
            end
        end
    end

    logic                                    e0_valid_q;
    logic [WARP_W-1:0]                       e0_warp_q;
    logic [DEST_W-1:0]                       e0_rd_q;
    logic                                    e0_wb_q;
    logic [LANES-1:0]                        e0_mask_q;
    logic [OPERAND_W-1:0]                    e0_rs1_q;
    logic [OPERAND_W-1:0]                    e0_opb_q;
    logic                                    e0_branch_q;
    logic                                    e0_jump_q;
    logic                                    e0_jalr_q;
    logic                                    e0_tmemrd_q;
    logic                                    e0_join_q;
    logic                                    e0_csr_q;
    logic [2:0]                              e0_csrid_q;
    logic                                    e0_pred_q;
    logic                                    e0_immne4_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][31:0] e0_imm_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][31:0] e0_pci_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][31:0] e0_pc4_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][3:0]  e0_fn_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][2:0]  e0_cond_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0]       e0_jmp_x_q;
    // The two shift modes, pre-decoded band-local so EX1's shared shifter
    // takes its fill bit and its output select from FLOPS — no fn compare
    // stands in the shift path. Like e0_fn_x_q these are NOT class-gated:
    // outside the arith class the shift candidate is discarded by EX2's
    // one-hot, so a false SLL/SRA decode there is a don't-care.
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0]       e0_sll_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0]       e0_sra_x_q;

    // The four JALR base partials. Deliberately NOT dont_merge and NOT named
    // with the _x_ infix: unlike the banded control copies above, these four
    // hold DIFFERENT values (masked ORs of disjoint lane groups), so they
    // share no D-input and there is nothing for the fitter to merge.
    logic [LANE_REPL-1:0][31:0]              e0_jbp_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e0_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            e0_valid_q <= exec;
        end
    end

    // no-reset: the e0 payload is only consumed when e0_valid_q (reset) is
    // set.
    always_ff @(posedge clk) begin
        if (exec && !wb_stall_q) begin
            e0_warp_q   <= dp_bundle_q.warp;
            e0_rd_q     <= dp_bundle_q.rd;
            e0_wb_q     <= dp_bundle_q.has_rd && (dp_bundle_q.rd != '0);
            e0_mask_q   <= dp_bundle_q.active_mask;
            e0_rs1_q    <= opa;
            e0_opb_q    <= opb;
            e0_branch_q <= is_branch;
            e0_jump_q   <= is_jump;
            e0_jalr_q   <= is_jalr;
            e0_tmemrd_q <= is_tmemrd;
            e0_join_q   <= is_join;
            e0_csr_q    <= is_csr;
            e0_csrid_q  <= csr_id;
            e0_pred_q   <= pred_taken;
            e0_immne4_q <= imm_ne_4;
            e0_jbp_q    <= jbp;
            for (int unsigned b = 0; b < LANE_REPL; b++) begin
                e0_imm_x_q[b]  <= dp_bundle_q.imm;
                e0_pci_x_q[b]  <= pci;
                e0_pc4_x_q[b]  <= pc4;
                e0_fn_x_q[b]   <= fn;
                e0_cond_x_q[b] <= cond;
                e0_jmp_x_q[b]  <= is_jump;
                e0_sll_x_q[b]  <= (fn == dispatch_pkg::ALU_FN_SLL);
                e0_sra_x_q[b]  <= (fn == dispatch_pkg::ALU_FN_SRA);
            end
        end
    end

    // =========================================================================
    // EX1 — the lane COMPUTE stage, combinational off the e0 rank (band-local
    // control flops beside band-local operand slices). Every candidate is
    // computed unconditionally and registered; nothing is selected here
    // (ledger D2 — the select is EX2's).
    // =========================================================================

    // Result-select one-hot, pre-decoded per band so EX2's per-lane select is
    // a flat AND-OR rather than a case chain hanging off the fn nets.
    localparam int unsigned SEL_ADDSUB = 0;
    localparam int unsigned SEL_LOGIC  = 1;
    localparam int unsigned SEL_SHIFT  = 2;
    localparam int unsigned SEL_PASS   = 3;
    localparam int unsigned SEL_SLT    = 4;
    localparam int unsigned SEL_W      = 5;

    // The decode is TOTAL: fn is a don't-care outside the arith class (a
    // branch's op[6:4] aliases cond, a jump's op[4] aliases is-JALR), so
    // every unlisted code lands on the addsub candidate and the result is
    // discarded by the class that owns the op.
    logic [LANE_REPL-1:0][SEL_W-1:0] sel_d;
    logic [LANE_REPL-1:0]            sltu_d;

    always_comb begin
        sel_d  = '0;
        sltu_d = '0;
        for (int unsigned b = 0; b < LANE_REPL; b++) begin
            sltu_d[b] = (e0_fn_x_q[b] == dispatch_pkg::ALU_FN_SLTU);
            if (e0_jmp_x_q[b]) begin
                sel_d[b][SEL_PASS] = 1'b1;      // JAL/JALR link pc+4
            end else begin
                case (e0_fn_x_q[b])
                    dispatch_pkg::ALU_FN_XOR,
                    dispatch_pkg::ALU_FN_OR,
                    dispatch_pkg::ALU_FN_AND:    sel_d[b][SEL_LOGIC] = 1'b1;
                    dispatch_pkg::ALU_FN_SLL,
                    dispatch_pkg::ALU_FN_SRL,
                    dispatch_pkg::ALU_FN_SRA:    sel_d[b][SEL_SHIFT] = 1'b1;
                    dispatch_pkg::ALU_FN_SLT,
                    dispatch_pkg::ALU_FN_SLTU:   sel_d[b][SEL_SLT]   = 1'b1;
                    dispatch_pkg::ALU_FN_LUI,
                    dispatch_pkg::ALU_FN_AUIPC:  sel_d[b][SEL_PASS]  = 1'b1;
                    default:                     sel_d[b][SEL_ADDSUB] = 1'b1;
                endcase
            end
        end
    end

    // JALR base, second half: a 4-way OR of the REGISTERED band partials the
    // EX0 rank landed (see there for the associativity/empty-band/§4.8.3
    // soundness argument). What stands here is four registered words, not a
    // 32-source gather across the datapath.
    logic [31:0] jalr_base;
    assign jalr_base = e0_jbp_q[0] | e0_jbp_q[1] | e0_jbp_q[2] | e0_jbp_q[3];

    logic [31:0] jalr_t;
    assign jalr_t = (jalr_base + e0_imm_x_q[0]) & 32'hFFFF_FFFE;  // §2.1 JALR bit-0 mask

    // ---- per-lane candidates + raw compares ---------------------------------
    logic [OPERAND_W-1:0] addsub_v;
    logic [OPERAND_W-1:0] logic_v;
    logic [OPERAND_W-1:0] shift_v;
    logic [OPERAND_W-1:0] pass_v;
    logic [LANES-1:0]     eq_v;
    logic [LANES-1:0]     lts_v;
    logic [LANES-1:0]     ltu_v;

    genvar lane;
    generate
        for (lane = 0; lane < LANES; lane++) begin : g_lane
            // This lane's broadcast-control band (header: LANE_REPL).
            localparam int unsigned BAND = lane / BAND_LANES;

            logic [31:0] a;
            logic [31:0] b;
            logic [31:0] addsub_l;
            logic [31:0] logic_l;
            logic [31:0] shift_l;
            logic [31:0] pass_l;

            assign a = e0_rs1_q[lane*WORD_W +: WORD_W];
            assign b = e0_opb_q[lane*WORD_W +: WORD_W];

            // The compares read b directly: for the branch class the EX0 rank
            // captures rs2 unconditionally (src2_imm aliases op[4] only for
            // the arith class), so b IS rs2 on every branch. The same three
            // bits serve BOTH the §4.2 branch conditions and SLT/SLTU, whose
            // result word EX2 assembles from lts/ltu.
            assign eq_v[lane]  = (a == b);
            assign lts_v[lane] = ($signed(a) < $signed(b));
            assign ltu_v[lane] = (a < b);

            assign addsub_l = (e0_fn_x_q[BAND] == dispatch_pkg::ALU_FN_SUB)
                                  ? (a - b) : (a + b);

            always_comb begin
                case (e0_fn_x_q[BAND])
                    dispatch_pkg::ALU_FN_OR:  logic_l = a | b;
                    dispatch_pkg::ALU_FN_AND: logic_l = a & b;
                    default:                  logic_l = a ^ b;
                endcase
            end

            // ONE shifter per lane serves all three shifts. SRL and SRA are
            // the same 33-bit arithmetic right shift under a fill bit; SLL
            // is that shift bracketed by bit reversals — EX0 supplies the
            // input reversal (see opa there), and the output reversal is the
            // 2:1 select below. Level count on the shift candidate is the
            // shifter plus one select, exactly what the three-way fn case it
            // replaces cost. Both controls are band-local FLOPS, so no fn
            // decode stands in this path. The shift amount is b[4:0] in both
            // directions, and bit reversal is its own inverse, so the
            // reversed path shifts by exactly the amount SLL asked for.
            //
            // Arithmetic right shift through a signed intermediate —
            // $signed is the portable spelling; apostrophe casts are outside
            // the pinned subset (tensor_pe precedent).
            logic               sh_fill;
            logic signed [32:0] sh_out;

            assign sh_fill = e0_sra_x_q[BAND] && a[31];
            assign sh_out  = $signed({sh_fill, a}) >>> b[4:0];

            always_comb begin
                shift_l = '0;
                for (int unsigned k = 0; k < WORD_W; k++) begin
                    shift_l[k] = e0_sll_x_q[BAND] ? sh_out[WORD_W - 1 - k]
                                                  : sh_out[k];
                end
            end

            // The band-copy pass-through: the jump link and the two U-type
            // producers, all warp-scalar words already standing band-local.
            always_comb begin
                if (e0_jmp_x_q[BAND]) begin
                    pass_l = e0_pc4_x_q[BAND];
                end else if (e0_fn_x_q[BAND] == dispatch_pkg::ALU_FN_LUI) begin
                    pass_l = e0_imm_x_q[BAND];
                end else begin
                    pass_l = e0_pci_x_q[BAND];      // AUIPC
                end
            end

            assign addsub_v[lane*WORD_W +: WORD_W] = addsub_l;
            assign logic_v [lane*WORD_W +: WORD_W] = logic_l;
            assign shift_v [lane*WORD_W +: WORD_W] = shift_l;
            assign pass_v  [lane*WORD_W +: WORD_W] = pass_l;
        end
    endgenerate

    // ---- the EX1 rank (gated by the freeze) ---------------------------------
    logic                 e1_valid_q;
    logic [WARP_W-1:0]    e1_warp_q;
    logic [DEST_W-1:0]    e1_rd_q;
    logic                 e1_wb_q;
    logic [LANES-1:0]     e1_mask_q;
    logic [OPERAND_W-1:0] e1_addsub_q;
    logic [OPERAND_W-1:0] e1_logic_q;
    logic [OPERAND_W-1:0] e1_shift_q;
    logic [OPERAND_W-1:0] e1_pass_q;
    logic [LANES-1:0]     e1_eq_q;
    logic [LANES-1:0]     e1_lts_q;
    logic [LANES-1:0]     e1_ltu_q;
    logic [31:0]          e1_pci_q;
    logic [31:0]          e1_pc4_q;
    logic [31:0]          e1_jalr_t_q;
    logic                 e1_branch_q;
    logic                 e1_jump_q;
    logic                 e1_jalr_q;
    logic                 e1_tmemrd_q;
    logic                 e1_join_q;
    logic                 e1_csr_q;
    logic [2:0]           e1_csrid_q;
    logic                 e1_pred_q;
    logic                 e1_immne4_q;
    // The select controls re-registered band-local for EX2 — same
    // dont_merge argument as the EX0 copies: the four bands share a
    // D-input, so an unmarked rank collapses to one net and EX2's select
    // fans out from a single flop again.
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][SEL_W-1:0] e1_sel_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0]            e1_sltu_x_q;
    (* dont_merge, dont_touch = "yes" *) logic [LANE_REPL-1:0][2:0]       e1_cond_x_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e1_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            e1_valid_q <= e0_valid_q;
        end
    end

    // no-reset: the e1 payload is only consumed when e1_valid_q (reset) is
    // set.
    always_ff @(posedge clk) begin
        if (e0_valid_q && !wb_stall_q) begin
            e1_warp_q   <= e0_warp_q;
            e1_rd_q     <= e0_rd_q;
            e1_wb_q     <= e0_wb_q;
            e1_mask_q   <= e0_mask_q;
            e1_addsub_q <= addsub_v;
            e1_logic_q  <= logic_v;
            e1_shift_q  <= shift_v;
            e1_pass_q   <= pass_v;
            e1_eq_q     <= eq_v;
            e1_lts_q    <= lts_v;
            e1_ltu_q    <= ltu_v;
            e1_pci_q    <= e0_pci_x_q[0];
            e1_pc4_q    <= e0_pc4_x_q[0];
            e1_jalr_t_q <= jalr_t;
            e1_branch_q <= e0_branch_q;
            e1_jump_q   <= e0_jump_q;
            e1_jalr_q   <= e0_jalr_q;
            e1_tmemrd_q <= e0_tmemrd_q;
            e1_join_q   <= e0_join_q;
            e1_csr_q    <= e0_csr_q;
            e1_csrid_q  <= e0_csrid_q;
            e1_pred_q   <= e0_pred_q;
            e1_immne4_q <= e0_immne4_q;
            e1_sel_x_q  <= sel_d;
            e1_sltu_x_q <= sltu_d;
            e1_cond_x_q <= e0_cond_x_q;
        end
    end

    // =========================================================================
    // EX2 — SELECT + REDUCE, combinational off the e1 rank (ledger D2)
    // =========================================================================

    logic [OPERAND_W-1:0] res_v;
    logic [LANES-1:0]     taken_v;

    generate
        for (lane = 0; lane < LANES; lane++) begin : g_sel
            localparam int unsigned BAND = lane / BAND_LANES;

            logic [31:0] slt_l;
            logic        taken_l;

            // SLT/SLTU assemble from the registered compares: the only
            // candidate EX1 does not carry as a full word.
            assign slt_l = {31'b0, e1_sltu_x_q[BAND] ? e1_ltu_q[lane]
                                                     : e1_lts_q[lane]};

            // Flat AND-OR under the band-local one-hot: one level of select
            // over five registered candidates, no case chain behind the
            // datapath.
            assign res_v[lane*WORD_W +: WORD_W] =
                  ({WORD_W{e1_sel_x_q[BAND][SEL_ADDSUB]}}
                   & e1_addsub_q[lane*WORD_W +: WORD_W])
                | ({WORD_W{e1_sel_x_q[BAND][SEL_LOGIC]}}
                   & e1_logic_q[lane*WORD_W +: WORD_W])
                | ({WORD_W{e1_sel_x_q[BAND][SEL_SHIFT]}}
                   & e1_shift_q[lane*WORD_W +: WORD_W])
                | ({WORD_W{e1_sel_x_q[BAND][SEL_PASS]}}
                   & e1_pass_q[lane*WORD_W +: WORD_W])
                | ({WORD_W{e1_sel_x_q[BAND][SEL_SLT]}} & slt_l);

            always_comb begin
                case (e1_cond_x_q[BAND])
                    3'b000:  taken_l = e1_eq_q[lane];       // BEQ
                    3'b001:  taken_l = !e1_eq_q[lane];      // BNE
                    3'b100:  taken_l = e1_lts_q[lane];      // BLT
                    3'b101:  taken_l = !e1_lts_q[lane];     // BGE
                    3'b110:  taken_l = e1_ltu_q[lane];      // BLTU
                    3'b111:  taken_l = !e1_ltu_q[lane];     // BGEU
                    default: taken_l = 1'b0;
                endcase
            end

            assign taken_v[lane] = taken_l;
        end
    endgenerate

    // ---- warp-wide reduction (§4.2/§2.6), registered as scalars -------------
    logic [LANES-1:0] tk_d;
    logic             diverged_d;
    logic             taken_uniform_d;
    assign tk_d            = taken_v & e1_mask_q;
    assign diverged_d      = (tk_d != '0) && (tk_d != e1_mask_q);
    assign taken_uniform_d = (tk_d == e1_mask_q);

    // JALR's real PC equalities, off three REGISTERED words; both computed
    // in parallel behind the 1-bit prediction select the resolve stage
    // applies.
    logic jalr_ne_pci_d;
    logic jalr_ne_pc4_d;
    assign jalr_ne_pci_d = (e1_jalr_t_q != e1_pci_q);
    assign jalr_ne_pc4_d = (e1_jalr_t_q != e1_pc4_q);

    // ---- the EX2 rank (gated by the freeze) ---------------------------------
    logic                 e2_valid_q;
    logic [WARP_W-1:0]    e2_warp_q;
    logic [DEST_W-1:0]    e2_rd_q;
    logic                 e2_wb_q;
    logic [LANES-1:0]     e2_mask_q;
    logic [OPERAND_W-1:0] e2_res_q;
    logic [LANES-1:0]     e2_tk_q;
    logic                 e2_diverged_q;
    logic                 e2_taken_uniform_q;
    logic                 e2_jalr_ne_pci_q;
    logic                 e2_jalr_ne_pc4_q;
    logic [31:0]          e2_pci_q;
    logic [31:0]          e2_pc4_q;
    logic [31:0]          e2_jalr_t_q;
    logic                 e2_branch_q;
    logic                 e2_jump_q;
    logic                 e2_jalr_q;
    logic                 e2_tmemrd_q;
    logic                 e2_join_q;
    logic                 e2_csr_q;
    logic [2:0]           e2_csrid_q;
    logic                 e2_pred_q;
    logic                 e2_immne4_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e2_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            e2_valid_q <= e1_valid_q;
        end
    end

    // no-reset: the e2 payload is only consumed when e2_valid_q (reset) is
    // set.
    always_ff @(posedge clk) begin
        if (e1_valid_q && !wb_stall_q) begin
            e2_warp_q          <= e1_warp_q;
            e2_rd_q            <= e1_rd_q;
            e2_wb_q            <= e1_wb_q;
            e2_mask_q          <= e1_mask_q;
            e2_res_q           <= res_v;
            e2_tk_q            <= tk_d;
            e2_diverged_q      <= diverged_d;
            e2_taken_uniform_q <= taken_uniform_d;
            e2_jalr_ne_pci_q   <= jalr_ne_pci_d;
            e2_jalr_ne_pc4_q   <= jalr_ne_pc4_d;
            e2_pci_q           <= e1_pci_q;
            e2_pc4_q           <= e1_pc4_q;
            e2_jalr_t_q        <= e1_jalr_t_q;
            e2_branch_q        <= e1_branch_q;
            e2_jump_q          <= e1_jump_q;
            e2_jalr_q          <= e1_jalr_q;
            e2_tmemrd_q        <= e1_tmemrd_q;
            e2_join_q          <= e1_join_q;
            e2_csr_q           <= e1_csr_q;
            e2_csrid_q         <= e1_csrid_q;
            e2_pred_q          <= e1_pred_q;
            e2_immne4_q        <= e1_immne4_q;
        end
    end

    // =========================================================================
    // EX3 — RESOLVE, combinational off the e2 rank (pure scalar logic: the
    // reduce and the equalities stand registered)
    // =========================================================================

    logic flush_bj;    // branch/jump flush, decided this resolve cycle
    always_comb begin
        if (e2_branch_q) begin
            // Divergent: ALWAYS flush to the fall-through (§2.6 pinned
            // policy — the mask narrowed, so the full-mask speculative path
            // is invalid). Uniform: predicted {pci,pc4} vs actual {pci,pc4}
            // differ iff direction differs AND the two PCs differ.
            flush_bj = e2_diverged_q
                       || ((e2_pred_q != e2_taken_uniform_q) && e2_immne4_q);
        end else if (e2_jump_q) begin
            // JAL (actual = pci): flush iff predicted pc4 differs from pci.
            // JALR (actual = jalr_t): flush iff it differs from the
            // predicted side.
            flush_bj = e2_jalr_q ? (e2_pred_q ? e2_jalr_ne_pci_q
                                              : e2_jalr_ne_pc4_q)
                                 : (!e2_pred_q && e2_immne4_q);
        end else begin
            flush_bj = 1'b0;
        end
    end

    // Redirect target (consumed only under a flush): the actual next-PC.
    logic [31:0] actual_next;
    always_comb begin
        if (e2_branch_q) begin
            actual_next = e2_taken_uniform_q ? e2_pci_q : e2_pc4_q;
        end else begin
            actual_next = e2_jalr_q ? e2_jalr_t_q : e2_pci_q;   // JAL: pc+imm
        end
    end

    // JOIN outcome (provisional face, standing during this EX3 cycle; §2.6).
    logic jn_switch;
    logic jn_merge;
    logic jn_nop;
    assign jn_switch = e2_join_q && jn_valid && (jn_outcome == dispatch_pkg::JN_SWITCH);
    assign jn_merge  = e2_join_q && jn_valid && (jn_outcome == dispatch_pkg::JN_MERGE);
    assign jn_nop    = e2_join_q && jn_valid && (jn_outcome == dispatch_pkg::JN_NOP);

    // Once-per-op side-effect gate (header: the row-17 dedup).
    logic side_fire;
    assign side_fire = e2_valid_q && !was_frozen_q;

    // ---- JOIN multi-merge drain (§2.6/§4.2) ---------------------------------
    // Sized constants in the concat spelling (apostrophe casts are outside
    // the pinned subset).
    localparam logic [JOIN_N_W-1:0] JN_ONE = {{(JOIN_N_W-1){1'b0}}, 1'b1};
    localparam logic [JOIN_N_W-1:0] JN_TWO = {{(JOIN_N_W-2){1'b0}}, 2'b10};

    logic [JOIN_N_W-1:0] drain_q;
    logic [WARP_W-1:0]   drain_warp_q;
    logic                drain_busy;
    logic                arm;
    logic                drain_pop;
    assign drain_busy = (drain_q != '0);
    assign arm        = side_fire && jn_merge && (jn_drain_n >= JN_TWO)
                        && !drain_busy;
    // Final pop: the cycle the count would reach zero (advance is
    // stall-gated in lockstep with the frozen pipeline).
    assign drain_pop  = (drain_q == JN_ONE) && !wb_stall_q;

    // The arm is NOT gated on wb_stall_q (header: an op's first EX3
    // evaluation may be a frozen cycle, and the once-per-op arm must load on
    // that first presentation); the advance is.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            drain_q <= '0;
        end else if (arm) begin
            drain_q <= jn_drain_n - JN_ONE;
        end else if (drain_busy && !wb_stall_q) begin
            drain_q <= drain_q - JN_ONE;
        end
    end

    // no-reset: drain_warp_q is only consumed while drain_q (reset) is
    // non-zero.
    always_ff @(posedge clk) begin
        if (arm) begin
            drain_warp_q <= e2_warp_q;
        end
    end

    // ---- side-effect outputs (all COMBINATIONAL, the EX3 cycle) -------------
    assign rdr_valid  = side_fire && (flush_bj || jn_switch);
    assign rdr_warp   = e2_warp_q;
    assign rdr_target = jn_switch ? jn_next_pc : actual_next;

    // Shadow clear: a correctly-predicted branch/jump, a JOIN_NOP, a
    // single-entry (or drain-collided) JOIN_MERGE — plus the deferred clear
    // at a drain's final pop, which may name a DIFFERENT warp the same
    // cycle (hence the per-warp vector).
    logic resolve_ok;
    assign resolve_ok = ((e2_branch_q || e2_jump_q) && !flush_bj)
                     || jn_nop
                     || (jn_merge && ((jn_drain_n < JN_TWO) || drain_busy));

    always_comb begin
        bs_clear = '0;
        if (side_fire && resolve_ok) begin
            bs_clear[e2_warp_q] = 1'b1;
        end
        if (drain_pop) begin
            bs_clear[drain_warp_q] = 1'b1;
        end
    end

    // Divergence push (§2.6): the parked taken-side group. other_pc is the
    // branch target pc+imm (the taken side parks; the fall-through runs
    // first); the armed rpc is the stack unit's own.
    assign dv_push              = side_fire && e2_branch_q && e2_diverged_q;
    assign dv_push_warp         = e2_warp_q;
    assign dv_push_other_pc     = e2_pci_q;
    assign dv_push_other_mask   = e2_tk_q;
    assign dv_push_restore_mask = e2_mask_q;

    // ---- the §6.4 identity-CSR read value -----------------------------------
    // A CONSTANT VECTOR per id (header): lane i's lane_id is the literal i,
    // num_warps is the launch-latched resident count, warp_id is this
    // bundle's own registered warp tag. Built HERE, at the point of use, off
    // narrow registered controls — nothing wide was pipelined to reach it,
    // and the kernel-constant warp count needs no rank of its own. Every
    // bit above an id's own width is a hard zero, and the default fill IS
    // that zero-extension, so what the fitter sees per lane is a handful of
    // selected bits rather than a 32-bit mux.
    localparam int LANE_IDX_W = 5;           // $clog2(LANES)
    localparam int NWARPS_W   = WARP_W + 1;  // 1..NUM_WARPS needs one extra bit

    logic [OPERAND_W-1:0] csr_v;

    always_comb begin
        csr_v = '0;
        for (int unsigned i = 0; i < LANES; i++) begin
            // The decode is TOTAL: id codes 5-7 are unencodable — a CSR
            // address outside the §6.4 identity set is an illegal
            // instruction (§4.8.3) and never reaches dispatch — so they fold
            // onto the warp_id arm.
            case (e2_csrid_q)
                dispatch_pkg::ALU_CSR_LANE_ID:
                    csr_v[i*WORD_W +: LANE_IDX_W] = i[LANE_IDX_W-1:0];
                dispatch_pkg::ALU_CSR_NUM_WARPS:
                    csr_v[i*WORD_W +: NWARPS_W]   = nwarps_q;
                dispatch_pkg::ALU_CSR_SM_ID:
                    csr_v[i*WORD_W +: 8]          = sm_id;
                dispatch_pkg::ALU_CSR_NUM_SMS:
                    csr_v[i*WORD_W +: 8]          = num_sms;
                default:
                    csr_v[i*WORD_W +: WARP_W]     = e2_warp_q;
            endcase
        end
    end

    // ---- the §4.7 single-entry result buffer --------------------------------
    // Captures at the end of EX3; presents (and is consumed) the following
    // cycle — offset 8 from the issue stage's ELIG rank (ledger D2).
    // Suppressed for x0/no-rd
    // (§4.7: no bitmap slot was reserved). The overwrite on the next
    // unfrozen edge is the natural clear, and the skid rank below catches
    // whatever that overwrite discards.
    logic                 fx_valid_q;
    logic [WARP_W-1:0]    fx_warp_q;
    logic [DEST_W-1:0]    fx_dest_q;
    logic [LANES-1:0]     fx_mask_q;
    logic [OPERAND_W-1:0] fx_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fx_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            fx_valid_q <= e2_valid_q && e2_wb_q;
        end
    end

    // no-reset: fx_{warp,dest,mask,data}_q are only consumed when
    // fx_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (e2_valid_q && e2_wb_q && !wb_stall_q) begin
            fx_warp_q <= e2_warp_q;
            fx_dest_q <= e2_rd_q;
            fx_mask_q <= e2_mask_q;
            // Three-way, over classes that are mutually exclusive by
            // construction: the §4.6 TMEMRD row (lanes 1:1), the §6.4 CSR
            // constant vector, or the EX2 result. Both special inputs enter
            // HERE and not as EX2 select-network candidates.
            fx_data_q <= e2_tmemrd_q ? tm_row
                                     : (e2_csr_q ? csr_v : e2_res_q);
        end
    end

    // ---- the §4.7 skid rank -------------------------------------------------
    // One rank behind the result buffer, advancing on the same unfrozen
    // edges: it catches whatever the result rank's overwrite would otherwise
    // have discarded. The select below presents it while the registered stall
    // is high — the cycle on which the entry the overwrite preempted is
    // exactly what this rank holds. The valid bit copies UNCONDITIONALLY — an
    // unfrozen edge that leaves fx_valid_q low clears this rank too, so an
    // already-consumed result never lingers here.
    logic                 fxs_valid_q;
    logic [WARP_W-1:0]    fxs_warp_q;
    logic [DEST_W-1:0]    fxs_dest_q;
    logic [LANES-1:0]     fxs_mask_q;
    logic [OPERAND_W-1:0] fxs_data_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fxs_valid_q <= 1'b0;
        end else if (!wb_stall_q) begin
            fxs_valid_q <= fx_valid_q;
        end
    end

    // no-reset: fxs_{warp,dest,mask,data}_q are only consumed when
    // fxs_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (fx_valid_q && !wb_stall_q) begin
            fxs_warp_q <= fx_warp_q;
            fxs_dest_q <= fx_dest_q;
            fxs_mask_q <= fx_mask_q;
            fxs_data_q <= fx_data_q;
        end
    end

    // ---- the presented face: one select between the two adjacent ranks ------
    // The select is a KEPT node: without `keep` the synthesizer folds it into
    // the arbiter's winner-mux arms downstream, which puts BOTH ranks' data
    // wires on the path into the arbiter and moves the select out of this
    // unit; kept, exactly one bundle leaves here and the 2:1 sits beside the
    // two registers it selects between.
    (* keep = 1, dont_touch = "yes" *) logic                               fx_valid_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::WARP_W-1:0]    fx_warp_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::DEST_W-1:0]    fx_dest_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::LANES-1:0]     fx_mask_x;
    (* keep = 1, dont_touch = "yes" *) logic [dispatch_pkg::OPERAND_W-1:0] fx_data_x;
    assign fx_valid_x = wb_stall_q ? fxs_valid_q : fx_valid_q;
    assign fx_warp_x  = wb_stall_q ? fxs_warp_q  : fx_warp_q;
    assign fx_dest_x  = wb_stall_q ? fxs_dest_q  : fx_dest_q;
    // The wide selects, one band per skid replica (the port's note), in the
    // package's one shared form.
    assign fx_mask_x = dispatch_pkg::wb_skid_mask(wb_stall_skid_q, fxs_mask_q, fx_mask_q);
    assign fx_data_x = dispatch_pkg::wb_skid_data(wb_stall_skid_q, fxs_data_q, fx_data_q);
    assign fx_valid = fx_valid_x;
    assign fx_warp  = fx_warp_x;
    assign fx_dest  = fx_dest_x;
    assign fx_mask  = fx_mask_x;
    assign fx_data  = fx_data_x;

    // The bundle's rs1/rs2 read ADDRESSES served opcol's GPRF drive; the
    // operands arrive as dp_rs1_q/dp_rs2_q.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_fields;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_fields = ^{dp_bundle_q.rs1, dp_bundle_q.rs2};

endmodule
