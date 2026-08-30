// issue_pkg — the issue stage's own types and geometry (spec §4.2/§4.3/§4.7,
// §8). The peer of dispatch_pkg for the warp scheduler + scoreboard pair:
// what the scheduler CONSUMES (one per-warp instruction-buffer head entry),
// the geometry it schedules against (the writeback bitmap, the per-unit issue
// spacings, the divide travel window), and the per-warp diagnostic enum its
// TBs observe. dispatch_pkg holds what the scheduler PRODUCES (the 128-bit
// dispatch_bundle_t and the unit-local `op` encodings) — nothing in this file
// re-declares a bundle field's encoding.
//
// GEOMETRY RESTATEMENT RULE (rtl_coding_standard.md § Packages: the package
// layer is a forest, not a graph — the yosys default frontend rejects a
// qualified `other_pkg::NAME` inside a package body). The widths below that
// also exist in dispatch_pkg — WARP_W / DEST_W / UNIT_W / OP_W / NUM_WARPS —
// are RESTATED, not referenced. All copies are the spec values; the merge
// point is the future tree-wide root package. Two derived offsets below have
// the same relationship to dispatch_pkg's constants and are likewise pinned
// numerically here, with the derivation written out at each:
// WB_OFF_SFU = dispatch_pkg::SFU_OCCUPANCY + 4, WB_OFF_DIVIDE =
// dispatch_pkg::DIV_WC_COMPUTE + 7.
//
// ---------------------------------------------------------------------
// DEFAULT GEOMETRY IS PINNED (spec §4.3/§4.7)
//
// The sim computes the per-unit spacings and issue→writeback offsets at
// runtime from SimConfig (num_multiply_lanes, num_sfu_lanes, num_ldst_units,
// multiply_pipeline_stages, the scratchpad geometry). The RTL pins the
// architectural DEFAULT geometry as localparams — the same posture
// dispatch_pkg already takes for the divide and SFU datapath shapes. Every
// value below is the sim's default-configuration value, cross-checked against
// sim/include/gpu_sim/timing/execution_unit.h; changing a geometry default in
// the sim is a change to this package.
//
// ---------------------------------------------------------------------
// THE BUFFER-HEAD FACE (spec §4.2/§4.3)
//
// `ib_entry_t` is one per-warp instruction buffer entry. THE FACE IS TWO
// ENTRIES DEEP PER WARP (`hd0_*` = the head, `hd1_*` = the one behind it),
// which is the D4-REVISED contract the future front end inherits, and it is
// load-bearing rather than a convenience:
//
//   The issue path is three ranks (ELIG -> SELECT -> ACT), so a warp's
//   eligibility is computed one cycle BEFORE the cycle that selects it. With a
//   ONE-deep face that is unimplementable at full throughput — eligibility
//   computed at N describes the entry a selection at N pops, so the next cycle
//   would have to skip that warp and ONE WARP COULD ISSUE ONLY EVERY OTHER
//   CYCLE. With two entries the ELIG rank evaluates BOTH, producing a verdict
//   PAIR per warp, and the SELECT rank picks whichever is live: hd1's verdict
//   when the previous cycle's selection popped that warp, hd0's otherwise.
//   Sustained one-issue-per-cycle from a single warp is recovered exactly.
//
//   POP SEMANTICS ARE UNCHANGED: one pop advances the pair by one, so the
//   producer must present `hd1` of cycle N as `hd0` of cycle N+1 whenever a pop
//   pulses at N. A buffer holding one instruction presents it as hd0 with hd1
//   invalid; an empty buffer presents both invalid.
//
// Each entry carries everything needed to
// form a dispatch_bundle_t except `warp` (implied by which buffer the entry
// came from) and `active_mask` (per-warp divergence state, which rides the
// head face as TB-supplied state until the reconvergence unit lands), plus
// the static branch prediction and a set of PRE-DECODED class flags.
//
// The class flags are decode-side work recorded here deliberately. The
// scheduler's eligibility scan is eight warps wide and every gate in it is a
// term of one conjunction; re-deriving "is this a BARRIER" from an opcode at
// scan time would put a decoder inside that cone once per warp. Decode
// already knows each answer as a one-hot of its own type dispatch, so each
// flag is a wire out of a decoder that has to run anyway. Each flag below
// names the decode source that produces it.
//
// UNUSEDPARAM waiver: this package serves the scheduler, the scoreboard and
// their TBs, each using a subset of its constants (dispatch_pkg precedent).
/* verilator lint_off UNUSEDPARAM */
package issue_pkg;

    // ---- warp/register geometry (spec §3, §7; == dispatch_pkg's copies) -----
    localparam int NUM_WARPS = 8;               // MAX_WARPS (spec §3)
    localparam int WARP_W    = 3;               // $clog2(NUM_WARPS)
    localparam int DEST_W    = 5;               // RV32 architectural reg id
    localparam int NUM_REGS  = 32;              // per-thread registers (§7)
    localparam int UNIT_W    = 3;               // dispatch_pkg::exec_unit_e
    localparam int OP_W      = 10;              // dispatch_pkg::OP_W

    // ---- lane geometry (spec §3; == dispatch_pkg's copies) -----------------
    // Restated rather than referenced (the package layer is a forest —
    // dispatch_pkg's GEOMETRY RESTATEMENT RULE) and pinned equal to the
    // dispatch side at `sm_top`. Every timing constant below that the spec
    // writes as ceil(WARP_SIZE / lanes) is DERIVED from these, so a warp-width
    // change re-pins the whole offset table in one place. The narrow-unit lane
    // counts and the SFU pipe depth mirror dispatch_pkg's DIV_LANES /
    // DIV_MAX_ITER / SFU_LANES / SFU_PIPE_DEPTH and multiply_unit's NUM_LANES
    // by value; the address-generation cadence mirrors lsu_agen's BEAT_LANES
    // (the sim's num_ldst_units); the scratchpad's bank count mirrors
    // smem_pkg::BANKS and its RAM latency the sim's
    // shared_mem_bram_latency_cycles. Each lane count must divide LANES (the
    // units guard their own quotient).
    localparam int LANES          = 32;   // WARP_SIZE
    localparam int MUL_LANES      = 4;    // num_multiply_lanes
    localparam int SFU_LANES      = 2;    // num_sfu_lanes
    localparam int SFU_PIPE_DEPTH = 8;    // dispatch_pkg::SFU_PIPE_DEPTH
    localparam int DIV_LANES      = 4;    // dispatch_pkg::DIV_LANES
    localparam int DIV_MAX_ITER   = 32;   // dispatch_pkg::DIV_MAX_ITER — the
                                          // dividend's bit count, NOT lanes
    localparam int LDST_UNITS     = 8;    // num_ldst_units (AGEN_BEAT_LANES)
    localparam int SMEM_BANKS     = 16;   // smem_pkg::BANKS
    localparam int SMEM_BRAM_LAT  = 1;    // shared_mem_bram_latency_cycles
    // The scratchpad serves a warp in LANES / BANKS lane phases, one phase
    // when the warp is no wider than the bank row (smem_pkg::PHASES by value).
    localparam int SMEM_PHASES    = (LANES > SMEM_BANKS) ? LANES / SMEM_BANKS : 1;
    // The two derived occupancies the table below keys off:
    // dispatch_pkg::SFU_OCCUPANCY and dispatch_pkg::DIV_WC_COMPUTE, by value.
    localparam int SFU_OCCUPANCY  = LANES / SFU_LANES + SFU_PIPE_DEPTH;   // 24
    localparam int DIV_WC_COMPUTE = (LANES / DIV_LANES) * (DIV_MAX_ITER + 2); // 272

    // ---- scoreboard counter width (spec §8) --------------------------------
    // The three per-warp outstanding counters (tensor / copy / LSU) are 8-bit.
    // Each is bounded by the issue gate that refuses at its cap —
    // tensor_fifo_depth, copy_fifo_depth, gather_entries — and the sim's
    // SimConfig::validate() holds each of those <= 255, so no legal
    // configuration can wrap the counter. There is no saturation logic
    // anywhere: the bound is structural, not clamped.
    localparam int OUTSTANDING_W = 8;

    // ---- the binding writeback-slot bitmap (spec §4.3/§4.7) ----------------
    // A SHIFTING array of reserved future writeback cycles, one entry per
    // cycle: bit i of the committed bitmap means "a writeback is already
    // promised i cycles from now", and the array shifts one place toward bit 0
    // on every non-frozen cycle, which retires bit 0 as its cycle arrives.
    // Every position the issue stage touches is therefore a COMPILE-TIME
    // CONSTANT index — the refuse test for a unit is the bit at its own §4.7
    // offset, the reservation is a bit-set at a constant position — so the
    // structure carries no head pointer, no modular slot arithmetic and no
    // wide indexed read. Its length is 1 + the largest offset the refuse test
    // reads, and the divide's worst case (WB_OFF_DIVIDE below, 279 at the
    // shipped geometry) is by far the largest.
    localparam int BITMAP_LEN   = DIV_WC_COMPUTE + 7 + 1;

    // ---- issue→writeback reserved-slot offsets (spec §4.7 offset table) ----
    // The cycle distance from the ELIG cycle — the cycle the §4.3 scan
    // evaluates a warp's candidate, which is the three-rank stage's anchor
    // point — to the cycle the writeback arbiter consumes the result. The
    // issue stage is pipelined ELIG -> SELECT -> ACT, so the dispatch face
    // stands FOUR registered edges after the evaluation
    // (elig -> select -> act/issue-face -> operand collect -> dispatch), and
    // every offset below is those edges plus its unit's own datapath depth.
    //
    // A candidate is REFUSED when the bitmap bit at its own offset is already
    // claimed, and the op that issues reserves the bit standing for its
    // writeback cycle — this is what makes fixed-vs-fixed (and
    // fixed-vs-due-divide) contention structurally impossible at the arbiter
    // (§4.7). Correctness-critical: these are the exact values each unit's
    // datapath depth produces.
    //
    // Global LDST loads retire variably through the gather file and reserve
    // NOTHING; TMMA/TMEMLD/TMEMZ and CPASYNC are off-arbiter and reserve
    // nothing; an x0/no-rd op of any unit reserves nothing (§4.7).
    localparam int WB_OFF_ALU      = 8;    // 3 ALU stage boundaries + the 5
                                           // REGISTERED issue-path edges;
                                           // TMEMRD retires here too
    localparam int WB_OFF_MULTIPLY = 4 + 4 + (LANES / MUL_LANES - 1);
                                           // multiply_pipeline_stages (4) + 4
                                           // + (drain groups (8) - 1) = 15
    localparam int WB_OFF_SFU      = SFU_OCCUPANCY + 4;
                                           // dispatch_pkg::SFU_OCCUPANCY (24)
                                           // + 4 remaining REGISTERED edges
    localparam int WB_OFF_DIVIDE   = DIV_WC_COMPUTE + 7;
                                           // dispatch_pkg::DIV_WC_COMPUTE
                                           // (272) + 7 — the WORST-CASE slot;
                                           // the actual drain is usually far
                                           // earlier and opportunistic (§4.6)
    // A reservable SHLD claims the deterministic scratchpad-path slot: the
    // §4.3 fast-path distance (13 at the default geometry — 4 + ceil(32/8) +
    // 1 + bram latency + 32/banks + 1) PLUS one hold-margin cycle. The margin
    // is what makes the slot robust rather than knife-edge: the SMEM unit is
    // exempt from the §4.7 freeze while the bitmap is not, so a stall
    // elapsing mid-flight skews arrival by ±1 and the margin turns every
    // reachable skew into early-or-on-time, which the unit's deadline hold
    // absorbs.
    localparam int WB_OFF_SHLD     = 4 + LANES / LDST_UNITS + 1 + SMEM_BRAM_LAT
                                     + SMEM_PHASES + 1 + 1;          // 14

    // The SHLD fast-path POP distance: elig->accept (4 — the three-rank
    // stage's four registered edges to the dispatch face) + the addr-gen
    // beats (ceil(WARP_SIZE / num_ldst_units) = 4) + the FIFO pop (1) = 9 at
    // the default geometry — the sim's `smem_pop_offset_`. WB_OFF_SHLD above
    // says WHERE a reserved load's writeback lands; this says WHEN that load wants
    // the single-in-flight scratchpad unit, and it is what the pipelined
    // half of the §4.3 reservability predicate looks ahead by: a load whose
    // pop lands after the previous reserved load's writeback frees the unit
    // runs the fast path back-to-back, so an occupied path does not forfeit
    // the reservation.
    localparam int POP_OFF_SHLD    = 4 + LANES / LDST_UNITS + 1;     // 9

    // ---- per-unit issue spacing (spec §4.3 unit_busy_ countdowns) ----------
    // Cycles for which a unit refuses a SECOND issue after one it accepted —
    // the scheduler's own bookkeeping, never a poll of a downstream busy wire.
    // ALU is fully pipelined (no input-side structural gate at all; it is
    // limited only by the writeback bitmap). MULTIPLY, SFU and LDST each hold
    // exactly ONE op in a single front-end slot while the warp drains through
    // in lane groups, and each unit's accept overwrites that slot
    // unconditionally, so an unspaced second issue would clobber the drain.
    localparam int SPACING_ALU      = 0;   // fully pipelined
    localparam int SPACING_MULTIPLY = LANES / MUL_LANES;
                                           // ceil(32 / num_multiply_lanes(4)) = 8
    localparam int SPACING_SFU      = SFU_OCCUPANCY;
                                           // dispatch_pkg::SFU_OCCUPANCY —
                                           // groups(16) + pipe depth(8) = 24
    localparam int SPACING_LDST     = LANES / LDST_UNITS;
                                           // ceil(32 / num_ldst_units(8)) = 4:
                                           // the addr-gen cadence, SHARED by
                                           // global and shared-memory ops
                                           // (one AGU pending slot serves both)


    // DIVIDE has no compile-time spacing: its occupancy is data-dependent
    // (radix-2 early-out per lane group) and drain-dependent, so the scheduler
    // gates DIV issue on `countdown OR divide_unit.busy_q`. The countdown is
    // the elig->accept TRAVEL WINDOW — the registered edges elig -> select ->
    // act -> operand collect -> unit during which the unit's busy bit is not
    // yet observable. The value is EXACT rather than approximate because it is
    // load-bearing: the window is the only thing that refuses a second DIV
    // decided before busy_q has risen (spec §4.3). An evaluation at N reaches
    // the unit's face at N+4 and its busy bit is observable from N+5, so the
    // window covers N+1..N+4 and hands off at N+5.
    //
    // ARMING NOTE, shared by all four countdowns above and this one: the
    // issue stage arms them from its ACT rank, TWO cycles after the ELIG
    // evaluation they belong to, and both intervening cycles are covered by
    // the stage's depth-2 in-flight bypass instead (the SELECT-rank record at
    // N+1, the ACT-rank record at N+2) — so each is armed with its constant
    // MINUS TWO and the gate's `> 1` test is unchanged.
    localparam int DIV_TRAVEL_WINDOW = 5;

    // ---- the instruction-buffer head entry (spec §4.2/§4.3) ----------------
    typedef struct packed {
        // --- dispatch_bundle_t's fields, minus warp and active_mask ---------
        logic [31:0]       pc;
        logic [UNIT_W-1:0] unit;    // dispatch_pkg::exec_unit_e by value
        logic [OP_W-1:0]   op;      // the unit-local operation select
        logic              has_rd;
        logic [DEST_W-1:0] rd;
        logic [DEST_W-1:0] rs1;
        logic [DEST_W-1:0] rs2;     // TMMA's rd-field source already rides
                                    // here (a DECODE-side field mux, §4.4)
        logic [31:0]       imm;

        // --- static branch prediction (spec §4.2) ---------------------------
        // Decode source: the sign of the branch immediate (backward branches
        // predicted taken), 1 for JAL, 0 for JALR. The predicted TARGET is
        // always pc + imm, so this one bit reconstructs the whole prediction
        // at resolve. Carried as a named bit rather than read out of
        // `op[7]` because the shadow-setting set includes JOIN, whose ALU
        // class does not use that bit.
        logic              predicted_taken;

        // --- pre-decoded class flags (see header) ---------------------------
        // Each names the decode-side one-hot that produces it. The two
        // scheduler-visible groups are: the ISSUE GATES (barrier / twait /
        // cpwait / shadow / memory classification) and the ISSUE-CONSUMED
        // ARMS (barrier park, side-state writes, panic registration).

        // BARRIER, custom-2 funct3=0x0 (§2.5). Issue-consumed: the warp parks
        // until every active warp has arrived, then all release atomically.
        logic              is_barrier;
        // TWAIT, custom-0 funct3=0x4 (§2.2). Ineligible while this warp's
        // outstanding-TENSOR counter is > imm; the counter's ONLY issue gate.
        logic              is_twait;
        // CPWAIT, custom-2 funct3=0x6 (§2.7.3). The exact peer of is_twait on
        // the outstanding-COPY counter; likewise that counter's only gate.
        logic              is_cpwait;
        // TMEMBASE, custom-2 funct3=0x1 (§2.2). Issue-consumed: writes the
        // per-warp TMEM base register, no unit, no writeback.
        logic              is_tmembase;
        // EBREAK, SYSTEM opcode with imm 1 (§4.8.3). Issue-consumed: registers
        // a panic cause.
        logic              is_ebreak;
        // No legal decode (§4.8.3). Issue-consumed: registers a panic cause.
        // Decode source: the fall-through arm of the opcode dispatch.
        logic              is_invalid;
        // ECALL, SYSTEM opcode with imm 0 (§6.5). The warp is marked inactive
        // at dispatch, so this flag rides to the operand collector rather than
        // gating issue.
        logic              is_ecall;
        // Enters the BRANCH SHADOW at issue (§4.3, timing_discipline row 5):
        // BRANCH, JAL, JALR — and JOIN (custom-0 funct3=0x6), which may
        // redirect on JOIN_SWITCH (§2.6/§4.2). SETRPC does NOT: it only arms
        // the pending reconvergence PC and is a plain ALU op. Decode source:
        // the OR of those four type arms.
        logic              shadow_setting;
        // A TMEM WRITER: TMMA (custom-0 funct3=0x0/0x1), TMEMLD (custom-2
        // funct3=0x3), TMEMZ (custom-0 funct3=0x3) — the three ops that
        // increment the outstanding-tensor counter at issue and gate on the
        // tensor orchestrator's FIFO occupancy (§4.3, §8).
        logic              is_tensor_writer;
        // CPASYNC, custom-2 funct3=0x4 (§2.7.2). Increments the
        // outstanding-copy counter at issue; gates on the copy FIFO's
        // occupancy; snapshots the per-warp copy shape.
        logic              is_cpasync;
        // CPSHAPE, custom-2 funct3=0x5 (§2.7.1). Issue-stage side-state write
        // of the per-warp copy shape; runs on the ALU with has_rd = 0.
        logic              is_cpshape;
        // SETRPC, custom-0 funct3=0x5 (§2.6). Issue-stage side-state write of
        // the per-warp ARMED RPC, whose address is `pc + imm` off this same
        // entry — the exact peer of is_cpshape, and needed for the same
        // reason: SETRPC dispatches as an arithmetic ADD with has_rd = 0
        // (§4.5), so nothing downstream of decode can tell it from a FENCE, a
        // CPSHAPE or an ADD to x0. The arm is consumed by the NEXT
        // instruction — a divergent branch takes it, anything else clears it
        // — so `reconv_stack` reads this off the issue stage rather than the
        // dispatch face: the issue-consumed ops (BARRIER, TMEMBASE) clear the
        // arm too, and they never reach dispatch.
        logic              is_setrpc;
        // TMEMRD, custom-0 funct3=0x2 (§7.1). An ordinary ALU-path op whose
        // ONE gate is the structural row-parity read-port check (§4.3) — it
        // has no counter gate at any outstanding-tensor value.
        logic              is_tmemrd;

        // Memory classification (§2.4, §4.3, §5.2, §8). is_load / is_store
        // name the DIRECTION, is_shared names the PATH; a GLOBAL op is
        // therefore `(is_load | is_store) & ~is_shared`. Decode sources:
        // is_load = LOAD (opcode 0x03) or SHLD (custom-2 funct3=0x2);
        // is_store = STORE (opcode 0x23) or SHST (custom-3 funct3=0x2);
        // is_shared = SHLD or SHST.
        //
        // Classifying by DECODED TYPE is load-bearing, not incidental: the
        // per-warp outstanding-LSU gate, the choice of occupancy FIFO, the
        // SHLD reserved-writeback gate and §8's fully-inactive-global-load pending
        // suppression all key on it. A zero-mask op executes no lane, so any
        // classification derived from lane behavior would report "not shared"
        // for a fully inactive SHLD and misroute every one of those decisions.
        logic              is_load;
        logic              is_store;
        logic              is_shared;
    } ib_entry_t;

    // Width of ib_entry_t, written as the field sum so it is usable in a
    // parameter position on every frontend (dispatch_pkg precedent).
    localparam int IB_ENTRY_W = 32 + UNIT_W + OP_W + 1 + DEST_W + DEST_W
                              + DEST_W + 32 + 1 + 16;   // 110

    // ---- the pending-source face that rides beside an entry (§8, §4.3) ----
    // Three bits per buffered entry — one per register field the §4.3 RAW/WAW
    // conjunction reads — carrying that field's PENDING bit as the scoreboard
    // has it committed. The instruction buffer maintains them incrementally
    // from the scoreboard's single set and single clear port
    // (`instr_buffer`'s header carries the induction), so the issue stage's
    // eligibility read is a bare flop read of the face rather than three 32:1
    // muxes into the pending plane. The field order is `ib_entry_t`'s.
    localparam int IB_PEND_W   = 3;
    localparam int IB_PEND_RS1 = 0;
    localparam int IB_PEND_RS2 = 1;
    localparam int IB_PEND_RD  = 2;

    // ---- per-warp issue diagnostic (TB observability) ----------------------
    // Why each warp did or did not issue on a cycle. Mirrors the sim's
    // SchedulerIssueOutcome (timing/warp_scheduler.h) VALUE FOR VALUE, in
    // enum-declaration order, so a diagnostic captured from the RTL and one
    // captured from the timing model are directly comparable at L2 replay and
    // L3 lockstep. This enum is observability only — no gate reads it.
    //
    // The values in scan order: the warp is off (INACTIVE) or parked at a
    // barrier (AT_BARRIER); it has no candidate (BUFFER_EMPTY); it is in a
    // branch shadow (BRANCH_SHADOW); its candidate has a RAW/WAW conflict
    // (SCOREBOARD); a counter hold is unmet (AT_TWAIT / AT_CPWAIT); a
    // structural resource refuses it (the UNIT_BUSY_* family, plus
    // LSU_OUTSTANDING for a warp whose own memory budget — not the unit — is
    // spent, and TMEM_PORT_PARITY for a TMEMRD whose row parity collides with
    // the drain's read at its execute cycle); or it was eligible and simply
    // lost the round-robin scan (READY_NOT_SELECTED). Exactly one warp per
    // cycle can report ISSUED.
    //
    // SMEM_STORE_DRAIN IS RTL-ONLY AND SITS PAST THE MIRROR. It is the §5.7
    // RAW gate: a TMMA/TMEMLD held out of issue until the shared-memory store
    // path is quiescent, so a warp's staging SHSTs are in the banks before its
    // own operand fetch reads them. The functional model applies stores at
    // issue, so the timing model has no such gate and no counterpart code —
    // which is exactly why this value is APPENDED at 18 rather than inserted:
    // 0..17 stay value-for-value with `SchedulerIssueOutcome`, and a captured
    // 18 says "a gate the timing model does not have refused this warp"
    // instead of impersonating one that it does.
    typedef enum logic [4:0] {
        ISO_INACTIVE           = 5'd0,
        ISO_BUFFER_EMPTY       = 5'd1,
        ISO_BRANCH_SHADOW      = 5'd2,
        ISO_SCOREBOARD         = 5'd3,
        ISO_UNIT_BUSY_ALU      = 5'd4,
        ISO_UNIT_BUSY_MULTIPLY = 5'd5,
        ISO_UNIT_BUSY_DIVIDE   = 5'd6,
        ISO_UNIT_BUSY_SFU      = 5'd7,
        ISO_UNIT_BUSY_LDST     = 5'd8,
        ISO_LSU_OUTSTANDING    = 5'd9,
        ISO_UNIT_BUSY_TENSOR   = 5'd10,
        ISO_UNIT_BUSY_COPY     = 5'd11,
        ISO_AT_BARRIER         = 5'd12,
        ISO_AT_TWAIT           = 5'd13,
        ISO_AT_CPWAIT          = 5'd14,
        ISO_TMEM_PORT_PARITY   = 5'd15,
        ISO_READY_NOT_SELECTED = 5'd16,
        ISO_ISSUED             = 5'd17,
        ISO_SMEM_STORE_DRAIN   = 5'd18
    } issue_outcome_e;

    localparam int OUTCOME_W = 5;

endpackage
/* verilator lint_on UNUSEDPARAM */
