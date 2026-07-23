# Plan: A firm fault-registration & termination contract (wrong-path EBREAK, panic precision, fault unification)

**Branch:** `feature-exploration` (plan only; implementation branch TBD)
**Status:** IMPLEMENTED — all phases landed (Phase 1 `8d9d1b8`, Phase 2 `9902b08`, Phase 3 `385043a`, consolidation `ce9a0d4`); suite 80/80, all phases benchmark-cycle-neutral. User approved Option B (issue-time EBREAK) and the §7 recommendations. Phase 4 (user-requested follow-up) also landed: the consolidation refactors (shared `sim/tests/rv32_encode.h` encoder header across 28 test files; `WarpScheduler::issue_consumed()` helper) in `5e969b9`, and the misaligned-access fault (cause 0x9 — data alignment with lane-order-outer/alignment-before-bounds-inner priority, control-flow-target alignment with link/redirect suppression, scratchpad carve-out) in `b83f318`, suite 81/81, still benchmark-cycle-neutral. No follow-ups remain open.
**Author:** orchestrator

---

## 1. Motivation

Faults and kernel termination currently have **no firm contract**. The simulator never
states — and does not consistently implement — *what must complete before an exception is
registered*, *at which pipeline event it is registered*, or *what architectural state the
host may trust afterward*. The concrete symptom that motivated this plan is real and already
reproduced: **a speculative, wrong-path EBREAK latches a spurious fatal whole-SM panic**
(recorded in `project-plans/precious-tumbling-melody.md` Phase 1, reproduced at 1–6 warps,
masked at 7–8, currently held off only by a kernel-side workaround that bans `gpu_panic()`
from ret-shadow positions).

The root inconsistency: the design has **two fault registration points**.

- **Divergence panics (causes 0x3–0x6)** register at **issue/execute** in the functional
  model — behind the branch-shadow issue gate, therefore provably on the correct path.
  These are sound.
- **EBREAK** registers at **decode** (`decode_stage.cpp:76-81`), upstream of branch
  resolution, with no branch-shadow consultation (`DecodeStage` holds no
  `BranchShadowTracker` pointer). The only guard is the *same-cycle* redirect mask
  (`decode_stage.cpp:72`); a redirect that resolves any later cycle arrives too late — the
  panic has already fired and cannot be revoked.

Even an imprecise, drain-then-halt machine (which §4.8 deliberately is) must keep one
guarantee: **faults are never taken from the wrong path**. That is the guarantee EBREAK
currently breaks, and the spec never states it anywhere.

## 2. Findings ledger (evidence from the three audits)

Severity-ordered. File:line refs verified against the current tree.

| # | Sev | Defect | Evidence |
|---|-----|--------|----------|
| D1 | **HIGH** | **Wrong-path EBREAK → spurious fatal panic.** Decode fires `ebreak_request_` for any EBREAK in the fetch output register; only same-cycle redirects mask it. An EBREAK fetched behind an unresolved branch (or behind any `JALR` — the static predictor always predicts not-taken) decodes and panics cycles before the branch resolves. Reproduced bug. | `decode_stage.cpp:72,76-81`; `timing_model.cpp:708-713`; `branch_predictor.cpp:24-27`; `precious-tumbling-melody.md` L155-163; workaround headers in `tests/gpt2_prefill_cc/smoke_*.c` |
| D2 | MED | **One instruction architecturally commits *after* panic triggers.** `trigger()`/`trigger_functional()` only *stage* `active_=true`; the boundary cycle runs the full non-panic branch, so the scheduler issues one more instruction from another warp and `func_model_.execute()` mutates architectural state before the flush cascade. Contradicts spec §4.8's "the warp scheduler is immediately inhibited". | `timing_model.cpp:510,708-736,914,1005-1018`; `warp_scheduler.cpp:533` |
| D3 | MED | **Out-of-bounds memory access aborts the process.** `FlatMemory::check_bounds` throws `std::out_of_range`; nothing catches it. OOB load/store or runaway PC ⇒ `std::terminate` — no PANIC_CAUSE, no diagnostics, and (stores) partial cross-lane mutation already committed. Inconsistent with clamp-tolerant TMEM/SMEM/LUT. | `memory.h:60-65,77`; no try/catch in `warp_scheduler.cpp` / `perf_sim_backend.cpp` |
| D4 | MED | **Illegal instruction (0x2) diverges between backends.** Functional-only halts (exit 1); timing silently retires INVALID (never calls `execute()`) and keeps running. Same program, different architectural outcome. Documented as "known gap, not a contract" — but it is exactly the kind of gap this plan exists to close. | `functional_model.cpp:470`; `warp_scheduler.cpp:511-527`; spec §4.8.3 L575 |
| D5 | MED | **Functional-only backend is imprecise after a fault.** `run_functional_only` checks `is_panicked()` only after the whole per-cycle warp loop, so warps k+1…N−1 execute one more instruction after warp k faults, and the faulting warp's PC still advances. (The timing backend, by contrast, is precise for causes 0x3–0x6: single-issue + top-of-tick observation.) | `perf_sim_backend.cpp:41-47,67` |
| D6 | LOW-MED | **Fault-priority inversion + last-writer-wins clobber.** The top-of-tick EBREAK check runs before the functional-panic check, and `PanicController::trigger()` step 1 re-calls `func_model_.latch_panic()` (r31 cause). A possibly-wrong-path EBREAK therefore overwrites a genuine divergence fault's already-latched cause/warp/pc. `latch_panic()` has no already-panicked guard. | `timing_model.cpp:709-736`; `panic_controller.cpp:50-59`; `functional_model.cpp:90` |
| D7 | LOW | **JALR (0x4) fault is imprecise.** The link-register write (`pc+4`, all active lanes) commits during the lane sweep; the non-uniformity check latches only post-sweep. Faulting instruction's own write is not suppressed — the only latch site with this property. | `functional_model.cpp:485,504-506` |
| D8 | LOW-MED | **Runner exit-code taxonomy collapses everything to 1.** Panic, timeout/hang, load error, config error all `return 1`; the timing path prints no PANIC diagnostic line (functional path does). Automation cannot tell a panic from a hang. Also: no default watchdog (`--max-cycles=0` ⇒ a hang spins forever). | `perf_sim_backend.cpp:92-103,220-233`; `timing_model.cpp:1032-1038` |
| D9 | LOW | **Drain-timeout is silent.** `MAX_DRAIN_CYCLES=32` expiry halts identically to a clean drain — no stat, no diagnostic. A stuck unit is indistinguishable from quiescence. | `panic_controller.cpp:60-72` |
| D10 | SPEC | **Contract holes in the spec.** (a) No wrong-path/speculative suppression rule anywhere. (b) No statement of what architectural state is valid at panic. (c) §2.1 promises a *precise* alignment trap while §4.8's only fault machine is explicitly *imprecise* — unreconciled. (d) DONE's memory-visibility guarantee on *normal* termination is unstated (the code actually delivers it — `pipeline_drained()` includes cache/MSHR/write-buffer/mem-if idle — but the spec never promises it). (e) `timing_reference_traces.md` has zero panic/termination traces. | spec §2.1 L26, §4.2 L361/370, §4.8 L528-588, §6.5 L959-961 |

**What already works (do not re-fix):** the branch-shadow *issue* gate (ordinary wrong-path
instructions never functionally execute); same-cycle redirect masking at decode/fetch;
`trigger_functional()`'s cause-preserving skip of the r31 read; tensor-counter flush
compensation (tested); partial-mask (0x3) and stack-overflow (0x5) latch sites are genuinely
precise (zero mutation); BARRIER quorum excludes retired warps; **normal-termination drain
is complete in code** (`all_warps_done() && pipeline_drained()` covers cache, MSHRs, write
buffer, mem-if, tensor counters, FIFOs) — it just isn't contractual yet.

## 3. The proposed contract

This is the centerpiece; every code change below merely makes the implementation conform.
To be written into spec §4.8 as a new subsection ("Fault registration & termination
contract"):

1. **Registration point.** A fault is registered only for an instruction on the
   **committed (non-speculative) path** — for this in-order machine, at **issue**, the same
   event where the functional model executes. Decode-detected conditions (EBREAK, illegal
   instruction) must not become architecturally visible while the instruction could still be
   squashed by an unresolved same-warp redirect. This aligns EBREAK with the divergence
   panics, which already register at execute and are therefore immune.
2. **Wrong-path suppression rule.** Any instruction discarded by a redirect flush —
   including an EBREAK or INVALID — has no architectural effect of any kind, panic
   included.
3. **Precision statement (drain-imprecise, boundary-exact).** The panic remains
   drain-based (no mid-pipeline squash; in-flight results architecturally irrelevant;
   external memory abandoned — all unchanged from §4.8). But two new guarantees:
   (a) **no instruction issues (= functionally executes) after the cycle in which the fault
   is registered** — closing the boundary-cycle commit window (D2); and (b) **the faulting
   instruction's own architectural writes are suppressed** at every latch site (fixes JALR,
   D7). Register/memory state at `PANIC_PC` therefore reflects exactly the instructions
   issued before the fault, with the explicit carve-out that previously-issued in-flight
   ops complete during drain (their functional effects landed at their own issue — this is
   the existing model and stays).
4. **First-fault-wins.** `latch_panic()` becomes first-latch-wins; a later trigger cannot
   overwrite an earlier latched cause. Priority between same-tick sources: an
   execute-registered fault (older in program order, provably correct-path) beats a
   decode-originated one. Multi-warp same-cycle: lowest-numbered warp (per spec §4.8.1),
   now actually enforced and tested.
5. **Backend parity.** Functional-only and timing backends must agree on
   (halts?, warp, pc, cause) for the same program. The 0x2 divergence is closed (timing
   raises it, D4); functional-only adopts per-instruction panic checks (D5).
6. **Termination (DONE) memory guarantee.** On normal termination, STATUS.DONE implies all
   stores are globally visible (write buffer, MSHRs, mem-if drained) — promote the existing
   `pipeline_drained()` behavior to contract and lock it with a test.
7. **Host-visible taxonomy.** Distinct runner exit codes: 0 = DONE, 2 = panic, 3 =
   timeout/hang, 4 = load/config error (matching the codes `panic_drain_test` already
   uses). Timing path prints the same `PANIC: warp= pc= cause=` line as the functional
   path. Drain-timeout sets a dedicated stat + diagnostic.
8. **Alignment-trap reconciliation (spec-only for now).** §2.1's "precise alignment trap"
   promise is re-scoped: a future alignment fault will follow *this* contract
   (issue-registered, own-write suppressed, drain-imprecise) — deleting the unbuildable
   "precise trap on an imprecise machine" contradiction. Implementation stays out of scope.

## 4. Design

### 4.1 D1 — EBREAK registration (the load-bearing fix)

Two viable designs; **recommendation: Option B**.

- **Option A — decode-stage squash.** Keep decode detection; give `DecodeStage` access to
  per-warp "unresolved redirect in flight" state (from `BranchShadowTracker`) and defer the
  `ebreak_request_` while the warp is in a shadow; drop it if the resolving redirect
  flushes the warp's front end. Pros: preserves §4.8's 3-cycle trigger latency and the
  existing decode-backpressure deferral text. Cons: adds a second consumer of shadow state
  at a new pipeline depth, plus new defer/drop bookkeeping in decode — more cross-stage
  wiring (a new backward edge) and a second special-case EBREAK holding slot; the
  backpressure-deferral interaction (spec §4.2 L370) gets *more* intricate.
- **Option B — issue-stage registration (recommended).** Decode enrolls EBREAK into the
  instruction buffer like any instruction; the **scheduler** detects it at issue — behind
  the existing branch-shadow gate that already makes issue speculation-safe — and raises
  the panic (reusing the `trigger_functional`-style entry, with the r31 read done at
  registration). Wrong-path EBREAKs are then squashed by the *existing* redirect flush,
  with zero new mechanism. The decode-backpressure special case (§4.2 L370) and the
  deferred-EBREAK holding-slot logic are deleted outright. Cost: panic trigger moves ~2–3
  cycles later (decode→buffer→issue) — irrelevant for a fatal halt — and spec §4.2/§4.8
  timing text is rewritten (detection point becomes issue; the "single-issue ⇒ no same-cycle
  EBREAK tie" argument gets *stronger*). This matches the RTL-honest story: the panic
  source moves to the issue stage's already-existing correct-path point, mirroring
  "traps taken at retirement" in real GPUs.

Per the project's timing-models-match-target-RTL principle, Option B is also the simpler
hardware: one fault mux at issue rather than shadow-tracking wires routed into decode.

### 4.2 D2 — close the boundary-cycle commit window

At top-of-tick, a registered fault currently *stages* panic but the same tick still issues.
Fix: the pending-trigger condition (already computed at `timing_model.cpp:708-736`) drives a
**COMBINATIONAL backward inhibit wire** into the scheduler (same shape as
`pending_panic_flush_` / `deactivation_request_`): when a trigger fires this tick, the
scheduler's evaluate issues nothing. With Option B for D1, the EBREAK-registering issue slot
itself is the fault registration — the inhibit applies from the *next* tick's perspective
automatically for functional faults and same-tick for the EBREAK case; sketch both the
forward panic-request register and this backward inhibit per the timing-discipline rule
before coding.

### 4.3 D3 — memory faults become panics

Replace throw-on-OOB with a latched hardware panic, new cause **0x7 (out-of-bounds
access)** (and 0x8 for runaway instruction fetch, or fold both into 0x7 — decision point
§7). Semantics per contract §3.3: check **all active lanes' addresses before committing any
lane's write** (keeps the store's own writes suppressed — precision at the latch site, and
cheap: bounds check is address-only). Functional memory keeps flat semantics otherwise;
misalignment stays undefined (out of scope, but the spec note now points at contract §3.8).

### 4.4 D4 — illegal instruction in timing mode

Route INVALID through the normal issue path: instead of the silent-retire branch
(`warp_scheduler.cpp:511-527`), let `execute()` latch 0x2 exactly as functional-only does;
the existing top-of-tick `is_panicked()` observation then drives `trigger_functional()`.
Delete the §4.8.3 model-divergence caveat and the gap-locking test's expectation
(`test_sfu_integration.cpp` — the test flips from "locks the gap" to "locks the fix").

### 4.5 D5–D7 — functional-model precision

- D5: `run_functional_only` checks `is_panicked()` after **each** `execute()` call and
  stops advancing the faulting warp's PC on its own fault; add an `if (panicked_)` guard at
  the top of `execute()` as belt-and-braces.
- D6: `latch_panic()` becomes first-latch-wins; reorder the top-of-tick checks so the
  functional-fault observation runs before the EBREAK check (moot under Option B, where
  both register at issue and single-issue serializes them — but the guard stays).
- D7: hoist the JALR uniformity check above the lane sweep's rd write (compute per-lane
  targets first, compare, then write links).

### 4.6 D8–D9 — host surface

Exit codes {0,2,3,4} as in contract §3.7 (constants shared runner-wide; update
`launch_sequencer.h` consumers and any script scraping exit codes — audit
`tests/run_workload_benchmarks.sh` and `bench_compare.py` for `!= 0` assumptions, which
remain valid). `PANIC:` diagnostic line on the timing path. `Stats` field +
trace note for drain-timeout (trigger-table: `trace_and_perf_counters.md`). Watchdog: keep
`--max-cycles` opt-in (no silent default cap — benches run unbounded by design) but this is
a decision point (§7).

## 5. Phasing

Each phase ends with: full build (`cmake --build build -j8`), regression suite green,
`bench_compare.py --baseline <pre-phase-ref>` neutral (fault paths should be
perf-invisible; the D1/D2 issue-path edits are the ones to watch), docs per trigger table,
one atomic commit.

- **Phase 0 — contract into the spec.** Write §4.8's new contract subsection (§3 above);
  rewrite §4.2 L361/370 + §4.8.1 detection/timing text for Option B; fix the §2.1
  contradiction; add the DONE-visibility clause to §6.5; renumber/extend the cause-code
  table (0x7[/0x8], drain-timeout diagnostic). Add panic + normal-termination cycle traces
  to `timing_reference_traces.md` (hand-derived from the new spec text, per that doc's
  clean-room rule). No code. This is the review artifact — user signs off here before
  code moves.
- **Phase 1 — the wrong-path fix + precision boundary (D1, D2, D6).** Issue-stage EBREAK
  registration; delete decode EBREAK special-casing + backpressure deferral; boundary-cycle
  issue inhibit; first-latch-wins + priority ordering. Tests: wrong-path EBREAK in a
  multi-cycle branch shadow (the reproduced `precious-tumbling-melody` scenario, at 1–8
  warps); EBREAK behind a JALR; boundary-cycle no-post-trigger-commit; same-tick
  EBREAK-vs-divergence priority. **Validation payoff: remove the kernel-side ret-shadow
  workaround from `tests/gpt2_prefill_cc/smoke_*.c` and watch the smoke test stay green.**
- **Phase 2 — fault-site unification (D3, D4, D5, D7).** OOB→cause 0x7 with
  check-before-commit; timing-mode 0x2; functional-backend per-instruction precision; JALR
  hoist. Tests: OOB load/store/fetch panic diagnostics in both backends; illegal-instr
  parity; a functional-vs-timing **parity harness** (same ELF → assert equal
  (halts?, warp, pc, cause)) seeded with one program per cause code.
- **Phase 3 — host surface + coverage closure (D8, D9 + audit gaps).** Exit-code taxonomy,
  timing-path PANIC line, drain-timeout stat/diagnostic + a test that genuinely forces the
  32-cycle expiry, EBREAK-under-decode-backpressure test (or its deletion note under
  Option B), multi-warp simultaneous-fault arbitration test, ECALL-with-outstanding-stores
  DONE-visibility test.

Suggested execution: multi-agent workflow per phase (implement → validate → test-author),
since Phases 1–2 are behavior-*changing* with adversarial-testable contracts; Phase 0 is
direct orchestrator work.

## 6. Test matrix (new coverage, from the audit's ❌ list)

| Scenario | Phase | Backend(s) |
|---|---|---|
| Wrong-path EBREAK in multi-cycle branch shadow (1–8 warps) | 1 | timing |
| EBREAK on speculative JALR fall-through | 1 | timing |
| No architectural commit after fault registration (boundary cycle) | 1 | timing |
| Same-tick divergence-fault vs EBREAK priority; first-latch-wins | 1 | timing |
| gpt2 smoke without ret-shadow workaround | 1 | timing |
| OOB load / store / runaway PC ⇒ cause 0x7, no process abort, partial-store suppression | 2 | both |
| Illegal instruction halts timing run with 0x2 (flip existing gap-lock test) | 2 | timing |
| Functional-only: no post-fault execution of other warps; faulting-warp PC frozen | 2 | functional |
| JALR non-uniform: link register NOT written | 2 | both |
| Per-cause functional-vs-timing parity harness | 2 | both |
| Exit codes 0/2/3/4; PANIC line on timing path | 3 | both |
| Forced drain-timeout (stat + diagnostic) | 3 | timing |
| Multi-warp same-cycle fault ⇒ lowest warp wins | 3 | timing |
| ECALL with outstanding stores ⇒ stores visible at DONE | 3 | timing |

## 7. Decision points for the user

1. **Option A vs Option B for EBREAK** (§4.1). Plan recommends **B** (issue-stage
   registration); it changes spec §4.8's stated detection point and trigger latency.
2. **Cause-code layout for memory faults**: single 0x7 for all OOB, or 0x7 data / 0x8
   instruction-fetch. Plan recommends the split (better host diagnostics, free).
3. **Watchdog default**: keep `--max-cycles` opt-in (recommended) vs. a large default cap.
4. **Exit-code values** {0,2,3,4}: chosen to match `panic_drain_test`'s existing local
   convention; confirm nothing downstream requires plain 0/1.
5. **Scope check**: alignment faults stay *unimplemented* (spec reconciliation only). If
   the user wants the alignment trap implemented, it becomes a Phase 4 following the same
   contract (issue-registered, address-checked before commit, new cause code).

## 8. Documentation obligations (trigger table walk)

- `gpu_architectural_spec.md` — Phase 0 rewrite (§2.1, §4.2, §4.8, §6.5, cause table) plus
  per-phase updates as behavior lands.
- `timing_reference_traces.md` — new panic + termination reference traces (Phase 0).
- `trace_and_perf_counters.md` — drain-timeout stat, any new panic trace events (Phase 3).
- `perf_sim_arch.md` — decode/scheduler/panic-controller responsibility shifts (Phase 1),
  memory fault path (Phase 2), runner exit codes (Phase 3).
- `kernel_cc_programming_model.md` — delete the ret-shadow `gpu_panic()` placement caveat
  once Phase 1 lands (it's a workaround for D1).
- `README.md` / `onboarding.md` — exit-code taxonomy (Phase 3).
- `UNTESTED.md` — should stay empty for this work; every phase ships its tests.
- Timing-naming lint + signal-diagram snapshot must stay green across the D1/D2 wiring
  changes (new backward inhibit wire will need the accessor-naming rules).
