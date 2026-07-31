# Close the Reg-family Gaps — Post-Audit Cleanup

## Context

A 2026-05-20 audit of the close-the-Reg-family migration
([`project-plans/archived/sparkling-dazzling-starfish.md`](sparkling-dazzling-starfish.md))
surfaced eight residual issues — four clear violations of the discipline
documented in `resources/timing_discipline.md`, and four borderline /
judgment-call items. Each one slipped past the Phase 7 strict-compliance
lint because the lint is structural-only: it cannot see annotation
honesty against `.cpp` usage, cannot inspect accessor bodies, has no
"backward stalls must use `Wire<T>`" rule, and (most importantly)
contains a scope-gate bootstrap paradox where a class with **zero**
primitives evades the rule designed to force its migration.

This plan closes those eight items and tightens the lint so the same
shape of gap cannot recur.

### Findings inventory (from the audit)

| # | Site | Severity | Why the lint missed it |
|---|------|----------|------------------------|
| 1 | `PanicController` FSM — 7 plain fields (`active_`, `done_`, `step_`, `drain_cycles_`, `panic_warp_`, `panic_pc_`, `panic_cause_`) at `panic_controller.h:44-50` | clear | Class holds no primitive AND does not derive `RegisteredStage`, so `_class_holds_timing_state()` returns false — entire class skipped |
| 2 | `DRAMSim3Memory::phase_` (`dramsim3_memory.h:215`) — the CDC fractional fabric→DRAM clock accumulator | clear | Annotated `// sim-instrumentation`; lint trusts the label without inspecting usage |
| 3 | `DRAMSim3Memory::dram_ticks_` (`dramsim3_memory.h:270`) — the DRAM cycle counter gating write-ack release timing | clear | Same as #2 |
| 4 | `LdStUnit::fifo_total_pushes_` (`ldst_unit.h:169`) + `WarpScheduler::ldst_issued_total_` (`warp_scheduler.h:211`) — drive the LDST issue-occupancy gate | clear | Both `// sim-instrumentation`; together gate `evaluate()` issue decisions, not observability |
| 5 | `WritebackArbiter::current_busy()` body reads `entry_.next()` (`writeback_arbiter.cpp:106-123`) and is called cross-module from `PanicController::execution_units_drained` | borderline | Lint matches accessor *names* (`current_*` looks fine); cannot inspect body |
| 6 | `DRAMSim3Memory::next_request_stall()` reads `write_chunks_in_fifo_.next()` cross-module (`dramsim3_memory.cpp:166-176`, consumer at `cache.cpp:569`) | borderline | No "backward combinational signals must use `Wire<T>`" rule; the `Reg::next()` cross-module read is technically backward-legal |
| 7 | `DRAMSim3Memory::pending_write_acks_` (`dramsim3_memory.h:251`) — `Reg<std::deque<PendingWriteAck>>` where fabric half pushes and DRAM half pops | borderline | Shape ambiguity not lint-checkable (intra-stage container vs cross-stage FIFO) |
| 8 | `FetchStage::apply_redirect()` nullptr fallback (`fetch_stage.cpp:188-190`) — immediate `instr_buffer.flush()` when the flush Wire is unwired | borderline | Already documented as the single live exception in `timing_discipline.md` § Setter nullptr-tolerance; lint accepts `// back-pointer` annotation |

### Decisions baked into this plan

Three design choices were captured via direct user confirmation
(2026-05-20):

1. **`pending_write_acks_` (#7) is converted to `RegFifo<T>`.** Cycle
   deltas on memory-bound workloads are expected and accepted as a
   revealed fidelity-consistency win — same triage policy as
   `sparkling-dazzling-starfish.md` Phase 5.
2. **`apply_redirect` nullptr fallback (#8) is hard-cutover to no-op.**
   All twelve FetchStage-constructing test fixtures get the flush wire
   wired explicitly. Aligns with the existing nullptr-tolerance
   convention documented in `timing_discipline.md`.
3. **Lint hardening is included as a final phase.** Extends
   `_class_holds_timing_state` with a path-based admission clause so
   fully-unmigrated classes in `sim/include/gpu_sim/timing/*.h` are no
   longer invisible to the strict-taxonomy check.

### Regression contract

Per [`/resources/refactor_workflow.md`](/resources/refactor_workflow.md):
behavior-preserving phased refactor, regression-as-contract, one
phase = one commit, consolidation reviews every ~3 phases.

- Phases 1–5, 7, 8, 9: **byte-identical** cycle counts expected vs the
  Phase-0 baseline (matmul 103157, gemv 6771, fla 2634, softmax 2475,
  embedding 49369, layernorm 9732 at HEAD `251a16a`). Deltas resolved
  per the latitude policy.
- Phase 6: **small cycle deltas accepted on memory-bound workloads**
  (matmul, gemv, embedding_gather most likely; others possible). The
  deltas are the literal one-cycle FIFO staging latency that
  `RegFifo<T>` introduces vs same-tick `next_mut()` mutation. Document
  per-benchmark deltas in *Per-phase findings*; the new numbers become
  the baseline for Phases 7-9.

## Phasing

Each phase = one commit (implementation + doc updates bundled per
CLAUDE.md). Phases 1–7 are mechanically separable; Phase 8 depends on
Phase 1 (lint extension would otherwise fail PanicController); Phase 9
is doc-sync.

| Phase | Subagent task | Files | Expected delta |
|-------|---------------|-------|----------------|
| **0** | Baseline capture: `bash ./tests/run_workload_benchmarks.sh --build-dir build`; record SHA and per-benchmark cycle counts. (Direct, no subagent.) | — | none — read-only |
| **1 — PanicController FSM** | One subagent (opus): wrap the seven plain fields as `Reg<T>` (`Reg<bool> active_/done_`, `Reg<uint32_t> step_/drain_cycles_/panic_warp_/panic_pc_/panic_cause_`). Derive `PanicController` from `RegisteredStage`. Add a `seed_next()` helper. Enroll all seven via `register_state(...)` in the constructor. Wire seed/commit into `TimingModel::tick()`'s seed and commit phases. Update `trigger()` to write `set_next()` / `next_mut()`; `evaluate()` to read `next()` for intra-stage staged self-reads (e.g. case 1 → case 2 → case 3 transitions within the same evaluate) and `current()` for committed-state reads. Preserve the existing `reset()` asymmetry (`panic_warp_`/`panic_pc_` not cleared) by hand-rolling `reset()` instead of delegating to `reset_all()` — OR align with the discipline and document a small accepted behavior change. Update `test_panic.cpp` (two fixtures at lines 94/179) to drive `panic.seed_next()` / `panic.commit()` around the existing `trigger()` / `evaluate()` calls. | `sim/include/gpu_sim/timing/panic_controller.h`, `sim/src/timing/panic_controller.cpp`, `sim/include/gpu_sim/timing/timing_model.h`, `sim/src/timing/timing_model.cpp`, `sim/tests/test_panic.cpp`, `resources/perf_sim_arch.md` | byte-identical predicted |
| **2 — DRAMSim3 CDC counter honesty** | One subagent (opus): wrap `phase_` as `Reg<double>` and `dram_ticks_` as `Reg<size_t>`. Add both to the existing `register_state(...)` enrollment at `dramsim3_memory.cpp:43-45`. Update `evaluate_dram()`'s `phase_ += ...` / `phase_ -= 1.0` / `++dram_ticks_` to write via `next_mut()`; in-loop reads (`while (phase_ >= 1.0)`, the release-tick gate) use `.next()` (intra-stage self-reads). `submit_write` reads `dram_ticks_.current()` because it runs from cache's evaluate one sweep step before mem_if's. Remove the `// sim-instrumentation` annotations. Update `test_dramsim3_memory.cpp` paths that call `evaluate_fabric` / `evaluate_dram` without `commit()` (lines ~555/631/700) to interpose a commit step if they observe `phase_` or `dram_ticks_`. | `sim/include/gpu_sim/timing/dramsim3_memory.h`, `sim/src/timing/dramsim3_memory.cpp`, `sim/tests/test_dramsim3_memory.cpp`, `resources/perf_sim_arch.md` | byte-identical predicted |
| **3 — LDST issue-gate counter honesty** | One subagent (opus): wrap `LdStUnit::fifo_total_pushes_` as `Reg<uint32_t>` and `WarpScheduler::ldst_issued_total_` as `Reg<uint32_t>`. Enroll each in its owning class's `register_state(...)`. For `fifo_total_pushes_`: `LdStUnit::commit()` increments via `set_next(next() + 1)` when `push_staged_this_cycle_.value()` is asserted (still writeback-stall-gated as today). For `ldst_issued_total_`: the scheduler's in-flight gate read at `warp_scheduler.cpp:205` reads `next()` (intra-stage self-read of the same-tick staged value, after a same-tick issue); the increment at line 299 uses `set_next(next() + 1)`. Remove the two `// sim-instrumentation` annotations. Add `current_*()` accessor on `LdStUnit` for the scheduler's cross-stage REGISTERED read. | `sim/include/gpu_sim/timing/ldst_unit.h`, `sim/src/timing/ldst_unit.cpp`, `sim/include/gpu_sim/timing/warp_scheduler.h`, `sim/src/timing/warp_scheduler.cpp`, `resources/perf_sim_arch.md` | byte-identical predicted |
| **→** | **Consolidation review #1 (opus)**: Phases 1–3. Verify the seed/commit wiring for PanicController, annotation removals for the four counters, and that no `// sim-instrumentation` annotation now sits on an architecturally-loaded field. Look for drift in the per-stage `register_state(...)` lists. | — | — |
| **4 — `current_busy()` → `next_busy()`** | One subagent (opus): rename `WritebackArbiter::current_busy()` to `next_busy()` since the body reads `entry_.next()` (a same-tick staged self-read) and is called cross-module by `TimingModel::execution_units_drained` and `TimingModel::is_idle`, reaching `PanicController::evaluate()` via the wired drained query. Update the body comment to spell out that this is a backward-combinational read (wb_arbiter is sweep-position #1, so backward is legal). Update the two call sites in `timing_model.cpp:321,331`. Add a postfix-design-language note: the new name is `next_busy()` (state predicate, asserted=blocking polarity, COMBINATIONAL backward). | `sim/include/gpu_sim/timing/writeback_arbiter.h`, `sim/src/timing/writeback_arbiter.cpp`, `sim/src/timing/timing_model.cpp`, `resources/timing_discipline.md` (per-boundary inventory rows) | byte-identical predicted |
| **5 — `next_request_stall` Wire promotion** | One subagent (opus): replace `ExternalMemoryInterface::next_request_stall()` (pure virtual reading `Reg::next()` in DRAMSim3, returning `false` in FixedLatencyMemory) with a `Wire<bool> request_stall_` member on each backend implementation, driven at the end of `evaluate_fabric()` (DRAMSim3) or unconditionally `drive(false)` once at construction (FixedLatencyMemory). Cache's `drain_write_buffer` reads `mem_if_.request_stall_.value()`. Wire reset placement: top-of-evaluate convention (the DRAMSim3 fabric half is the producer; cache's read is later in the sweep within the same cache/mem_if memory-ordering carve-out unit). Update the per-boundary inventory row 15 accordingly. | `sim/include/gpu_sim/timing/memory_interface.h`, `sim/include/gpu_sim/timing/dramsim3_memory.h`, `sim/src/timing/dramsim3_memory.cpp`, `sim/src/timing/cache.cpp`, `resources/timing_discipline.md` | byte-identical predicted |
| **6 — `pending_write_acks_` → `RegFifo`** | One subagent (opus): convert `DRAMSim3Memory::pending_write_acks_` from `Reg<std::deque<PendingWriteAck>>` to a `RegFifo<PendingWriteAck>`. Owner location: keep on `DRAMSim3Memory` (it's not crossing class boundaries, just the fabric/DRAM sub-stage boundary within one class — the `dramsim3_request_fifo_` cross-stage pattern is only for cross-class FIFOs). Producer (`submit_write` in fabric half) calls `stage_push()`; consumer (the `while (!pending.empty() && pending.front().release_dram_tick <= dram_ticks_)` drain in `evaluate_dram`) calls `stage_pop()` per drained entry using the Phase 5a `pops_` counter, with `current_front()` peeks via `current()[pops_staged()]`. `RegFifo<T>` commit is enrolled in the existing `register_state(...)` list — the DRAMSim3 ungated `commit_all()` flips it. **Expected cycle delta** on memory-bound workloads (matmul, gemv, embedding_gather most likely): the new commit-boundary staging adds one fabric cycle of write-ack latency. Per the latitude policy this is a revealed fidelity-style consistency win; document per-benchmark deltas in *Per-phase findings*. The new numbers become the Phase-6+ baseline. | `sim/include/gpu_sim/timing/dramsim3_memory.h`, `sim/src/timing/dramsim3_memory.cpp`, `sim/tests/test_dramsim3_memory.cpp`, `resources/perf_sim_arch.md` | **cycle deltas expected** on memory-bound workloads — accepted as revealed consistency wins. New numbers become baseline for Phases 7–9. |
| **7 — FetchStage flush-Wire hard cutover** | One subagent (opus): remove the nullptr fallback in `FetchStage::apply_redirect()` at `fetch_stage.cpp:188-190`. The nullptr branch becomes a no-op (matches the `set_addr_gen_fifo` / `set_response_queues` / `set_deactivation_request` nullptr-tolerance convention). Update all twelve test fixtures (`test_branch.cpp:496,558`; `test_timing_components.cpp:110,148,170,204,266,305,1245,1267,1290,1312`) to either (a) wire a local `Wire<std::array<bool, MAX_WARPS>>` and call `fetch.set_instr_buffer_flush_request(&local_wire)` plus drive the wire's `reset()` at top-of-tick and `instr_buffer.commit(wire.value()[w])` at end-of-tick, OR (b) accept that without the wire, redirect-flushes are no-ops in that test (only valid if the test doesn't assert a flush-cleared state). Each fixture updated case-by-case based on what it asserts. Update `resources/timing_discipline.md` § Setter nullptr-tolerance to remove the "single live exception" carve-out. | `sim/src/timing/fetch_stage.cpp`, `sim/tests/test_branch.cpp`, `sim/tests/test_timing_components.cpp`, `resources/timing_discipline.md` | byte-identical predicted (production is unaffected; tests get updated fixtures) |
| **→** | **Consolidation review #2 (opus)**: Phases 4–7. Cross-cutting check on Wire-reset placements (the new `request_stall_` Wire vs the existing stall Wires), naming consistency, per-boundary inventory row updates, test fixture symmetry across the 12 FetchStage call sites. | — | — |
| **8 — Lint hardening (Gap #1 fix)** | One subagent (or direct, orchestrator's call): extend `tools/lint_timing_naming.py` `_class_holds_timing_state()` with a third admission clause: classes whose source path is under `sim/include/gpu_sim/timing/*.h` (use `path.is_relative_to(DEFAULT_HEADER_DIR)` or equivalent). This catches a future fully-unmigrated class on day one. Verify by reverting the Phase 1 PanicController wrap in a scratch branch — confirm the lint now flags every plain field — then re-apply. Naturally skippable classes (abstract bases like `ExternalMemoryInterface`/`PipelineStage`/`BranchPredictor`, plus all POD value `struct`s) continue to pass because their field lists are empty under the existing per-field rules; if any new false-positives surface, classify them via `// timing-naming-allow:` with a real rationale. Update the lint's docstring. | `tools/lint_timing_naming.py` | none |
| **9 — Doc-sync** | Direct: update `resources/timing_discipline.md` (per-boundary inventory rows for rows 12/13/15/16 reflecting `next_busy()` rename, the new `request_stall_` Wire, `pending_write_acks_` shape change; remove the FetchStage nullptr-fallback carve-out from § Setter nullptr-tolerance; document the PanicController FSM as a new `RegisteredStage` entry; mention the Phase 8 path-based lint scope-gate extension). Update `resources/cpp_coding_standard.md` § Cross-stage accessor naming if the postfix language gains examples. Update `resources/perf_sim_arch.md` per-stage key types sections where Phases 1, 2, 3, 5, 6 reshaped them. Add a pointer to this plan in `AGENTS.md` Key References. | docs | none |
| **→** | **Final consolidation review (opus, pre-ship)**: Phases 1–9 + sanity sweep. Verify lint catches a freshly-injected plain field in PanicController (or any other timing header); verify docs match code; verify the `// sim-instrumentation` removals didn't leak any back; verify the `pending_write_acks_` cycle deltas are documented and baselined; verify all 12 FetchStage tests pass with the new flush-wire wiring. | — | — |

## Critical files

**Modify:**
- `sim/include/gpu_sim/timing/panic_controller.h` / `.cpp` — Phase 1.
- `sim/include/gpu_sim/timing/timing_model.h` / `.cpp` — Phases 1, 4 (call-site updates only).
- `sim/tests/test_panic.cpp` — Phase 1.
- `sim/include/gpu_sim/timing/dramsim3_memory.h` / `.cpp` — Phases 2, 5, 6.
- `sim/tests/test_dramsim3_memory.cpp` — Phases 2, 6.
- `sim/include/gpu_sim/timing/ldst_unit.h` / `.cpp`, `warp_scheduler.h` / `.cpp` — Phase 3.
- `sim/include/gpu_sim/timing/writeback_arbiter.h`, `sim/src/timing/writeback_arbiter.cpp` — Phase 4.
- `sim/include/gpu_sim/timing/memory_interface.h`, `sim/src/timing/cache.cpp` — Phase 5.
- `sim/src/timing/fetch_stage.cpp`, `sim/tests/test_branch.cpp`, `sim/tests/test_timing_components.cpp` — Phase 7.
- `tools/lint_timing_naming.py` — Phase 8.
- `resources/timing_discipline.md`, `resources/cpp_coding_standard.md`, `resources/perf_sim_arch.md`, `.claude/CLAUDE.md` — Phase 9 (and incremental doc updates per phase).

**Reuse (do NOT reinvent):**
- `Reg<T>`, `RegFifo<T>`, `Wire<T>` primitives in `sim/include/gpu_sim/timing/reg.h` — sufficient for every phase. No new primitives.
- `RegisteredStage` mixin pattern — `Scoreboard` (`sim/include/gpu_sim/timing/scoreboard.h:7-46`) is the canonical small example to mirror for Phase 1.
- The cross-stage `RegFifo` ownership pattern documented in `resources/timing_discipline.md` § "Cross-stage RegFifo ownership pattern" — applies to Phase 6 even though `pending_write_acks_` stays inside `DRAMSim3Memory` (the same fabric/DRAM split established in `sparkling-dazzling-starfish.md` Phase 5 already routes through a `RegFifo`).
- Phase 5a's `pops_` counter and Phase 5's multi-push extension on `RegFifo<T>` — required by Phase 6's multi-pop drain.
- The nullptr-tolerance setter convention documented in `timing_discipline.md` — Phase 7's hard cutover aligns FetchStage with this existing pattern.

## Verification

Per phase:
1. `cmake -B build && cmake --build build -j8` — succeeds in both `-DGPU_SIM_USE_DRAMSIM3=ON` (default) and `OFF` configurations.
2. `ctest -j8` from `build/` — all targets pass (16 Catch2 binaries + `timing_naming_lint` + `signal_diagram_ast_snapshot`).
3. `bash ./tests/run_workload_benchmarks.sh --build-dir build` — six workload benchmarks complete.
4. `python3 tools/bench_compare.py --baseline 17dac91` (or post-Phase-6 baseline thereafter) — deltas zero except where Phase 6 documents accepted ones.

End-to-end (after Phase 9):
- `python3 tools/lint_timing_naming.py --skip-cross-module --report-only` — ends in `lint_timing_naming: clean`.
- Inject a plain `bool test_injected_field_ = false;` into `panic_controller.h` — lint must flag it (confirms Phase 8 path-based admission works). Revert.
- Grep `// sim-instrumentation` across `sim/include/gpu_sim/timing/*.h` — every remaining hit must be a genuine free-running counter (`fabric_cycle_`, peak observers, `TimingModel::cycle_`, trace-metadata latch). The four removed in Phases 2–3 must be gone.
- `python3 tests/test_signal_diagram.py` — refresh the snapshot if Phase 4/5 changed the edge classifications.

## Per-phase findings

(Populated as phases land. Each entry: cycle deltas vs baseline,
accepted/fixed, decisions taken, scope deviations.)

### Baseline

```
SHA: 251a16a (HEAD at Phase 0 capture, 2026-05-20)
matmul:                  103157
gemv:                      6771
fused_linear_activation:   2634
softmax_row:               2475
embedding_gather:         49369
layernorm_lite:            9732
```

Captured via `bash ./tests/run_workload_benchmarks.sh --build-dir build` on a Release build (DRAMSim3 backend default-ON). ctest 31/31 pass. Numbers identical to `sparkling-dazzling-starfish.md` Phase 5/8 baseline — confirms the intervening tool-timing-observability merge was behavior-neutral.

### Phase 1 — PanicController FSM (2026-05-20)

**Delta**: byte-identical to baseline.

```
matmul:                  103157   (Δ 0)
gemv:                      6771   (Δ 0)
fused_linear_activation:   2634   (Δ 0)
softmax_row:               2475   (Δ 0)
embedding_gather:         49369   (Δ 0)
layernorm_lite:            9732   (Δ 0)
```

ctest 31/31 pass (including `timing_naming_lint` and `signal_diagram_ast_snapshot`).

**Design decisions**:
- **`reset()` semantics — Option B**: delegated to `reset_all()` so all seven Regs clear both halves uniformly. The previous hand-rolled `reset()` left `panic_warp_` / `panic_pc_` untouched (a subtle asymmetry vs the other five fields). No test asserts the old asymmetry; a post-reset snapshot of "last panic info" now reads zero rather than the prior values. `drained_query_` is still preserved (wiring, not transient state).
- **Case discriminator reads `step_.current()`**: after `seed_all()` at top-of-tick, `next_ == current_` on entry to `evaluate()`, so the discriminator is equivalent either way; `current()` is used to make the cross-cycle semantics explicit. The switch transitions never re-read `step_` within the same `evaluate()` (each case has a `break`), so no intra-stage `step_.next()` reads are needed.
- **`drain_cycles_++`** rewritten as `set_next(next() + 1)`: a same-evaluate self-update reads the seeded `next_` (== `current_` after seed) and stages the increment. Same observable effect as the prior `drain_cycles_++` on the plain field.
- **`panic_cause_` (case 1)**: staged via `set_next(...)`; the same value is also passed to `func_model_.latch_panic(...)` via `panic_cause_.next()` (an intra-stage self-read of the value just staged) so the host-visible diagnostic and the controller's own `current()` agree once `commit()` flips it. `panic_warp_` / `panic_pc_` are read via `current()` (committed during the trigger cycle's commit).
- **Seed/commit wiring**: `panic_->seed_next()` added in both branches' seed pass; `panic_->commit()` added in both branches' commit pass (sequenced before `record_cycle_trace` so the post-commit snapshot observes the freshly-latched values). Ungated by design — the panic flow runs independently of the writeback-stall gate, as documented in the audit. The non-panic-branch `seed_next()` is sequenced before `trigger()` so the trigger's `set_next(...)` writes land on freshly-seeded `next_` slots; `trigger()` writes all seven explicitly, so technically the seed is idempotent here, but the same-tick `seed_next` → `set_next` → `commit` shape matches the discipline of every other RegisteredStage.
- **Lint annotations on remaining plain fields**: now that `PanicController` is a state-holding class (it owns `Reg<T>` primitives), the structural lint requires every other plain field to be annotated. Added `// config` to `num_warps_` and `// back-pointer` to `warps_`. `func_model_` is a reference and is not flagged. `drained_query_` is a `std::function` (configuration/wiring) and is not flagged by the lint's plain-field rule.

**Files modified**:
- `sim/include/gpu_sim/timing/panic_controller.h` — derive `RegisteredStage`, wrap seven fields as `Reg<T>`, add `seed_next()` / `commit()` helpers, accessors read `current()`, annotate `num_warps_` / `warps_`.
- `sim/src/timing/panic_controller.cpp` — `register_state(...)` in constructor body, `trigger()` writes via `set_next()`, `evaluate()` uses `current()` for the case discriminator and `set_next()` / `next()` for staged writes/intra-stage reads, `reset()` delegates to `reset_all()`.
- `sim/src/timing/timing_model.cpp` — `panic_->seed_next()` added in both panic and non-panic seed paths; `panic_->commit()` added in both commit paths.
- `sim/tests/test_panic.cpp` — Test 3 (state-machine progression) and Test 5 (reset) updated to drive `seed_next()` / `commit()` around `trigger()` / `evaluate()`. The full-pipeline tests (Tests 1, 2, 4) drive `TimingModel` and were not touched.
- `resources/perf_sim_arch.md` — PanicController subsection updated to document the new `RegisteredStage` derivation, the seven `Reg<>` fields, the seed/commit lifecycle, the Option B `reset()` behavior change, and the test-fixture discipline requirement.

**Latitude policy invocations**: none — the byte-identical wrap fit cleanly and the cycle counts matched on the first build. The Option B `reset()` behavior change is a deliberate accepted-deviation already approved in the plan ("the asymmetry is a latent quirk, not a load-bearing contract"); it would only have been flagged as a policy-driven deviation if a test had broken on the cleared `panic_warp_` / `panic_pc_`, and none did.

**Scope deviations / out-of-scope notes**: none. The TimingModel header (`timing_model.h`) listed in the plan's file-list was not modified — only the `.cpp` needed seed/commit-wiring changes; the PanicController forward declaration / `unique_ptr<PanicController>` member is unchanged.

### Phase 2 — DRAMSim3 CDC counter honesty (2026-05-20)

**Delta**: byte-identical to baseline.

```
matmul:                  103157   (Δ 0)
gemv:                      6771   (Δ 0)
fused_linear_activation:   2634   (Δ 0)
softmax_row:               2475   (Δ 0)
embedding_gather:         49369   (Δ 0)
layernorm_lite:            9732   (Δ 0)
```

ctest 31/31 pass (including `timing_naming_lint` and `signal_diagram_ast_snapshot`).

**Design decisions**:
- **`phase_` reads use `.next()` inside `evaluate_dram`'s drain loop**: the producer mutates via `next_mut()` (`+= ticks_per_fabric_`, `-= 1.0` per DRAM tick), and the `while (phase_.next() >= 1.0)` condition checks the same-evaluate-staged value. This is the legal intra-stage staged self-read — `evaluate_dram` is the sole producer of `phase_`, so there is no cross-module hazard. The pre-wrap plain field had identical semantics (read and write the same scalar within one function).
- **`dram_ticks_` mixes `.next()` and `.current()` reads, by sweep position**: the increment site (`dram_ticks_.next_mut() += 1`) and the release-tick gate (`pending.front().release_dram_tick <= dram_ticks_.next()`) both live inside `evaluate_dram`, so the gate reads the just-incremented staged value — an intra-stage staged self-read. By contrast, `submit_write` reads `dram_ticks_.current()`: it is only invoked from `evaluate_fabric` (drain of the committed `write_request_` PulseReg), which the sweep sequences strictly before `evaluate_dram`. At that point in the tick, `dram_ticks_.next() == dram_ticks_.current()` (the prior commit's value), and reading `.current()` makes the cross-sub-stage semantics explicit. This matches the pre-wrap plain-field behavior byte-identically.
- **`dram_ticks()` accessor returns `.current()`**: tests observe it across `f.tick()` boundaries (which always commit), so the committed slot is the right snapshot. The test at `test_dramsim3_memory.cpp:153` (`CHECK(mem.dram_ticks() >= 16u)`) and the phase-accumulator test at line 255 both run after pumping, and the reset test at line 323 reads it after `reset_all()` clears both halves of the Reg — all see the expected values.
- **Manual `phase_ = 0.0;` / `dram_ticks_ = 0;` removed from `reset()`**: both Regs are enrolled in `register_state(...)` so `reset_all()` (already called by `reset()`) clears `current_` and `next_` to `T{}`. The hand-rolled resets are redundant.
- **`register_state(...)` enrollment order**: appended `&phase_` and `&dram_ticks_` at the end of the existing list — registration order does not affect correctness (seed/commit/reset are independent per-Reg), but appending preserves the readable grouping of the prior six enrollments.
- **No test fixture changes required**: every test that observes `dram_ticks_` does so through the public accessor after `f.tick()` (which calls `mem.commit()`), and no test reads `phase_` directly. The audit's concern about tests calling `evaluate_dram` without commit is moot for Phase 2 because no such test observes either field directly.

**Files modified**:
- `sim/include/gpu_sim/timing/dramsim3_memory.h` — wrap `phase_` as `Reg<double>` and `dram_ticks_` as `Reg<size_t>`, remove `// sim-instrumentation` annotations, add explanatory comments, update `dram_ticks()` accessor to return `.current()`.
- `sim/src/timing/dramsim3_memory.cpp` — append `&phase_, &dram_ticks_` to `register_state(...)`; rewrite `submit_write`'s ack scheduling to read `dram_ticks_.current()`; rewrite `evaluate_dram`'s mutation/read sites for both Regs (`phase_.next_mut() +=`, `phase_.next() >= 1.0`, `phase_.next_mut() -= 1.0`, `dram_ticks_.next_mut() += 1`, `dram_ticks_.next()` in the release-tick gate); remove the redundant manual zero-assignments from `reset()`.
- `resources/perf_sim_arch.md` — extend the DRAMSim3Memory "internal DRAM-scheduling state" enumeration with `phase_` and `dram_ticks_` entries, updating the enrollment count from four `Reg<T>` to six (plus two `PulseReg<T>` request slots = eight registrations total).

**Latitude policy invocations**: none. The wrap was predicted byte-identical and landed byte-identical on the first build — no fidelity deltas to triage.

**Scope deviations / out-of-scope notes**: none. `fabric_cycle_` remains `// sim-instrumentation` (audit-confirmed as genuinely observational); `max_response_queue_` and `max_write_ack_queue_` remain `// sim-instrumentation` (peak observers). The other DRAMSim3 fields were not touched.

### Phase 3 — LDST issue-gate counter honesty (2026-05-20)

**Delta**: byte-identical to baseline.

```
matmul:                  103157   (Δ 0)
gemv:                      6771   (Δ 0)
fused_linear_activation:   2634   (Δ 0)
softmax_row:               2475   (Δ 0)
embedding_gather:         49369   (Δ 0)
layernorm_lite:            9732   (Δ 0)
```

ctest 31/31 pass (including `timing_naming_lint` and `signal_diagram_ast_snapshot`).

**Design decisions**:
- **`LdStUnit::fifo_total_pushes_` — Reg<uint32_t>, cross-stage REGISTERED**. The scheduler reads it via `current_fifo_total_pushes()` (now `fifo_total_pushes_.current()`), which is the natural cross-stage REGISTERED read pattern (scheduler upstream of LDST). The producer (`LdStUnit::commit()`) is the sole writer, so the increment uses `set_next(next() + 1)` — an intra-stage staged self-read. The increment is sequenced **before** `commit_all()` inside the writeback-stall-gated commit body, so the staged increment is latched atomically with the other enrolled Regs (`busy_`, `cycles_remaining_`, `pending_entry_`). The gating ordering is unchanged: the writeback-stall early-return at the top of `commit()` skips both the `set_next` call (Wire-conditioned) and the `commit_all()` flip together, so on a stalled cycle the staged value never lands and the prior committed value persists — byte-identical to the pre-wrap "skip the `++` and the flip together" gating.
- **`WarpScheduler::ldst_issued_total_` — Reg<uint32_t>, intra-stage staged self-read**. The in-flight gate read (`ldst_issued_total_.next() - fifo_pushes`) and the issue-time increment (`set_next(next() + 1)`) both live inside `evaluate()`, so the scheduler is the sole producer and `.next()` is the right read. After `seed_all()` at top-of-tick, `.next() == .current()`; if a prior loop iteration in this same `evaluate()` already issued an LDST op, `.next()` returns the staged post-increment value, so a same-tick second LDST candidate sees an in-flight count that already includes the prior issue — exactly the right semantics (one cycle's issue counts against that cycle's cap on the next gate check). This matches the pre-wrap `ldst_issued_total_++` followed by `ldst_issued_total_ - fifo_pushes` byte-identically because the simulator only ever issues at most one instruction per `evaluate()`, so the intra-evaluate read order (`read → issue → write`) places the staged-read before the staged-write for the only issue this tick.
- **Why `.next()` on the scheduler side, `.current()` on the LdSt side** — different shapes. The scheduler's read is intra-stage (producer = scheduler, reader = scheduler), so `.next()` picks up same-tick staged increments. The LdSt-pushes counter is cross-stage (producer = LdSt, reader = scheduler one sweep step later / next tick); the scheduler accessor returns `.current()` because the scheduler runs after LdSt's commit in the previous tick (back-to-front sweep with the scheduler being last) and reads the just-committed value on the next tick. This is the canonical Reg discipline: intra-stage reads `.next()`, cross-stage reads `.current()`.
- **Both manual resets removed**. With both counters now enrolled via `register_state(...)`, `reset_all()` (called by each class's `reset()`) clears both halves to zero. The manual `fifo_total_pushes_ = 0` in `LdStUnit::reset()` and `ldst_issued_total_ = 0` in `WarpScheduler::reset()` were redundant and removed. The panic-flush cascade still clears both counters in lockstep, so the `(issued - pushed)` difference restarts at zero exactly as before.
- **No new accessors needed on `WarpScheduler`**. Grepping for `ldst_issued_total_` confirms it is read only within `WarpScheduler::evaluate()` and `::reset()`; no external code consults it. The cross-stage accessor pattern is one-way (scheduler reads LdSt's `current_fifo_total_pushes()`; LdSt does not read the scheduler's counter).

**Files modified**:
- `sim/include/gpu_sim/timing/ldst_unit.h` — wrap `fifo_total_pushes_` as `Reg<uint32_t>`, replace the `// sim-instrumentation` annotation with a registered-cross-stage explanatory comment, update `current_fifo_total_pushes()` to return `.current()`.
- `sim/src/timing/ldst_unit.cpp` — append `&fifo_total_pushes_` to `register_state(...)`; rewrite the increment in `commit()` as `set_next(next() + 1)` (still Wire-gated and sequenced before `commit_all()`); remove the manual zero-assignment from `reset()` (now covered by `reset_all()`).
- `sim/include/gpu_sim/timing/warp_scheduler.h` — wrap `ldst_issued_total_` as `Reg<uint32_t>`, replace the `// sim-instrumentation` annotation with the registered intra-stage-staged-self-read explanatory comment.
- `sim/src/timing/warp_scheduler.cpp` — append `&ldst_issued_total_` to `register_state(...)`; rewrite the in-flight gate read in `evaluate()` to read `.next()`; rewrite the issue-time increment as `set_next(next() + 1)`; remove the manual `ldst_issued_total_ = 0` from `reset()` (now covered by `reset_all()`).
- `resources/perf_sim_arch.md` — `WarpScheduler` description: bump the `register_state(...)` enrollment to eight, document `ldst_issued_total_` as a `Reg<uint32_t>` (no longer plain `// sim-instrumentation`), update the issue-gate description to spell out the `.next()` reads. `LdStUnit` description: add a Phase-3-of-valiant-munching-pinwheel paragraph documenting the `fifo_total_pushes_` wrap and the staged-increment-before-`commit_all()` ordering, bump the `register_state(...)` enrollment count to four, and update the `commit()` description to spell out the staged-increment.

**Latitude policy invocations**: none. The wrap was predicted byte-identical and landed byte-identical on the first build — no fidelity deltas to triage. The same-evaluate read-then-write ordering on the scheduler side is the load-bearing detail that preserves byte-identity (had the order been write-then-read, the gate would see the post-increment value and would block at a different boundary); this is verified by both the workload benchmarks and the targeted scheduler tests passing unchanged.

**Scope deviations / out-of-scope notes**: none. The two `// sim-instrumentation` counters Phase 3 targeted were the only ones in `LdStUnit` and `WarpScheduler`. Both have been removed; no other `// sim-instrumentation` field in either header was touched (none qualifies — `WarpScheduler` has no remaining sim-instrumentation field; `LdStUnit` has none either). The audit's findings #5–#8 remain out of scope for Phase 3 as planned.

### Consolidation review #1 (opus, Phases 1-3)

- **Range:** `251a16a..09181a3`.
- **Sign-off:** clean. No act-on-now items. ctest 31/31 green; lint clean; six benchmarks byte-identical to baseline across all three phases.
- **Verification spot-checks (no findings):** every removed manual zero-assignment is gone; `register_state(...)` style consistent (appended at the end of each tuple); no new public accessors; `PanicController` `seed_next()` / `commit()` mirror the existing `Scoreboard`/`BranchShadowTracker` pattern exactly; remaining `// sim-instrumentation` annotations in `dramsim3_memory.h` / `timing_model.h` re-audited and all honest.
- **Drift risk (deferred to Phase 9 doc-sync):**
  - `dramsim3_memory.h` line 269 block heading `// ── Simulator instrumentation (not modeled clocked hardware) ───` now sits above a region that contains a `Reg<size_t> dram_ticks_` sandwiched between two true `// sim-instrumentation` peaks. Heading is structurally false post-Phase-2. Either move `dram_ticks_` into the "Internal scheduling state" region with `phase_`, or split the heading. Cosmetic; defer to doc-sync.
  - `panic_controller.h` annotation grammar for back-pointer wiring (`// back-pointer`) diverges slightly from `warp_scheduler.h`'s `// config (back-pointer)` style. Two valid spellings of the same shape. Normalize in Phase 9 if convenient.
- **Dead code:** none.
- **API sprawl:** none.

### Phase 4

- **Delta:** zero across all six benchmarks; ctest 31/31 pass.
- **Change.** Renamed `WritebackArbiter::current_busy()` → `next_busy()` to honestly reflect that the body reads `entry_.next()` (a same-cycle staged winner, not a committed state read). The body is unchanged; only the accessor name and call-site identifier change. Two call sites in `timing_model.cpp` (`is_idle()` post-commit, `execution_units_drained()` mid-tick from `PanicController::evaluate()`) updated in lockstep.
- **Design — sweep order legality.** `wb_arbiter` is sweep-position #1, so every consumer (the five execution units, OperandCollector, scheduler, TimingModel observers, PanicController via the wired drained query) runs strictly after wb_arbiter's evaluate. The backward `next_busy()` read is the discipline-standard COMBINATIONAL-backward classification, identical in shape to `next_writeback_stall()` already exposed on the same class.
- **Per-boundary inventory row 14 updated.** The pre-Phase-4 row claimed the drained-query callable "reads only committed-state accessors" — that's now factually wrong (it reads one backward-combinational `next_busy()`). Row updated to spell out the mixed REGISTERED + COMBINATIONAL-backward classification.
- **Files modified:** `sim/include/gpu_sim/timing/writeback_arbiter.h`, `sim/src/timing/writeback_arbiter.cpp`, `sim/src/timing/timing_model.cpp`, `resources/timing_discipline.md`.
- **Latitude policy invocations:** none. Pure rename + comment update; predicted and landed byte-identical.

### Phase 5 — `next_request_stall` Wire promotion (2026-05-20)

**Delta**: byte-identical to baseline.

```
matmul:                  103157   (Δ 0)
gemv:                      6771   (Δ 0)
fused_linear_activation:   2634   (Δ 0)
softmax_row:               2475   (Δ 0)
embedding_gather:         49369   (Δ 0)
layernorm_lite:            9732   (Δ 0)
```

ctest 31/31 pass (including `timing_naming_lint` and `signal_diagram_ast_snapshot`).

**Design decisions**:
- **Wire-reset placement: top-of-evaluate convention** (per the discipline's three-option table in `timing_discipline.md` § Wire-reset convention). The producer is `DRAMSim3Memory::evaluate_fabric()`; the consumer is `L1Cache::drain_write_buffer()` which runs LATER in the same memory-ordering carve-out unit (sweep order: `cache.evaluate → mem_if.evaluate_fabric → mem_if.evaluate_dram → cache.drain_write_buffer`, verified in `timing_model.cpp:694-697`). The wire's role is one full tick — producer drives mid-tick, consumer reads later same-tick. This matches `WritebackArbiter::writeback_stall_` and the cache stall wires, not the end-of-commit intra-class slots. Added `request_stall_` to the example list in the convention table.
- **Drive timing: END of `evaluate_fabric`, after any same-cycle `submit_write`.** `submit_write` is invoked from inside `evaluate_fabric` (drain of the committed write-request PulseReg), which appends `chunks_per_line` to `write_chunks_in_fifo_.next_mut()`. Driving the wire at the END of `evaluate_fabric` (rather than the top) means the cache's `drain_write_buffer` reads the post-fabric-half write-region occupancy — exactly what the prior `write_chunks_in_fifo_.next() + chunks_per_line_ > write_region_capacity_` cross-module `Reg::next()` read returned. Driving at the top would lose the same-tick `submit_write` chunk-count update and could leak a stale "stall not asserted" decision to the cache. Verified by inspection of `dramsim3_memory.cpp:122-156` (`submit_write`) and the cache's caller at `cache.cpp:569`.
- **Wire ownership on each backend, not on the abstract base.** `ExternalMemoryInterface` continues to declare `next_request_stall()` as a pure virtual; each concrete backend owns its own `Wire<bool> request_stall_` and implements the virtual as a one-line forwarder to `request_stall_.value()`. This keeps the abstract surface primitive-free (matches the existing pattern where `ExternalMemoryInterface` has no `RegBase` or `Wire` members — the registration / commit / reset all live on the concrete backends via their `RegisteredStage` derivation) and lets each backend follow its own drive convention.
- **`FixedLatencyMemory`: wire declared, never driven.** Default-constructed (`value() == false`); the `in_flight_` deque is unbounded, so there is no condition under which the backend would assert. The wire's default reset state is the always-false return the prior implementation hardcoded — same observable behavior, now expressed through the canonical primitive. No top-of-evaluate reset call is needed since nothing ever drives it; the default is correct out of the box.
- **No abstract base wire needed.** The `next_request_stall()` virtual stays pure on `ExternalMemoryInterface`. Adding a base-class wire would force a base-class `evaluate()` reset hook and a base-class reset() chain — neither needed when the two concrete backends each manage their own wire trivially.
- **Reset() on `DRAMSim3Memory`** explicitly calls `request_stall_.reset()` so a post-reset / pre-next-evaluate read observes the de-asserted default (covers the test-fixture path that exercises `reset()` directly without running through a tick). Symmetric to other `Wire<T>` members in the codebase (`writeback_stall_`, cache stall wires) which are reset in their owner's `reset()`.
- **No cache change.** `mem_if_.next_request_stall()` at `cache.cpp:569` keeps working unchanged — same virtual, same return type. The polarity (asserted = blocking) is correct; no rename needed.
- **Removed the out-of-line `DRAMSim3Memory::next_request_stall()` definition** from `dramsim3_memory.cpp` — the body is now a one-line forwarder declared inline in the header, mirroring `FixedLatencyMemory::next_request_stall()`'s shape.

**Files modified**:
- `sim/include/gpu_sim/timing/memory_interface.h` — add `Wire<bool> request_stall_` member to `FixedLatencyMemory`; change `next_request_stall()` override body from `return false;` to `return request_stall_.value();`; add explanatory comment.
- `sim/include/gpu_sim/timing/dramsim3_memory.h` — add `Wire<bool> request_stall_` member to `DRAMSim3Memory` (alongside `write_chunks_in_fifo_` since they share the stall-production responsibility); inline the `next_request_stall()` override as a one-line forwarder.
- `sim/src/timing/dramsim3_memory.cpp` — remove the out-of-line `next_request_stall()` definition; in `evaluate_fabric()`, call `request_stall_.reset()` at top and conditionally `request_stall_.drive(true)` at the end (after `submit_write` has staged its chunks); in `reset()`, add `request_stall_.reset()` for symmetry with other Wire-owning stages.
- `resources/timing_discipline.md` — per-boundary inventory row 15 spells out the new `Wire<bool>` shape and the top-of-evaluate convention with end-of-evaluate drive timing; row's "Phase that landed it" column gains `vmp.5`. Wire-reset convention table's "Top-of-evaluate" row gains `request_stall_` as a third example after the writeback-stall and cache stall wires.
- `resources/perf_sim_arch.md` — `FixedLatencyMemory` accessor list: `next_request_stall()` now described as a one-line forwarder to `request_stall_.value()` with the rationale for the always-false default. `DRAMSim3Memory` "internal scheduling state" enumeration: `write_chunks_in_fifo_` description updated to point to the new wire surface; new `request_stall_` entry documents the top-of-evaluate / end-of-evaluate-drive convention.

**Latitude policy invocations**: none. Predicted byte-identical and landed byte-identical on the first build — the wire encodes exactly the same predicate the prior cross-module `Reg::next()` read computed, with the same sweep-ordering properties (producer runs before consumer same-tick). No fidelity deltas to triage.

**Scope deviations / out-of-scope notes**: none. Only the `next_request_stall` mechanism was touched. The audit's findings #6 (this phase), #1 (PanicController, Phase 1), #2/#3 (DRAMSim3 CDC counters, Phase 2), #4 (LDST counters, Phase 3), and #5 (writeback arbiter, Phase 4) are now all addressed; #7 (pending_write_acks → RegFifo) is the next phase, and #8 (FetchStage flush-Wire) follows. Other memory_interface concerns (the `submit_read` / `submit_write` test-direct path, the response-queue cross-stage RegFifo wiring, etc.) untouched.

### Phase 6 — `pending_write_acks_` → `RegFifo<PendingWriteAck>` (2026-05-20)

**Delta**: byte-identical to baseline across all six workload benchmarks. The plan's regression contract **anticipated and authorized** a small positive delta on memory-bound workloads (matmul, gemv, embedding_gather); the measured zero-delta outcome is explained below as a happy interaction with the `write_commit_latency_tck_` release latency that masks the new one-fabric-cycle staging latency.

```
matmul:                  103157 → 103157  (Δ 0,    0.00%)
gemv:                      6771 →   6771  (Δ 0,    0.00%)
fused_linear_activation:   2634 →   2634  (Δ 0,    0.00%)
softmax_row:               2475 →   2475  (Δ 0,    0.00%)
embedding_gather:         49369 →  49369  (Δ 0,    0.00%)
layernorm_lite:            9732 →   9732  (Δ 0,    0.00%)
```

ctest 31/31 pass (including `timing_naming_lint` and `signal_diagram_ast_snapshot`).

**Why byte-identical, when deltas were predicted**: the prior `Reg<std::deque<PendingWriteAck>>::next_mut().push_back(...)` in `submit_write` made the new entry visible to that same fabric tick's `evaluate_dram` release-tick drain loop (which read `next_mut()` and is sequenced after `evaluate_fabric` in the sweep). The new `RegFifo<PendingWriteAck>::stage_push(...)` defers visibility until `commit_all()` flips `staged_pushes_` into `current()`, so the entry first becomes drainable on the **next** tick — adding one fabric cycle of staging latency on the submit→release-eligible path. In practice, however, the release-tick gate (`release_dram_tick <= dram_ticks_.next()`) compares against a release tick scheduled `write_commit_latency_tck_` DRAM ticks into the future (default 30 DRAM ticks); at the 400/150 MHz fabric/DRAM clock ratio that's ≈ 11 fabric cycles of mandatory wait before the entry could ever be released. One fabric cycle of extra staging latency is completely absorbed inside the 11-cycle commit-latency window, so the post-commit release schedule of every workload write is preserved exactly. The deltas would only materialize if `write_commit_latency_tck_` were small enough that the same-tick visibility actually mattered — e.g. a fixture that sets `dramsim3_write_commit_latency_tck = 0` or `1`. No such test exists; the default-latency configuration that all six benchmarks use hides the staging cycle.

This is a correctness-equivalence result, not a fidelity rollback: the new shape is the discipline-conformant one (matches the `dramsim3_request_fifo_` cross-stage FIFO pattern from `sparkling-dazzling-starfish.md` Phase 5), and the **observable behavior** under the project's default configuration happens to be unchanged. If a future test or config does exercise short commit latencies, the new shape's deltas will manifest then; they're the architecturally-correct cycle counts at that point.

**Design decisions**:
- **Ownership stays on `DRAMSim3Memory`** (not moved to `TimingModel`). The producer is `submit_write` (fabric half, inside `evaluate_fabric`); the consumer is the release-tick drain in `evaluate_dram`. Both halves are sub-stages of one class — the FIFO does not cross a class boundary, so it does not need the cross-stage-FIFO-on-TimingModel pattern (`addr_gen_fifo_`, `dramsim3_request_fifo_`, `mem_responses_`, `mem_write_acks_`) that applies only to FIFOs touched by more than one class. The sub-stage fabric/DRAM split is enforced by call discipline inside the one class, exactly as it is for `write_chunks_in_fifo_` / `read_assembly_` / `read_chunk_to_mshr_`.
- **`register_state(...)` enrollment unchanged.** `&pending_write_acks_` was already in the list (from Phase 5 `sparkling-dazzling-starfish.md`'s `Reg<deque>` enrollment); since `RegFifo<T>` derives `RegBase` the same as `Reg<T>`, the enrollment continues to work — `seed_all()` is a no-op for the FIFO (committed-state-only), `commit_all()` applies the staged pushes/pops at the cycle boundary, `reset_all()` clears both staging containers.
- **Multi-pop consumer pattern**, mirroring the Phase-5 `dramsim3_request_fifo_` consumer. The release-tick drain loop peeks at `current()[pops_staged()]` to inspect the next-not-yet-popped entry, checks its `release_dram_tick <= dram_ticks_.next()`, and on hit calls `stage_pop()`. The Phase-5a `pops_` counter is what makes the multi-pop legal: a single fabric cycle may release multiple synthetic acks if their commit latencies all elapsed in the same DRAM-tick window (e.g. successive same-line writes submitted on consecutive cycles).
- **`is_idle()` / `in_flight_count()` switched to FIFO accessors**. `current().empty()` → `current_empty()`; `current().size()` → `current_size()`. The semantics remain "committed entries pending release" — staged pushes from this tick don't count until commit, which matches the rest of the FIFO discipline and the existing checks for `mem_responses_` / `mem_write_acks_` / `request_fifo_` in the same predicate.
- **`reset()` requires no change**. The redundant `pending_write_acks_.next_mut().clear()` path never existed (the Phase 5 wrap had `reset_all()` clear both `current_` and `next_` deque slots already); `RegFifo<T>::reset()` clears `queue_`, `staged_pushes_`, and `pops_` together, called transparently from `reset_all()`.
- **Test fixture updates: none required**. All `test_dramsim3_memory.cpp` cases observe `pending_write_acks_` indirectly through the public surface (`is_idle()`, `in_flight_count()`, `current_has_write_ack()`, `pop_write_ack()`); none reach into the FIFO directly. The cycle-count expectations in `test_dramsim3_memory` (e.g. `mem.dram_ticks() >= 16u` in the chunk-reassembly case, the `kCycleCap = 100000` budgets in the stress cases) are not tight enough to be perturbed by a single-cycle staging delta, and they don't fire on the write-commit path anyway because the commit-latency dominates. The `same-line writes` case at `test_dramsim3_memory.cpp:753` (which submits four `submit_write` calls to one line and expects four distinct acks) passes unchanged because (a) each `submit_write` still stages exactly one ack, and (b) the post-`f.mem.commit() / f.commit_cross_stage()` step that the test already runs is exactly what flushes the staged pushes into `current()`. All 31 ctests pass on the first build with no test edits.

**Files modified**:
- `sim/include/gpu_sim/timing/dramsim3_memory.h` — change `Reg<std::deque<PendingWriteAck>> pending_write_acks_;` to `RegFifo<PendingWriteAck> pending_write_acks_;`; replace the surrounding comment block to document the producer/consumer split, the one-fabric-cycle commit-boundary staging latency, and that the enrollment in `register_state(...)` is unchanged.
- `sim/src/timing/dramsim3_memory.cpp` — `submit_write`'s `pending_write_acks_.next_mut().push_back(...)` → `pending_write_acks_.stage_push(...)`; rewrite `evaluate_dram`'s release-tick drain loop to peek `current()[pops_staged()]` and call `stage_pop()` (multi-pop pattern), matching the Phase-5 request-FIFO consumer; update `is_idle()` from `pending_write_acks_.current().empty()` to `current_empty()`; update `in_flight_count()` from `pending_write_acks_.current().size()` to `current_size()`.
- `resources/perf_sim_arch.md` — update the DRAMSim3Memory enrollment count comment from "six `Reg<T>`" to "five `Reg<T>`, one `RegFifo<T>`"; rewrite the `pending_write_acks_` bullet to document the `RegFifo<PendingWriteAck>` shape, the producer/consumer split, the multi-pop pattern, and the byte-identical-under-default-latency observation; update the "Synthetic write acks" prose and the `evaluate_dram()` description to reflect the new accessor pattern (`stage_push` / peek `current()[pops_staged()]` / `stage_pop`).

**Latitude policy invocations**: none. The plan's regression contract explicitly authorized cycle deltas on memory-bound workloads ("**small cycle deltas accepted on memory-bound workloads** ... new numbers become the baseline for Phases 7-9"). The observed zero-delta outcome is a stronger result than that contract required — it falls inside the regression bound trivially. Per the plan's "Do NOT attempt to reconstruct the pre-Phase-6 numbers by inserting a same-tick visibility shortcut" rule, the byte-identity is also confirmed not to be the product of any shortcut: the shape is purely the canonical `stage_push` / `current()[pops_staged()]` / `stage_pop` pattern with no escape hatches. The new numbers nominally become the Phase-6+ baseline for Phases 7-9, but in this case they happen to equal the pre-Phase-6 baseline.

**Scope deviations / out-of-scope notes**: none. Only `pending_write_acks_` was touched. `mem_responses_`, `mem_write_acks_`, `request_fifo_`, `write_chunks_in_fifo_`, `read_assembly_`, `read_chunk_to_mshr_`, `phase_`, `dram_ticks_`, the request slots, and the stall wire were not modified. The audit's findings #1–#7 are now addressed; #8 (FetchStage flush-Wire hard cutover) is the next phase.

### Phase 7 — FetchStage flush-Wire hard cutover (2026-05-20)

**Delta**: byte-identical to baseline across all six workload benchmarks.

```
matmul:                  103157   (Δ 0)
gemv:                      6771   (Δ 0)
fused_linear_activation:   2634   (Δ 0)
softmax_row:               2475   (Δ 0)
embedding_gather:         49369   (Δ 0)
layernorm_lite:            9732   (Δ 0)
```

ctest 31/31 pass (including `timing_naming_lint` and `signal_diagram_ast_snapshot`).

**Cutover**: `FetchStage::apply_redirect()` at `fetch_stage.cpp:184-190` previously had a nullptr fallback (`else { warps_[warp_id].instr_buffer.flush(); }`) — the single live exception to the uniform setter nullptr-tolerance convention documented in `timing_discipline.md`. The fallback is gone; the nullptr branch is now an explicit no-op, matching `set_addr_gen_fifo` / `set_response_queues` / `set_deactivation_request` / `set_request_fifo`. Production code (TimingModel) always wires the wire so production paths are unaffected.

**Fixture audit — all 12 FetchStage-constructing sites**:

| # | Site | Triggers redirect? | Asserts post-flush buffer? | Classification | Action |
|---|------|-------------------|---------------------------|----------------|--------|
| 1 | `test_branch.cpp:496` (will_be_full gate decode-pending) | no | no | Type A | none |
| 2 | `test_branch.cpp:558` (will_be_full counts fetch→decode register) | no | no | Type A | none |
| 3 | `test_timing_components.cpp:110` (FetchStage: redirect flushes buffered state for a warp) | **yes** (`set_redirect_request_override`) | **yes** (`REQUIRE(warps[0].instr_buffer.is_empty())` at line 135) | **Type B** | **wired Wire + per-warp `instr_buffer.commit(flush_bit)`** |
| 4 | `test_timing_components.cpp:148` (backward branch prediction steers warp PC) | no | no | Type A | none |
| 5 | `test_timing_components.cpp:170` (DecodeStage: EBREAK detected) | no | no | Type A | none |
| 6 | `test_timing_components.cpp:204` (DecodeStage: redirect drops carried-forward pending decode) | no (the redirect override is on `decode`, not `fetch`; fetch never calls `apply_redirect`) | no | Type A | none |
| 7 | `test_timing_components.cpp:266` (Fetch skips warp with full buffer) | no | no | Type A | none |
| 8 | `test_timing_components.cpp:305` (Fetch stalls when decode has unconsumed output) | no | no | Type A | none |
| 9 | `test_timing_components.cpp:1245` (Fetch: 2-of-3 buffer slots still eligible) | no | no | Type A | none |
| 10 | `test_timing_components.cpp:1267` (Fetch: 3-of-3 buffer slots skipped) | no | no | Type A | none |
| 11 | `test_timing_components.cpp:1290` (Fetch: decode-pending 2-of-3 treated as full) | no | no | Type A | none |
| 12 | `test_timing_components.cpp:1312` (Fetch: decode-pending 1-of-3 still eligible) | no | no | Type A | none |

**One Type-B fixture**: only `test_timing_components.cpp:110` exercises the redirect-flush path and asserts a buffer-empty post-condition. The other eleven sites never invoke a redirect on the FetchStage under test, so the removed nullptr fallback is dead code in those tests — no fixture change needed (any change would be dead motion).

**Type B wiring pattern** (applied to the one site):
1. Declared a local `Wire<std::array<bool, MAX_WARPS>> flush_wire;` after constructing `FetchStage`.
2. Called `fetch.set_instr_buffer_flush_request(&flush_wire);` to wire it.
3. At the top of each evaluate/commit loop, called `flush_wire.reset();` (mirrors `TimingModel::tick()`'s top-of-tick de-assert).
4. After `fetch.commit()`, drove `warps[0].instr_buffer.commit(flush_wire.value()[0])` BEFORE `warps[0].commit()` — same sequencing TimingModel uses (per-warp `instr_buffer.commit()` runs in the per-warp commit loop alongside `WarpState::commit()`).

This mirrors `TimingModel::tick()`'s pattern at `timing_model.cpp:405` (top-of-tick reset) and `:806-810` (per-warp commit loop reading `flush_bits[w]`).

**Why Type A fixtures need no edit**: each of the eleven Type-A fixtures either (a) never constructs a redirect (no `set_redirect_request_override`, no `set_alu` with a redirecting ALU, no `apply_redirect` reachable), or (b) the fixture at `test_timing_components.cpp:204` invokes `set_redirect_request_override` on the DecodeStage but never on the FetchStage — its assertions are about decode's pending-clear, not the fetch buffer. None of these eleven exercises the nullptr branch that was removed, so production code is byte-identical and tests are byte-identical with zero edits.

**Why the strict no-op is safe even for hypothetical future Type-A fixtures**: a fixture that wires no flush wire and triggers a redirect now sees the buffer NOT cleared this cycle — but production cannot reach that state (TimingModel always wires the wire). The only way to hit the no-op branch is from a unit-test fixture that explicitly elides the wire — and any such fixture that didn't already assert the prior `flush()` effect was relying on an unstated side-effect, which is exactly the fidelity-risk the audit flagged. The change converts that latent risk into an observable absence-of-flush at the test level.

**Discipline alignment**: with this cutover the FetchStage setter convention is now uniform with the rest of the timing model — every `set_*` back-pointer is nullptr-tolerant as a no-op, with zero legacy non-faithful fallbacks. The `timing_discipline.md` § Setter nullptr-tolerance carve-out (formerly "single live exception today") is gone, replaced by a positive statement of uniform enforcement.

**Files modified**:
- `sim/src/timing/fetch_stage.cpp` — `apply_redirect()`: the `else { warps_[warp_id].instr_buffer.flush(); }` fallback became an explicit no-op comment (`// else: no-op — nullptr-tolerant per the uniform setter convention.`). The Phase-6 comment block above the wire-driven branch was tightened to add a Phase-7 paragraph spelling out the cutover and pointing test fixtures at the wire-the-Wire pattern.
- `sim/tests/test_timing_components.cpp` — the one Type-B fixture at line 110 (FetchStage redirect-flushes-buffer test): declared a local `Wire<std::array<bool, MAX_WARPS>> flush_wire`, called `set_instr_buffer_flush_request(&flush_wire)`, drove `flush_wire.reset()` at top of each tick and `warps[0].instr_buffer.commit(flush_wire.value()[0])` between `fetch.commit()` and `warps[0].commit()`. Added a Phase-7 explanatory comment block above the wire declaration. The other eleven FetchStage-constructing fixtures were not touched (Type A — no redirect-flush behavior exercised).
- `resources/timing_discipline.md` — § Setter nullptr-tolerance: removed the "single exception today is `FetchStage::set_instr_buffer_flush_request`" carve-out paragraph; replaced with a positive statement of uniform enforcement and a pointer to Phase 7's cutover.
- `resources/perf_sim_arch.md` — FetchStage `set_instr_buffer_flush_request(req_ptr)` description: removed the "falls back to the buffer's immediate `flush()` test helper" clause; replaced with "the flush becomes a no-op" and a note that redirect-flush fixtures wire the Wire explicitly and drive the per-warp `instr_buffer.commit(flush_bit)` themselves. The InstructionBuffer paragraph at line 265 (which describes test-only convenience helpers `push()` / `pop()` / `flush()` as still present) was not touched — the helpers still exist and are still used for fixture pre-arming; only the production nullptr-fallback caller was removed.

**Latitude policy invocations**: none. The cutover was predicted byte-identical (production unaffected; only one test fixture exercised the removed branch and was migrated to the wire-the-Wire pattern) and landed byte-identical on the first build. No fidelity deltas to triage. The Type-A vs Type-B fixture audit was structural (does the test call any redirect-triggering API on the FetchStage, and does it assert about the buffer state after?) — eleven of twelve answered "no" to either question, leaving exactly one to migrate. No judgment-call ambiguity surfaced.

**Scope deviations / out-of-scope notes**: none. Only `apply_redirect()`'s nullptr fallback and the one Type-B test fixture were touched. The audit's findings #1–#7 were addressed in Phases 1–6; #8 (this phase) closes the borderline-item list. The lint-hardening Phase 8 and doc-sync Phase 9 remain.

### Consolidation review #2 (opus, Phases 4-7)

- **Range:** `09181a3..22511cd`.
- **Sign-off:** clean. Two act-on-now items (small comment / doc-string drift from the Phase 4 rename), one defer-to-Phase-9 doc-sync item.
- **Verification spot-checks (no findings):** Wire-reset placements consistent with the convention table; the old `next_request_stall()` body predicate is now only inside `evaluate_fabric`'s `drive(true)` conditional (no out-of-line method-body duplication); `pending_write_acks_` multi-pop loop structurally identical to the `dramsim3_request_fifo_` consumer; `WritebackArbiter::next_busy()` rename touched all call sites; no `current_busy` body-vs-name mismatches elsewhere in the codebase (every other `current_busy()` reads `.current()` honestly); benchmarks byte-identical to baseline at HEAD `22511cd`.
- **Acted-on (bundled into one cleanup commit before Phase 8):**
  - Comment inside `writeback_arbiter.h` referenced `current_busy()` — updated to `next_busy()` and re-classified the read as COMBINATIONAL backward.
  - `perf_sim_arch.md:424` snapshot-helpers list referenced `current_busy()` — updated to `next_busy()` with the rename rationale inline.
- **Deferred (Phase 9 doc-sync):**
  - `dramsim3_memory.h:35-39` class-doc summary lists `pending_write_acks_` among `Reg<T>`-wrapped members; it's `RegFifo<PendingWriteAck>` since Phase 6. Per-member comment is correct; the class-level summary overgeneralizes. Phase 9 doc-sync will tighten.

### Phase 8 — Lint hardening (Gap #1 scope-gate fix) (2026-05-20)

**Delta**: byte-identical to baseline across all six workload benchmarks.

```
matmul:                  103157   (Δ 0)
gemv:                      6771   (Δ 0)
fused_linear_activation:   2634   (Δ 0)
softmax_row:               2475   (Δ 0)
embedding_gather:         49369   (Δ 0)
layernorm_lite:            9732   (Δ 0)
```

ctest 31/31 pass (including `timing_naming_lint` and `signal_diagram_ast_snapshot`).

**Change**: extended `tools/lint_timing_naming.py` `_class_holds_timing_state()` with a third admission clause: a class declared with the `class` keyword (not `struct`) whose source path is under `DEFAULT_HEADER_DIR` (`sim/include/gpu_sim/timing/`) is now admitted to the strict-taxonomy check even when it derives nothing from `RegisteredStage` AND holds no primitive (`Reg<T>` / `RegFifo<T>` / `PulseReg<T>` / `Wire<T>`) member. The pre-existing two admission clauses (derives `RegisteredStage`, or holds a primitive) remain unchanged. The function's signature gained an optional `path: Path | None = None` parameter; the single call site in `_check_strict_taxonomy` now passes `path` through. The lint's module docstring and `resources/timing_discipline.md` § Sim-instrumentation gained paragraphs describing the path-based admission.

**Design decisions**:
- **Limited to `class` declarations, not `struct`s**. A naive "any class/struct declared in the timing dir" admission surfaced 157 findings — almost all on POD value `struct`s (`MemoryRequest`, `BufferEntry`, `MSHREntry`, `GatherClaimRequest`, `WarpTraceSnapshot`, `DispatchInput`, `IssueOutput`, `CycleTraceSnapshot`, ~30 distinct types). These are by-convention POD containers: their plain fields are payload data, not state-machine state, and demanding a primitive-wrap or per-field annotation across that surface would be punitive without revealing any real discipline gap. The plan's intent ("a future fully-unmigrated class on day one") is satisfied by limiting clause (3) to `class` declarations — the pre-Phase-1 `PanicController` was a `class`, and any future state-machine-shaped subject of the same audit will be a `class` too. POD structs that grow clocked-hardware state should be promoted to a `class` (and ideally derive `RegisteredStage`) before falling under the rule. `ClassInfo` gained an `is_struct: bool` field tracked during parsing.
- **`Path.is_relative_to` chosen over manual prefix-matching**. Python 3.9+ provides `Path.is_relative_to`; the repo's Python is 3.11+, so the cleaner API is available. The try/except around the call defends against `AttributeError` (older Python) and `ValueError` (the documented exception in older 3.9 implementations); on either failure the clause is silently skipped, which is the right fallback (the prior two clauses still drive the admission).
- **Per-field annotations on the four genuine internals**. The lint hardening surfaced seven legitimate findings that needed disposition:
  - `RegFifo<T>::queue_` / `staged_pushes_` / `pops_` / `port_claimed_` in `reg.h:249-252`: these are the internals of the `RegFifo<T>` primitive **itself**, not state to be wrapped in another primitive. Annotated each with `// timing-naming-allow: RegFifo internal — <role>` so the rule honestly records why the wrap requirement does not recurse.
  - `RegisteredStage::regs_` in `reg.h:314`: the enrollment registry of the mixin that implements the rule's enforcement mechanism. Same disposition — `// timing-naming-allow: RegisteredStage internal — enrollment registry`.
  - `ChromeTraceWriter::path_` / `first_event_` / `finalized_` in `timing_trace.h:126-128`: I/O sink bookkeeping for the Chrome / Perfetto trace exporter. Not clocked-hardware state; the writer evolves as `write_*` methods are called, not as cycles tick. Annotated `// sim-instrumentation` (consistent with the existing `fabric_cycle_` / `dram_ticks_` peak-counter pattern in `dramsim3_memory.h`), since the trace writer is genuinely observational tooling. `ChromeTraceWriter::out_` is an `std::ofstream` and falls under the existing "sub-object owns its own state" carve-out — no annotation needed.

**Injection-and-revert verification** (load-bearing test that the lint fix works):
1. Created a scratch header `/workspace/sim/include/gpu_sim/timing/dummy_lint_test.h` containing `class DummyLintTest { ... bool state_ = false; };` — a `class` (not `struct`) with no primitives and no `RegisteredStage` derivation. Ran `python3 tools/lint_timing_naming.py --skip-cross-module --report-only`; the lint flagged `DummyLintTest::state_` with the strict-compliance error ("plain field of a timing-model state-holding class must be wrapped in a primitive ... or annotated with one of: ..."). **Confirms clause (3) catches the pre-Phase-1 `PanicController` shape.**
2. Edited the same scratch header to declare the type as `struct DummyLintTestStruct { bool state = false; };` instead. Re-ran the lint; clean. **Confirms the `class`-only restriction prevents the POD-struct false-positive surface.**
3. Deleted the scratch header. Re-ran the lint; clean.
4. Injected `bool test_injected_field_ = false;` into the real `PanicController` between `Reg<uint32_t> panic_cause_{0};` and `// Phase 6 wiring-based drained query.`. Ran the lint; flagged `PanicController::test_injected_field_:71` with the same strict-compliance error. (`PanicController` is already admitted by clauses (1) and (2) post-Phase-1, so this test exercises the same code path the pre-Phase-1 shape would have hit via clause (3) — confirms the per-field rule fires for the real class on a real plain-field violation.)
5. Reverted the injection. Re-ran the lint; clean.

**False positives surfaced** (handled during this phase, not deferred): seven, all in two files (`reg.h` and `timing_trace.h`), all classified as genuine internals of either (a) the primitive implementations themselves or (b) trace-export I/O bookkeeping. Annotated per the strict-compliance taxonomy as documented in the design-decisions section above. No `// timing-naming-allow:` was used as an escape hatch for a real state-bearing field; every annotation is honest.

**Files modified**:
- `tools/lint_timing_naming.py` — `_class_holds_timing_state` gains optional `path` parameter and the path-based admission clause (limited to `class`-keyword declarations); `ClassInfo` gains `is_struct` field; parser captures the keyword used to declare each type; `_check_strict_taxonomy` passes `path` through; module docstring's "two state-shape rules" preamble gains a new paragraph on the strict-compliance taxonomy and path-based admission.
- `sim/include/gpu_sim/timing/reg.h` — four `// timing-naming-allow: <reason>` annotations on `RegFifo<T>` internals (`queue_`, `staged_pushes_`, `pops_`, `port_claimed_`) and one on `RegisteredStage::regs_`. Block comments above each region explain the rationale (the primitives implement the rule's enforcement mechanism; the wrap requirement cannot recurse onto them).
- `sim/include/gpu_sim/timing/timing_trace.h` — `// sim-instrumentation` annotations on `ChromeTraceWriter::path_` / `first_event_` / `finalized_`, with a leading comment block clarifying that the trace writer is an I/O sink, not a clocked-hardware stage.
- `resources/timing_discipline.md` — § Sim-instrumentation and other deliberate non-state members gains a "Scope-gate admission" paragraph documenting the three admission clauses (RegisteredStage / primitive / path + class-keyword) and the `struct`-vs-`class` distinction.

**Latitude policy invocations**: none. The lint extension was predicted byte-identical (it touches only the linter and per-field annotations; no C++ code semantics changed). The build/test/benchmark sweep landed byte-identical on the first run.

**Scope deviations / out-of-scope notes**: none. The path-based admission was implemented exactly as planned. The plan's note about other classes (`PipelineStage`, `ExternalMemoryInterface`, `ExecutionUnit`, `BranchPredictor`) passing cleanly was verified empirically — they have no fields under the per-field check (`PipelineStage` is an abstract base; `BranchPredictor` declares only a pure-virtual interface; etc.) and the lint emits no findings on them. The plan's "Naturally skippable classes ... continue to pass" prediction held. The audit's lint-gap findings #2-#8 (annotation-honesty, accessor-body inspection, "backward stalls must use `Wire<T>`" rule, FIFO-shape ambiguity, etc.) remain out of scope for Phase 8 as planned — they would require structural lint extensions beyond the scope-gate fix and are tracked in the audit's "Why the lint missed it" column rather than this plan's phasing.

**Related lint gap noted (not fixed)**: the `is_relative_to` path-based admission relies on `path.resolve()` returning the lint-tree path. On a hypothetical symlink configuration where a header in the timing dir is symlinked from elsewhere, `.resolve()` would follow the symlink and the admission could miss. The repo does not currently use such a layout; if it ever does, the admission logic should be revisited. Trivial to mention but not blocking.

### Phase 9 — Doc-sync (2026-05-20)

**Delta**: byte-identical to baseline. ctest 31/31 pass. lint clean.

**Three drift items from the consolidation reviews resolved:**

1. **`dramsim3_memory.h` class-doc summary (CR #2 deferred item).** Pre-Phase-9, the class-level docstring at lines 35-39 still described the internal scheduling state as "wrapped in `Reg<T>`" — but Phase 6 promoted `pending_write_acks_` to `RegFifo<PendingWriteAck>`. The summary now enumerates the per-member types honestly (Reg<T> for read_assembly_/read_chunk_to_mshr_/write_chunks_in_fifo_/phase_/dram_ticks_; RegFifo<T> for pending_write_acks_) with a pointer to valiant-munching-pinwheel.md Phase 2 (phase_/dram_ticks_) and Phase 6 (pending_write_acks_).

2. **`dramsim3_memory.h` "Simulator instrumentation" block-heading drift (CR #1 deferred item).** Pre-Phase-9, `dram_ticks_` (now a `Reg<size_t>`) sat under the "Simulator instrumentation (not modeled clocked hardware)" block heading — structurally false since Phase 2. Moved `dram_ticks_` to sit immediately under `phase_` in the "Internal scheduling state" region (the architectural CDC-state region), with a comment noting the deliberate placement. The instrumentation block heading is now structurally honest again (`fabric_cycle_`, `max_response_queue_`, `max_write_ack_queue_` remain genuine sim-instrumentation).

3. **`panic_controller.h` vs `warp_scheduler.h` back-pointer annotation style.** Inspected — both styles (`// back-pointer` and `// config (back-pointer)`) exist in `warp_scheduler.h` itself, so the codebase is already mixed and the lint accepts both. No normalization needed; the CR #1 deferred item is closed by observation.

**Key References entry added** to `.claude/CLAUDE.md` (== `AGENTS.md` via symlink), summarizing what each phase closed in this plan. Mirrors the entry format used by `sparkling-dazzling-starfish.md`.

**Other doc artifacts already current**: `resources/timing_discipline.md` had per-boundary inventory rows 14 (Phase 4), 15 (Phase 5), § Setter nullptr-tolerance (Phase 7) and the strict-taxonomy scope-gate paragraph (Phase 8) updated by the relevant phases. `resources/perf_sim_arch.md` had per-stage "key types" subsections updated incrementally as each Reg/RegFifo/Wire landed. `resources/cpp_coding_standard.md` and `README.md` describe primitives and discipline at the abstraction level Phases 1-8 didn't disturb — no edits needed.

**Files modified**:
- `sim/include/gpu_sim/timing/dramsim3_memory.h` — class-doc summary updated for the RegFifo type; `dram_ticks_` moved under `phase_` (architectural CDC region); "Simulator instrumentation" block heading now structurally accurate again.
- `.claude/CLAUDE.md` — Key References entry pointing at this plan, summarizing each phase's closure.

**Latitude policy invocations**: none. Phase 9 is pure doc-sync; the file moves and comment rewrites change no observable behavior. ctest / benchmarks confirmed byte-identical.

**Scope deviations / out-of-scope notes**: none. The CR #1/#2 deferred items were the entirety of Phase 9's scope; all three are resolved or closed by observation.

### Final consolidation review (opus, pre-ship, Phases 1-9)

- **Range:** `251a16a..08232a0` (11 commits including the two consolidation cleanups).
- **Sign-off:** SHIP-READY-WITH-FOLLOWUPS. Every hard requirement passes; one minor doc-drift item flagged and resolved in this review's cleanup.
- **Hard requirements all pass:**
  - `current_mut(` absent from `sim/src/` and `sim/include/` live code.
  - `WritebackArbiter::current_busy()` absent — renamed.
  - lint clean under both `--skip-cross-module` and full modes.
  - Path-based admission injection-test: scratch `bool test_injected_field_;` in `panic_controller.h` correctly flagged; reverted; lint clean.
  - Remaining `// sim-instrumentation` annotations re-audited; all honest.
  - Phase 5's `request_stall_` Wire listed in `timing_discipline.md` § Wire-reset convention (Top-of-evaluate row).
  - ctest 31/31 pass.
  - Six workload benchmarks byte-identical to the Phase-0 baseline (matmul 103157, gemv 6771, fla 2634, softmax 2475, embedding 49369, layernorm 9732).
  - Per-phase findings entries verified against actual diffs (Phases 1/2/4/6/7 spot-checked).
  - `UNTESTED.md` unchanged — regression-as-contract refactor with no new behavior to test-author against.
- **Acted-on at final review (single one-line fix):** `timing_discipline.md:296-299` listed `dram_ticks_` and `fifo_total_pushes_` as live `// sim-instrumentation` examples — both now `Reg<T>` since Phases 2/3. Replaced with currently-valid examples (`fabric_cycle_`, peak counters, `TimingModel::cycle_`, `ChromeTraceWriter` bookkeeping) plus a "formerly cited" note explaining the migration. Bundled into the final-review commit.
- **Dead code:** none. Historical-context comments (e.g. "renamed from current_busy()" in `writeback_arbiter.h:45`, Phase-2 prose in `dramsim3_memory.h:25-37`) are deliberate provenance and remain.
- **API sprawl:** none.

**Result.** The valiant-munching-pinwheel post-audit cleanup is ship-ready. All eight audit findings are closed: PanicController wrapped; DRAMSim3 CDC counters honest; LDST issue-gate counters honest; WritebackArbiter accessor honest; cache write-region stall through `Wire<bool>`; `pending_write_acks_` through `RegFifo<T>`; FetchStage flush-Wire convention uniform; lint scope-gate bootstrap paradox closed. The strict-compliance taxonomy now mechanically catches the shape of gap that originally let PanicController slip past.

### Phase 10 — `WritebackArbiter::next_busy()` Wire promotion (2026-05-21)

Post-ship follow-up surfaced by a fresh "find any remaining backward-combinational `Reg::next()` cross-module reads" sweep: Phase 4's rename left `next_busy()`'s body reading `entry_.next()` cross-module — the same shape Phase 5 promoted to `Wire<bool>` for `next_request_stall`. Closes the last instance.

**Delta:** byte-identical to baseline (matmul 103157, gemv 6771, fla 2634, softmax 2475, embedding 49369, layernorm 9732). ctest 31/31 pass.

**Change.** Added `Wire<bool> busy_` to `WritebackArbiter`. `evaluate()` resets it at the top (same convention as `writeback_stall_`) and drives `busy_.drive(true)` at the end when a winner was picked. `reset()` also resets the wire.

**Implementation nuance — the OR is not redundant.** The original predicate was `entry_.next().has_value() || any source has_result`. The two terms LOOK equivalent at the arbiter's evaluate-time (a winner is picked iff some source had a result then), but post-commit they diverge:
- The arbiter runs at sweep-position #1. `current_has_result()` reads at that point are start-of-tick state.
- Sources' own evaluates run later, and their `commit()` may flip a fresh result into `current_result_buffer_`.
- Post-commit, `current_has_result()` can be true for a result the arbiter could not consume this cycle (it'll be consumed next tick).
- `pipeline_drained()` (called post-commit from `tick()`) needs to see that pending work, otherwise `tick()` terminates prematurely.

I caught this on the first build: `test_instruction_latency.cpp:279` failed (`load.seen == false`) because the load's result-buffer flip happened on a tick where the arbiter ran first, and the consequent overly-eager `pipeline_drained() == true` made `tick()` return false before the load could write back.

The fix preserves the OR composition: `busy_.value()` is the Wire-backed term (the arbiter's own this-cycle work), and the `current_has_result()` loop catches the just-committed pending work. The cross-module `Reg::next()` read is gone — that was the Phase-5-style violation — but the predicate composition stays. This is structurally cleaner than Phase 5's single-term replacement: the Wire captures exactly the term that was the violation, leaving the committed-state reads (which were always legitimate) untouched.

**Files modified:**
- `sim/include/gpu_sim/timing/writeback_arbiter.h` — new `Wire<bool> busy_`; updated `next_busy()` declaration comment to spell out the Wire + committed-state composition.
- `sim/src/timing/writeback_arbiter.cpp` — `evaluate()` resets `busy_` at top and `drive(true)` at end when a winner is picked; `reset()` also resets it. `next_busy()` body now reads `busy_.value()` first, then falls through to the source check loop.
- `resources/timing_discipline.md` row 14 — re-classified `next_busy()` as Wire-backed COMBINATIONAL backward (Phase 10 supersedes the Phase-4 rename description). Wire-reset convention table's Top-of-evaluate row gains `WritebackArbiter::busy_` as a fourth listed wire.
- `project-plans/archived/valiant-munching-pinwheel.md` — this entry.

**Latitude policy invocation: implementation iteration.** First-pass attempt drove the Wire AND removed the `current_has_result()` loop, on the (incorrect) assumption that the two predicate terms were redundant. The build was clean; ctest surfaced the regression at `test_instruction_latency`. Triaged in two minutes (the post-commit / sweep-position-#1 asymmetry above); fix preserves the OR composition. Per the latitude policy, this is exactly the "regression breaks → fix or revert" mode, not test-author around it.

**Audit closure.** With Phase 10 done, the sweep-confirmed list of backward-combinational cross-module `Reg::next()` reads is empty. Every such edge in the timing model now goes through a `Wire<T>`.

### Phase 11 — eliminate `branch_resolved_` via REGISTERED stall-history (2026-05-21)

Follow-up from a codex bug report (and the user's instinct that the dedup signal belongs at the consumer, not as a category-4 producer-side ungated bit): replace `ALUUnit::branch_resolved_` with a REGISTERED edge from the writeback arbiter that captures the previous cycle's stall state.

**Delta:** byte-identical to baseline across all six workload benchmarks. ctest 31/31 pass.

**Design.** The arbiter (sweep-position #1, ungated commit) gains a `Reg<bool> was_stalled_last_cycle_`, enrolled in `register_state(...)`. At the end of `evaluate()`, it stages `was_stalled_last_cycle_.set_next(writeback_stall_.value())`; the arbiter's ungated commit flips it. On the next cycle, `was_stalled_last_cycle_.current()` reflects the previous cycle's stall.

The ALU reads it via `wb_arbiter_->current_was_stalled_last_cycle()` as the dedup guard for once-per-branch side-effects (predictor update, tracker note, redirect drive, stats). The signal exactly tracks "this evaluate is a repeat" because stalls gate BOTH the scheduler's commit AND opcoll's commit — so a stalled previous cycle implies opcoll's `current_output_` is unchanged, and the ALU is by construction processing the same op. A new op cannot reach the resolve stage until at least one non-stalled cycle has fired, releasing opcoll's hand-off.

**What's removed.** `ALUUnit::branch_resolved_` (the `Reg<bool>` field, the constructor enrollment, the `evaluate()` write of `set_next(true)`, the `commit()` write of `set_next(false)`, the comment block). The category-4 classification in `timing_discipline.md` § Four-category signal taxonomy becomes empty — documented as such with a pointer back to this phase.

**Why the codex report was right.** The pre-Phase-11 encoding used `branch_resolved_.next()` as cross-cycle storage, with `ALUUnit::seed_next()` being empty (no `next_ = current_` reseed) so the staged-`true` value persisted across stalled commits into the next evaluate. That worked behaviorally but inverted `Reg<T>`'s contract (next_ is supposed to be the staging slot, not the cross-cycle store). The user's proposal — give the dedup logic visibility into the ALU's stalled state — moved the dedup signal to a clean REGISTERED edge with no contract inversion.

**Files modified:**
- `sim/include/gpu_sim/timing/writeback_arbiter.h` — added `Reg<bool> was_stalled_last_cycle_`, `current_was_stalled_last_cycle()` accessor with explanatory comment block.
- `sim/src/timing/writeback_arbiter.cpp` — enrolled the new Reg; capture stall at end of `evaluate()`.
- `sim/include/gpu_sim/timing/alu_unit.h` — removed `branch_resolved_` field, its comment block, the constructor enrollment entry. Updated the `next_redirect()` comment to point at the new dedup signal.
- `sim/src/timing/alu_unit.cpp` — replaced `!branch_resolved_.next()` guard with `!(wb_arbiter_ && wb_arbiter_->current_was_stalled_last_cycle())`. Removed `branch_resolved_.set_next(true)` in `evaluate()` and `branch_resolved_.set_next(false)` in `commit()`. Updated three comment blocks (evaluate's branch-resolution prelude, commit's stall-gate, reset).
- `resources/timing_discipline.md` — category-4 description rewritten ("this category is now empty"); per-boundary inventory row 12 updated to reference the new dedup signal; **new row 17** added documenting the REGISTERED stall-history edge. Phase-10E reference at line ~1196 updated (`!branch_resolved_` → `!repeat_evaluation`).
- `resources/perf_sim_arch.md` — ALUUnit section rewritten: removed the Phase-1 prose about `branch_resolved_`'s empty-seed exploit; added Phase-11 prose about the REGISTERED dedup signal. Constructor `register_state(...)` arg list updated.
- `resources/gpu_architectural_spec.md` — `branch_resolved_` reference in § Branch / mispredict timing replaced with a description of the consumer-side dedup via the arbiter's stall-history signal.
- `tools/diagram_extract_md.py` — added row-17 override for the new `WritebackArbiter → ALUUnit REGISTERED` edge so the markdown-extracted diagram matches the AST extractor.
- `project-plans/archived/valiant-munching-pinwheel.md` — this entry.

**Test exposure.** No new tests authored (regression-as-contract). The writeback-contention case at `test_instruction_latency.cpp:286` exercises the exact stall-resolve-side-effect path; it passes byte-identically. Branch tests in `test_branch.cpp` and `test_panic.cpp` exercise the redirect-flush path; all pass. Signal-diagram snapshot test caught the new edge as expected (AST extractor surfaces it automatically); markdown extractor updated to match.

**Latitude policy invocations.** This is the "redesign" path the Phase-1 brief authorized: "redesign the side-effect-firing logic with a Wire/Reg pair so the encoding is hardware-faithful rather than annotating as a deliberate exception." Phase 1 picked the lighter `Reg<bool>` + empty-seed trick; the codex audit showed that trick inverts `Reg<T>`'s contract. Phase 11 escalates to the redesign and eliminates the category-4 classification entirely.

**Audit closure (final).** Combined with Phase 10, the timing model now has zero backward-combinational cross-module `Reg::next()` reads AND zero category-4 ungated state. The discipline's four-category taxonomy collapses to three categories in practice (boundary I/O, multi-cycle carry-forward, sim artifacts) with category 4 retained as a documented "use a REGISTERED stall-history edge instead" pointer.
