# Plan: `BARRIER` — an all-warp `__syncthreads()`-style synchronization instruction

## Context

The SM recently gained a per-SM shared-memory scratchpad (SHLD/SHST, spec §5.7). The natural
follow-up is a barrier so warps can coordinate through that scratchpad — e.g. every warp writes
its slot, syncs, then reads its neighbour's slot. Today the only cross-warp ordering tool is
spin-polling (see the cross-warp visibility integration kernel), which is brittle.

Because there is **no concept of thread blocks** in this design, the barrier synchronizes **every
resident warp in the SM**: a single un-named barrier. spec §5.7 (line ~657) and §10 currently list
barrier hardware as a Phase-1 exclusion; this change implements it and moves it out of exclusions.

### The key architectural insight

This is a two-model simulator. The **functional model** (`FunctionalModel::execute(warp, pc)`)
runs ISA semantics atomically; the **warp scheduler** (`WarpScheduler::evaluate()`) calls
`func_model_.execute(...)` at the *moment of issue* (`warp_scheduler.cpp:356`). **Functional
execution order is therefore exactly issue order across warps.**

Consequence: a barrier is purely an **issue-stage gate**. When a warp issues `BARRIER` it
"arrives" and is parked; it cannot issue any further instruction until *all* resident warps have
arrived, at which point they are released together. Gating issue is sufficient to guarantee correct
cross-warp shared-memory ordering (every pre-barrier `SHST` is functionally executed before any
post-barrier `SHLD`). The `BARRIER` instruction itself is a **functional no-op** (like `FENCE`); it
needs no functional-model blocking and no memory-fence drain — the issue gate alone orders memory.
This matches the simple synthesizable hardware (a per-warp "arrived" register bit + a comparator
beside the issue logic), per the project's "model the hardware that gets synthesized" principle.

## Resolved design decisions

| Decision | Choice | Rationale |
|---|---|---|
| **Opcode** | **custom-2 (`OP_SHLD`, 0x5B), funct3 = 0x00** | Pairs "sync" with the scratchpad opcode space. SHLD already lives at funct3=0x2; BARRIER takes funct3=0x0. No new top-level opcode. |
| **Pipeline path** | **Full scheduler-side consumption** | No opcoll/unit dispatch, no writeback, no scoreboard reservation. The gate *is* the scheduler; routing through opcoll (like ECALL) would split the mechanism and burn a no-op opcoll cycle. |
| **Component** | **Scheduler-embedded state** (one `Reg` bitmask) | A barrier has no writeback, FIFO, or multi-cycle drain — nothing that earned `SharedMemoryUnit` its own unit. Its only state is a per-warp arrived bit read by the round-robin scan. |
| **`target_unit`** | `ExecUnit::SYSTEM` | Keeps it out of every dispatch-unit gate. `SYSTEM` has `kUnitIterationLatency=0` and `kIssueToWritebackOffset=0` (`execution_unit.h:75,97`), so it passes the scan gates harmlessly like ECALL; index 5 is in-bounds for `kExecUnitCount=6`. |
| **Malformed barrier (not all warps arrive)** | **Document as a program contract** | Matches real `__syncthreads` UB: the arrived warps park forever. The existing `--max-cycles` flag (`perf_sim_backend.cpp:64`, default 0=unlimited) is the operator backstop — surfaces as "Max cycles reached". No new watchdog. |

## Mechanism (in `WarpScheduler::evaluate()`)

One new registered member, enrolled in the existing `register_state(...)` call
(`warp_scheduler.cpp:49`):

```cpp
// Per-warp barrier-arrival bitmask. Bit w set when warp w has issued BARRIER and
// is parked; cleared for all warps atomically on the release broadcast. Frozen on
// a writeback-stall cycle (evaluate early-returns; commit gated) like every Reg.
Reg<std::array<bool, MAX_WARPS>> barrier_arrived_;
```
`std::array<bool,MAX_WARPS>` default-constructs all-false, so no explicit `initialize()` is needed
and `reset_all()` re-zeroes it.

Three insertions, all **after** the writeback-stall early-return (`:118-120`) so they inherit the
freeze automatically:

1. **Release check — top-of-evaluate, on committed `current()` state** (insert after the
   `unit_busy_` decrement loop at `:140`, before `bool issued = false`):
   ```cpp
   uint32_t active_count = 0, arrived_count = 0;
   for (uint32_t w = 0; w < num_warps_; ++w) {
       if (warps_[w].active_.current())     ++active_count;
       if (barrier_arrived_.current()[w])   ++arrived_count;
   }
   if (active_count > 0 && arrived_count == active_count) {
       barrier_arrived_.next_mut().fill(false);   // release broadcast
       stats_.barrier_releases++;
   }
   ```
   `seed_all()` already copied `current → next`, so the `.fill(false)` lands on `next_` and the
   scan below (which reads `.next()`) re-admits the released warps **this same cycle**. The single
   atomic `fill(false)` is what makes loop re-arming safe: a just-released warp cannot be
   mis-counted into the wave it left, because the count that triggers the *next* release reads
   committed `current()` on a later cycle. One-cycle release tail = realistic broadcast latency.

2. **Skip gate for parked warps** — inside the round-robin scan, immediately after
   `any_active = true;` (`:161`):
   ```cpp
   if (barrier_arrived_.next()[w]) {
       diagnostics_.next_mut()[w] = SchedulerIssueOutcome::AT_BARRIER;
       stats_.warp_stall_barrier[w]++;
       continue;   // parked: skip buffer/branch/scoreboard/unit gates
   }
   ```

3. **Arrival path** — in the post-loop dispatch block, as the first thing inside
   `else if (has_selected_entry) {` (`:351`), before the normal `IssueOutput` is built. BARRIER
   passes the scan gates like ECALL and gets selected normally; we divert here:
   ```cpp
   if (selected_entry.decoded.type == InstructionType::BARRIER) {
       func_model_.execute(selected_warp, selected_entry.pc);  // PC advance; functional no-op
       warps_[selected_warp].instr_buffer.stage_pop();
       barrier_arrived_.next_mut()[selected_warp] = true;
       diagnostics_.next_mut()[selected_warp] = SchedulerIssueOutcome::AT_BARRIER;
       stats_.total_instructions_issued++;
       stats_.warp_instructions[selected_warp]++;
       stats_.barrier_arrivals++;
       rr_pointer_.next_mut() = (rr_pointer_.next() + 1) % num_warps_;  // see note
       return;   // consumes the cycle's single issue; no opcoll output (output_ stays nullopt)
   }
   ```
   `commit()` needs no change — `barrier_arrived_` rides `commit_all()` and the existing gate.

   > **Implementer note:** this early `return` duplicates the `rr_pointer_` advance that normally
   > runs at `:448`. Prefer hoisting that single advance above both the arrival-return and the
   > normal path so the round-robin invariant lives in one place. This is the one spot a reviewer
   > should eyeball.

### Why this is deadlock-safe and freeze-safe
- **Retired warp:** ECALL flips `active_.current()` false, so it drops out of `active_count`; a
  barrier with a since-exited warp still releases. Falls out for free.
- **Writeback-stall freeze:** all three insertions are past the `:118` early-return and `commit()`
  is gated at `:458`, so on a frozen cycle nothing mutates or latches; the would-be arrival's
  instruction is still in its buffer (`stage_pop` never ran). Idempotent under `seed_all()`.
- **Unreached barrier:** by design, hangs (program contract; `--max-cycles` backstop).

## File-by-file changes

| File | Change |
|---|---|
| `sim/include/gpu_sim/isa.h` | Add `FUNCT3_BARRIER = 0x0` near the custom-2 block (FUNCT3_SHW=0x2 already exists). |
| `sim/src/decoder.cpp` | Turn the `case OP_SHLD:` arm (`:310-320`) into a `switch (f3)`: `0x2` → existing `SHARED_LOAD`; `0x0` → `BARRIER` (`target_unit=SYSTEM`, `has_rd=false`, `num_src_regs=0`); default → `INVALID`. |
| `sim/include/gpu_sim/types.h` | Add `BARRIER` to `InstructionType` after `FENCE`, before `INVALID` (`:62`). |
| `sim/src/functional/functional_model.cpp` | Add `case InstructionType::BARRIER: break;` next to `FENCE` (`:280`). Pure no-op. |
| `sim/include/gpu_sim/timing/warp_scheduler.h` | Add `AT_BARRIER` to `SchedulerIssueOutcome`; add `Reg<std::array<bool,MAX_WARPS>> barrier_arrived_`; optional `current_barrier_arrived()` accessor. |
| `sim/src/timing/warp_scheduler.cpp` | Enroll `barrier_arrived_` in `register_state(...)`; add the three insertions above. |
| `sim/include/gpu_sim/timing/timing_trace.h` | Add `WarpTraceState::AT_BARRIER` and `WarpRestReason::WAIT_BARRIER`. |
| `sim/src/timing/timing_trace.cpp` | `to_string` arms: `"at_barrier"`, `"wait_barrier"`. |
| `sim/src/timing/timing_model.cpp` | In `scheduler_rest_reason()` map `AT_BARRIER → WAIT_BARRIER`; in `build_cycle_snapshot()` set `warp.state = AT_BARRIER` when the reason is `WAIT_BARRIER`. |
| `sim/include/gpu_sim/stats.h` | Add `barrier_arrivals`, `barrier_releases`, `warp_stall_barrier[MAX_WARPS]`. |
| `sim/src/stats.cpp` | Report the new counters in `report()` and `report_json()` (per-warp stall next to `warp_stall_scoreboard`). |

## Documentation updates (trigger table — ISA + behavior + trace/counters)

- **`resources/gpu_architectural_spec.md`** (mandatory): new ISA subsection under §2 (alongside
  the SHLD/SHST §2.4) documenting the `BARRIER` encoding (custom-2 0x5B, funct3=0x00, no operands)
  and semantics; new pipeline subsection under §4 describing the scheduler-side issue gate
  (arrived bitmask, skip-parked, all-resident-arrived release broadcast, one-cycle tail,
  retired-warp-drops-out, and the **deadlock-is-a-program-contract** note); rewrite the
  "No synchronization primitive" paragraph in §5.7 (~`:657`) and the §1 note (~`:148`); remove/amend
  the barrier row in §10 Phase-1 Exclusions (~`:837`).
- **`resources/perf_sim_arch.md`**: update the `warp_scheduler`, `decoder`, `functional_model`,
  `timing_trace`, `stats` entries (scheduler now owns barrier state).
- **`resources/trace_and_perf_counters.md`**: add `WarpTraceState::AT_BARRIER`,
  `WarpRestReason::WAIT_BARRIER` ("wait_barrier"), and the new `Stats` counters to the catalog.
- **`README.md`** / **`resources/onboarding.md`**: add barrier to the ISA/feature list if one is
  enumerated (likely a one-liner each).

## Test plan

Custom-2 is I-type, so synthetic kernels assemble `BARRIER` as `.insn i 0x5b, 0x0, x0, x0, 0`.
Unit tests build the word with the existing `r_type/i_type` helpers.

- **Decoder** (`sim/tests/test_decoder.cpp`): `i_type(0,0,0x0,0,OP_SHLD)` → `BARRIER`,
  `target_unit==SYSTEM`, `has_rd==false`, `num_src_regs==0`. Regression: funct3=0x2 still decodes
  `SHARED_LOAD`; funct3 ∉ {0x0,0x2} → `INVALID`.
- **Functional** (`sim/tests/test_functional.cpp`): executing BARRIER changes no GPRF/accum/memory
  and sets no `TraceEvent` flags (mirror the FENCE no-op test).
- **Scheduler** (`sim/tests/test_warp_scheduler.cpp`, highest value):
  - *Arrival parks:* 1 warp + BARRIER → `output_` is `nullopt`, diagnostic `AT_BARRIER`,
    `barrier_arrived_[0]` set; single-warp barrier self-releases next cycle (degenerate correct).
  - *Block until last arrives:* 4 warps each `[BARRIER; ADDI]` → no post-barrier `ADDI` issues
    until the 4th BARRIER is consumed; then all release. Assert `barrier_arrivals==4`,
    `barrier_releases==1`.
  - *Re-arm in a loop:* 2 warps `[BARRIER; BARRIER]` → second barrier forms a fresh wave,
    `barrier_releases==2`.
  - *Retired warp doesn't deadlock:* 2 warps, warp 1 `active_` forced false, warp 0 BARRIER →
    release fires (`active_count==1==arrived_count`).
  - *Freeze:* stub arbiter asserts `next_writeback_stall()` → `evaluate()` early-returns
    (arrived bits unchanged, no release, no `barrier_arrivals++`); de-assert → release proceeds.
- **Integration** (`sim/tests/test_shared_memory_integration.cpp`, the natural home — full
  `TimingModel`): a 2+ warp kernel where warp 0 `SHST`s a slot then `BARRIER`, warp 1 `BARRIER`s
  then `SHLD`s that slot and stores it to global memory. With the barrier the loaded value is
  deterministically the stored value (issue gate orders the ops); assert `barrier_arrivals==num_warps`,
  `barrier_releases==1`, `warp_stall_barrier[early_warp] > 0`. Add a loop variant
  (`barrier_releases==N`) and a retired-warp variant that must complete (not hang) via
  `all_warps_done()`.
- **Reference traces:** existing VDOT8/matmul golden traces are the regression guard for the
  decoder refactor — they must stay byte-identical.

## Verification

1. Build: `cmake -B build && cmake --build build -j8`.
2. Regression: `ctest --test-dir build` (decoder, functional, scheduler, integration, reference
   traces, `timing_naming_lint`, `signal_diagram_ast_snapshot`).
3. End-to-end: run the new `barrier_sync` integration kernel under the full timing model and
   confirm the deterministic loaded value; inspect `barrier_arrivals`/`barrier_releases`/
   `warp_stall_barrier` in the stats report.
4. Trace: run with `--trace-file` and confirm parked warps render an `at_barrier` / `wait_barrier`
   span whose width equals the arrival skew (this is how a barrier's cycle cost reads off the
   timeline).
5. Sanity: run a malformed kernel (one warp skips the barrier) with `--max-cycles=N` and confirm it
   surfaces "Max cycles reached" rather than hanging — validating the documented contract.

## Risks / notes
- The duplicated `rr_pointer_` advance in the arrival early-return is the one fragile spot — hoist it.
- The `OP_SHLD` decoder refactor must preserve `SHARED_LOAD` exactly; the shared-memory integration
  and reference-trace suites guard this.
- No new watchdog: an unreached barrier hangs by design (program contract); `--max-cycles` is the backstop.
