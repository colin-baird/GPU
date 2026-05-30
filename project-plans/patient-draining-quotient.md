# Plan: Decoupled divide writeback — reserved slot + early-drain completion FIFO

**Branch:** `feature/variable-latency-divide` (continues the work in commits `af13bdf`, `017af1a`)
**Status:** draft for review → multi-agent workflow
**Author:** orchestrator (design agreed with user in-session)

---

## 1. Motivation

The current branch makes DIVIDE a *variable-latency, preempting* writeback source (like
LDST): an early-finished divide preempts a fixed-latency unit at the writeback port, which
asserts the **global writeback stall** and freezes the whole issue/execute path for a cycle.
That minimizes a single divide's dependent-wakeup latency but spends pipeline-wide stall
cycles to do it — the wrong trade for the throughput-bound, high-occupancy target workload
(quantized LLM inference), where divide latency is already hidden by warp switching.

This plan switches to a **decouple compute from writeback** design:

- The divide **execution unit** keeps its radix-2 leading-zero-skip early-out
  (`compute_iterations`, `msb(|dividend|)+1`, divisor-independent — already implemented). Early
  exit frees the single-slot unit sooner → higher divide **throughput**.
- Every divide reserves a writeback slot **at issue** at the **worst-case** offset
  (`issue + kIssueToWritebackOffset[DIVIDE]` = `issue + 34`), exactly as the *original*
  fixed-latency design did. This **guarantees** a drain time, so divide **never preempts** a
  fixed-latency unit → the divide-induced global stalls disappear.
- An early-finished result lands in a new **completion FIFO** ("completed buffer") inside the
  divide unit. The arbiter drains it **opportunistically** into any otherwise-idle writeback
  cycle (the common case at IPC < 1), and **guaranteed** at the reserved slot otherwise.

Net vs the current branch: fewer pipeline stalls, simpler arbiter (the
`consumed_this_cycle_` winner-exemption disappears — divide never "wins while stalled"), and
the early-exit latency benefit is preserved opportunistically whenever the writeback port has
slack.

---

## 2. Design summary

```
                 issue (T)                         reserved slot (T+34)
                   │                                      │
 scheduler: reserve bitmap[T+34]=DIVIDE                   │ (collision prevention only)
                   │                                      │
 unit:   accept → compute k = msb(|dvd|)+1 cycles         │
                   │        │                             │
                   │   finish (T+offset+k) → PUSH to completion FIFO
                   │                          │           │
 arbiter: ─────────┴──────────────────────────┼───────────┴─────────────────
            (drain FIFO front opportunistically when port idle)   (force-drain
                                                                   front when due)
```

**Key invariant (the hard bound).** The completion FIFO never exceeds the issue→writeback
horizon `L = kIssueToWritebackOffset[DIVIDE] = 34`, so a fixed depth (we use **34**) can never
overflow → it is **never a structural hazard** and never gates issue. Proof in §3.

---

## 3. The completion-FIFO depth bound (proof)

Work in **logical time** = cycles on which the pipeline is *not* writeback-stall-frozen. The
writeback stall is a global freeze: on a frozen cycle the scheduler early-returns, the bitmap
head does not advance, **issue does not fire**, and the divide unit + FIFO hold. So a load
preemption is a *bubble in logical time* — it never advances issue and never consumes a
reserved slot.

In logical time:

- **Fill rate ≤ 1 entry / cycle.** The scheduler issues ≤ 1 instruction per cycle, and the
  divide unit is single-slot, so ≤ 1 divide finishes (pushes) per logical cycle.
- **Reserved slots are unique and ordered.** Each divide reserves a distinct bitmap slot at
  `issue + 34`; divides issue in order, so reserved slots are monotonic and ≤ 1 / logical
  cycle.
- **Drain by deadline.** An entry pushed at `finish = issue + offset + k` (`k ≥ 1`,
  `offset ≈ 2`, earliest finish `issue + 3`) must drain by `issue + 34`.

At any cycle an entry is buffered iff `finish ≤ now < reserved_slot`, i.e.
`issue ∈ (now − 34, now − 3]` — at most **31 distinct issue cycles** → **≤ 31 entries**.
Freezes add zero entries (no issue) and lose no slots (head frozen), so the snapshot count is
unchanged by load preemption. **Depth 34 is a hard, load-proof bound** (31 + margin).

> Because the bound is provable, the scheduler does **not** gate issue on FIFO occupancy; a
> defensive `assert(!fifo.full())` on push documents the invariant.

---

## 4. Mechanism details

### 4.1 Divide execution unit (`sim/src/timing/divide_unit.{h,cpp}`)

- **Keep:** `compute_iterations` (leading-zero-skip), `accept()` arming `cycles_remaining_`,
  the compute countdown in `evaluate()`.
- **Replace** the single `result_buffer_` (`Reg<WritebackEntry>`) with a **completion FIFO**
  (`RegFifo`-backed, see §6) of `{WritebackEntry result; uint32_t slots_until_due;}`.
  - On compute finish (`cycles_remaining_` hits 0), **push** the result with
    `slots_until_due = L − (cycles already elapsed since issue in logical time)`, derived so
    that it reaches 0 exactly on the reserved-slot cycle. **Exact seed must be derived against
    `kIssueToWritebackOffset[DIVIDE]` and validated** (see §11, risk R1).
  - Decrement every front entry's `slots_until_due` once per **non-writeback-stall** cycle
    (logical time — same gating as the scheduler bitmap, so the two never drift).
- **Remove** `consumed_this_cycle_` and the winner-exemption logic in `commit()` — divide is
  no longer a variable preempting source, so it never "wins while a stall is asserted." Its
  `commit()` reverts to the simple gated-hold-on-`writeback_stall` form (hold the FIFO + its
  decrement when frozen).
- **`current_busy()`** changes meaning: compute-occupancy only (`busy_.current()`), **not**
  including buffered results. The FIFO does not make the unit "busy" for issue purposes (it is
  bounded and never blocks a new accept). It **does** count toward `pipeline_drained()` /
  panic-drain — the FIFO must be empty before the pipeline is considered drained (§4.5).
- **Arbiter-facing interface** (extend `ExecutionUnit` or special-case in the arbiter):
  - `current_has_result()` → FIFO non-empty (front is available for an *opportunistic* drain).
  - **new** `current_writeback_due()` → FIFO non-empty **and** front `slots_until_due == 0`
    (front is the *reserved* writeback for this cycle).
  - `consume_result()` → pop and return the FIFO front (used for both drain kinds).

### 4.2 Scheduler (`sim/src/timing/warp_scheduler.{h,cpp}`)

- **Re-add the bitmap reservation for DIVIDE** at `issue + kIssueToWritebackOffset[DIVIDE]`
  (revert the "DIVIDE reserves no slot" change). Purpose: prevent ALU/MUL/TLOOKUP from being
  issued into a cycle the divide will need — **collision prevention only**. Restores
  `count_fixed_with_result() ≤ 1` covering ALU/MUL/TLOOKUP **and** divide again.
- **Keep** the structural-hazard issue gate from the current branch — `divide_unit_->current_busy()`
  (now compute-only) **plus** the `kDivideTravelWindow = 3` countdown for the issue→accept
  blind spot. A new divide may issue iff the unit is not computing **and** the bitmap slot at
  `+34` is free. (The unit frees early, so this gate clears sooner than the old fixed-32
  countdown — that is the throughput win, preserved.)

### 4.3 Writeback arbiter (`sim/src/timing/writeback_arbiter.{h,cpp}`)

Revert `is_variable_latency()` to **LDST only**. Per-cycle priority lattice:

1. **Load** (gather buffer, variable) — top priority. If it displaces a *due* fixed writeback
   (an ALU/MUL/TLOOKUP result or a `current_writeback_due()` divide), assert the global
   writeback stall exactly as today (freeze → retry next cycle). This is the *only* remaining
   source of divide-related stalls, and it is identical to the pre-existing load-over-fixed
   behavior.
2. **Reserved fixed writeback** — the (≤ 1, by the bitmap) ready fixed unit, where "ready"
   now includes a divide whose `current_writeback_due()` is true. Drains the divide FIFO front.
3. **Opportunistic divide drain** — if the port is otherwise idle (no load, no due fixed/divide
   result) and the divide FIFO is non-empty, drain its **front** (oldest = earliest reserved
   deadline = the agreed drain ordering).

Scoreboard `clear_pending` fires on whatever actually drained (early or at the reserved slot),
so dependents wake as early as the opportunistic drain allows.

> A divide FIFO entry that drained early leaves its reserved bitmap slot reserved-but-unused
> (we do **not** release it in v1). When the head later reaches that slot it is simply dead
> air — itself an idle cycle available for an opportunistic drain of a *later* FIFO entry. The
> wasted slot is self-healing; see §12 R2 for the release-it optimization deferred to v2.

### 4.4 Freeze / logical-time coupling

The bitmap (scheduler) and the FIFO `slots_until_due` decrement **both gate on
`!writeback_stall`**, so they advance only on logical cycles and stay aligned by construction.
This is what makes the bound load-proof (§3) and keeps the "due" detection consistent with the
collision-prevention reservation.

### 4.5 Drain / panic

`TimingModel::execution_units_drained()` / `pipeline_drained()` must treat a non-empty divide
FIFO as "not drained." On panic flush, the FIFO is reset like the other divide-unit Regs.

---

## 5. Delta from the current branch

| | Item |
|---|---|
| **Revert** | `is_variable_latency()` → LDST only |
| **Revert** | `compute_issue_to_writeback_offset(DIVIDE)` → `kDivideLatency + 2`; re-include DIVIDE in `compute_writeback_bitmap_len()` |
| **Revert** | scheduler: re-add bitmap reservation for DIVIDE at issue |
| **Remove** | `DivideUnit::consumed_this_cycle_` + winner-exemption in `commit()` |
| **Remove** | arbiter 3-tier `winner`/divide-preempt path + `divide_writeback_preempted_cycles` (replace, see §9) |
| **Keep** | `compute_iterations` (leading-zero-skip) + `div_dividend` plumbing |
| **Keep** | scheduler busy-wire gate + `kDivideTravelWindow = 3` (but `current_busy` = compute-only) |
| **Add** | completion FIFO in `DivideUnit` (depth 34) with per-entry `slots_until_due` |
| **Add** | `DivideUnit::current_writeback_due()` (+ `ExecutionUnit` interface extension) |
| **Add** | arbiter opportunistic-drain + due-drain logic |
| **Add** | stats: opportunistic-early-drain count, FIFO max-occupancy, divide drain-latency |

---

## 6. New data structure: completion FIFO

- Backed by the project's `RegFifo` (double-buffered, panic-flushable; same family as the
  LD/ST addr-gen FIFO) so it obeys the seed/evaluate/commit discipline and the writeback-stall
  freeze uniformly.
- Element: `struct CompletedDivide { WritebackEntry result; uint32_t slots_until_due; };`
- Depth: **`kDivideCompletionFifoDepth = kIssueToWritebackOffset[DIVIDE]`** (= 34). Sized to the
  proven bound; `assert(!full())` on push.
- Ordering: strict FIFO (issue order). Front is always the earliest reserved deadline → serves
  both due-drain and the agreed opportunistic ordering with one structure.

---

## 7. Cross-stage signal discipline (Principle 6)

- **`current_writeback_due()` (unit → arbiter):** a REGISTERED read of the unit's committed
  FIFO front; the arbiter runs first in the evaluate sweep and reads committed state — same
  shape as the existing `current_has_result()` edge. No new backward edge.
- **`slots_until_due` decrement:** internal carry-forward Reg, gated on `!writeback_stall`
  (logical time). No cross-stage exposure beyond the two accessors.
- **Bitmap reservation:** unchanged scheduler-internal mechanism (already discipline-compliant
  in the original design).
- Run `tools/lint_timing_naming.py` (CTest `timing_naming_lint`) and keep
  `signal_diagram_ast_snapshot` green; the unit→arbiter edge already exists, so the diagram
  should be unchanged except for the new accessor name.

---

## 8. Phased implementation

1. **Scheduler revert (bitmap reservation).** Re-add DIVIDE to the offset table /
   bitmap-length / issue-time reservation. Keep the busy-wire + travel-window gate; change
   `current_busy` consumption to compute-only once §3 lands. Build only.
2. **Divide unit FIFO.** Replace `result_buffer_` with the completion FIFO; push on finish with
   `slots_until_due`; decrement on logical cycles; add `current_writeback_due()`; remove
   `consumed_this_cycle_`. Derive and document the `slots_until_due` seed (R1).
3. **Arbiter.** Revert `is_variable_latency` to LDST-only; implement the 3-level lattice
   (load > reserved-fixed-incl-due-divide > opportunistic-divide). Wire scoreboard clear to the
   actual drain.
4. **Drain/panic + stats.** FIFO counts toward `pipeline_drained`; reset on flush; add the §9
   counters.
5. **Docs + tests** (§10, §11), then validation gates (§13).

---

## 9. Stats / counters (`stats.h`, `stats.cpp`, `trace_and_perf_counters.md`)

- **Remove** `divide_writeback_preempted_cycles` (divide no longer preempts).
- **Add** `divide_opportunistic_drain_count` — divides that drained before their reserved slot.
- **Add** `divide_reserved_drain_count` — divides that drained at the reserved slot (fallback).
- **Add** `divide_completion_fifo_max_occupancy` — high-water mark (validates the §3 bound at
  runtime; expected ≤ 34, typically ≪ 34).
- Loads preempting a *due* divide reuse the existing fixed-writeback-preemption accounting (the
  divide is a fixed writeback now); keep `fixed_writeback_preempted_cycles` and update its
  comment to include the due-divide case.

---

## 10. Documentation sync (hard gate — same commit)

- `gpu_architectural_spec.md`: §4.6 divide unit (decoupled compute/writeback; reserved slot at
  max + early-drain FIFO; no preemption), §4.7 arbitration (revert to load>fixed with the
  divide FIFO as a reserved fixed writeback + opportunistic-drain rule; remove the divide tier),
  the offset table (DIVIDE back to a reserved `34`), §4.3 structural hazard (compute-only busy
  gate + travel window), and the completion-FIFO + depth-bound description.
- `perf_sim_arch.md`: `DivideUnit` (FIFO, `current_writeback_due`), `writeback_arbiter`
  (lattice), `warp_scheduler` (bitmap reservation re-added), the new FIFO/struct.
- `trace_and_perf_counters.md`: the §9 counter changes.
- `timing_reference_traces.md`: re-derive A3/A4/A7/A8 for the new model. **A4 changes again** —
  the WAW dependent now wakes at the divide's *actual* drain (opportunistic, likely the
  reserved slot in a 1-warp trace with an idle port → could be as early as the early-exit
  finish, or the reserved slot if the port modeling defers it). Hand-derive carefully; this is
  the independent yardstick (R3).
- `README.md` / `onboarding.md`: no change expected (no new top-level dir / CLI / benchmark).

---

## 11. Test plan (test-author, adversarial vs spec)

- **Bound verification (headline):** construct a stream of back-to-back 1-iteration divides
  (small dividends) across multiple warps with the writeback port kept busy by loads, and
  assert `divide_completion_fifo_max_occupancy ≤ 34` and that the FIFO never reports full / never
  stalls issue. Include a variant with sustained load preemption to exercise the freeze
  coupling.
- **Guarantee:** every issued divide writes back exactly once, and no later than its reserved
  slot (in logical time). No double-writeback, no dropped result.
- **Opportunistic drain:** a divide that finishes early into an idle port drains early
  (scoreboard clears early → dependent wakes early); the `divide_opportunistic_drain_count`
  increments.
- **Reserved fallback:** with the port saturated, a divide drains at its reserved slot;
  `divide_reserved_drain_count` increments.
- **No divide-induced stall:** a divide finishing the same cycle a fixed unit retires does
  **not** assert the writeback stall (divide waits in the FIFO instead of preempting). Contrast
  with the current branch's behavior.
- **Load-preempts-due-divide:** still asserts the global stall (freeze) and the divide drains
  the next unfrozen cycle — exactly once.
- **Drain ordering:** with two buffered divides, the earlier-issued (front) drains first into
  an opportunistic slot.
- **Reference traces:** update A3/A4/A7/A8 with shown hand-derivations (R3).
- **R1 seed:** a focused test pinning `slots_until_due` so an off-by-one in the seed (drain one
  cycle early/late vs the reserved slot) is caught.

---

## 12. Deferred decisions / open risks

- **R1 — `slots_until_due` seed (must nail in Phase 2).** The seed must make the front "due"
  exactly on the reserved bitmap slot, in logical time, given the `offset`/`k` accounting in
  `kIssueToWritebackOffset[DIVIDE] = (kDivideLatency − 1) + 3`. Derive cycle-by-cycle and
  validate against `timing_reference_traces.md`; if ambiguous by ±1, pick the **safe** (drain
  no later than reserved) value and document.
- **R2 — release the reserved slot on early drain (v2).** Deferred per decision: not released
  in v1 (wasted slot is self-healing). v2 could clear the future bitmap bit to raise issue
  throughput, at the cost of a bitmap-clear path + new correctness surface.
- **R3 — reference-trace yardstick.** A4 (and possibly A7) move again; re-derive by hand, do
  not back-fit to the simulator.
- **R4 — multiple divide units (future).** The bound is issue-rate-limited (≤ 1 divide/cycle),
  so it survives widening the unit; only the compute-stall behavior changes. Out of scope here.
- **R5 — interaction with `compute_iterations` clamp.** `slots_until_due` derivation assumes
  `k ∈ [1, 32]`; confirm the clamp and the seed agree at both ends (k=1 earliest, k=32 = the
  reserved slot itself → `slots_until_due == 0` at push, i.e. a worst-case divide drains exactly
  at its reserved slot with no opportunistic window — sanity check this degenerate case).

---

## 13. Validation gates (multi-agent workflow)

1. Build clean; `timing_naming_lint` + `signal_diagram_ast_snapshot` green.
2. Full regression 100% (stale-expectation updates are part of the change).
3. Bound-verification test (§11) green, including the FIFO max-occupancy assertion.
4. A/B vs `0c084a1` (clear the bench_compare history first): expect divide-induced stalls
   gone (fewer `*_preempted` / stall cycles vs the current branch), softmax_row throughput ≥
   the leading-zero-skip number, no regression elsewhere.
5. Consolidation review (opus) — net diff likely ≥ 200 lines / ≥ 5 files.
6. Single atomic commit (impl + spec + docs + tests) per the doc-sync gate.
