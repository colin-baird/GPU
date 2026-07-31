# partitioned-sniffing-quasar — TMEM row-parity banking: sim RMW realignment + the `tensor_mem` RTL unit

> **Status: CLOSED — executed and landed in commits `969e704` (sim) and `23d6052` (RTL), both 2026-07-30.**
>
> **This file is a RETROACTIVE RECONSTRUCTION, landed 2026-07-30 — it is not the
> original plan text.** The plan was written, executed, and closed inside a
> session-local plan directory and was never copied into the repository; the
> original file is lost (`git log --all -- '*quasar*'` is empty, confirmed by the
> 2026-07-30 doc-alignment audit, `audit_findings/README.md` H1). It is
> nevertheless cited by path in commit `23d6052`'s message and by name in
> `resources/project_status.md` (the prefill progression and Verdict Register
> rows), so the citation had to be made resolvable. Landing it is item 1 of
> Phase 0 of [`briskly-orchestrating-oriole.md`](../briskly-orchestrating-oriole.md).
>
> **What is evidence and what is reconstruction.** Everything in §§1–3 and §5–§7
> is derived from primary sources in the repository: the two commit messages and
> their diffs, `resources/gpu_architectural_spec.md` §§2.2.1/3/4.3/4.6.1/7.1/8,
> `resources/fpga_resource_budget.md`, `rtl/core/tensor_mem.sv`'s header, and
> `resources/project_status.md`. The **phase structure in §4** is attested only
> in part: commit `23d6052` states outright that it implements "the plan's
> Phases 3-5", which pins the RTL phases as three and pins them as 3, 4, 5. The
> earlier phases are **inferred** from the content of `969e704` and are labelled
> as such; where the original intent is unknowable this document describes what
> *shipped* and says so. Nothing here reconstructs a rationale the sources do
> not carry.
>
> **Path note.** The two citations above point at
> `project-plans/partitioned-sniffing-quasar.md`; because the plan is closed the
> file lands in `project-plans/archived/` per the repo convention (`archived/` =
> closed plans). Those citations resolve one directory down.

---

## 1. Context

Before this plan, `/rtl/` held exactly one core unit: `tensor_array` (the
column-flow systolic array, 3-stage MAC pipeline adopted mainline in `516bc07`,
fit-confirmed 112/112 DSP at +0.338 ns), over the `prim_mult8_s_p2` wrapper and
`pipe_delay`. The sim had just been realigned to that array's RTL-true latency
in `ad56208` (`S+33` → `S+51`). **TMEM was the next unit to bring up, and it had
no RTL and no storage wrapper to build on** — `rtl/prim/` had no RAM wrapper at
all.

Designing it exposed a **port budget the spec had never accounted for**
(`969e704`): `TMMA` is `+=`, so the array's writeback is not a plain write but a
**read-modify-write** — for each output row leaving the array, read the row's
old value, add the 16 new products, write the sum back. That consumes **1R + 1W
on every drain cycle by itself**, which is the entire port budget of a
simple-dual-port BRAM, leaving `TMEMRD` **no port at all**. The M10K's true
dual-port mode caps at ×20 width (Cyclone V handbook; the budget doc's older
"×16" claims were wrong and were corrected in the same effort), so **ports
cannot be bought** — banking is the only fix.

The spec's older §7.1 reading — "1R1W banks" — had counted only `TMEMRD`'s read
and the orchestrator's write, and so under-budgeted the ports by the whole
accumulate read. Two things therefore had to change *before* any `tensor_mem`
RTL could be written honestly:

1. **TMEM had to be banked by row parity** — two simple-dual-port
   `tmem_rows/2 × 32` slices per column, even rows in one, odd rows in the
   other. A `TMMA` drain walks consecutive rows one per cycle, so the accumulate
   read alternates slices strictly, and each slice then carries exactly 1R + 1W.
2. **The RMW is a pipeline, and it lengthens `TMMA` completion.** Completion had
   to move again, `S+51` → `S+54`, one realignment after the array's.

And one architectural question had to be answered rather than assumed: **where
the residual `TMEMRD`-vs-accumulate port conflict is resolved.**

## 2. Goals

- Model the row-parity-banked TMEM in the simulator **before** committing it to
  RTL, so the RTL unit has a sim mirror to be checked against (the standing
  "timing models match the target RTL" discipline).
- Re-derive `TMMA` completion under one **uniform rule** rather than a
  per-op-class table, and pin the new constant as a `SimConfig` knob so a future
  re-timing is a config change, not a model edit.
- Resolve the `TMEMRD` port conflict **without** making `TMEMRD` a
  variable-latency op — no ALU hold, no variable writeback-slot reservation, no
  new dispatch plumbing.
- Ship `rtl/prim/prim_ram_sdp.sv`, the tree's **first storage wrapper**, to the
  full four-artifact wrapper discipline of `rtl/CLAUDE.md` — every banked
  structure in the design (SMEM, GPRF, L1, IMEM) is to be built from it.
- Ship `rtl/core/tensor_mem.sv` to ladder rungs L0/L1 and, physically, L4.
- Keep every bit-exact gate bit-exact. This is a *timing* realignment; no
  architectural values may move.

**Locked decisions** (all attested by the shipped state):

| Decision | Where it is recorded |
|---|---|
| Row-parity banking, 2 slices per column, **not** a depth cascade | spec §7.1 "RTL obligation"; `fpga_resource_budget.md` "Planned physical organization" |
| `tmem_rmw_pipeline_depth = 3`, **odd is load-bearing** (puts the RMW's own read and write on opposite parities every cycle, so the accumulate path never contends with itself) | spec §4.6.1 "Provenance of the constants"; `config.h:109` |
| Uniform completion rule: a TMEM-writing op completes **the cycle its final TMEM write is presented** (`TMEMLD`/`TMEMZ` already obeyed it — start+1, unchanged) | spec §4.6.1 |
| The `TMEMRD` conflict is resolved at **issue**, not execute | `969e704`; spec §4.3 / §7.1 — see the as-built postscript, this was a deviation |
| 4-way (halves × parity) banking **rejected** | `969e704`; `fpga_resource_budget.md`; `project_status.md` Verdict Register |

## 3. Non-goals

- No change to array throughput or cadence. `L` and `R` are pipeline
  fill/drain terms; steady state stays **16 cycles/tile / 256 MAC/cyc**.
- No orchestrator RTL. `tensor_mem`'s producer is a testbench here; the real
  orchestrator is `briskly-orchestrating-oriole`'s subject.
- No SMEM/GPRF/L1/IMEM RTL, even though `prim_ram_sdp` is the wrapper they will
  all use.
- No sim-side ladder rungs L2 (workload trace replay) / L3 (lockstep cosim) —
  they need the sim-side boundary-capture harness that does not exist. (This
  became a debt; see §7.)

## 4. Phases

> **Attestation.** Only the grouping "Phases 3-5 = the RTL work, landed as one
> commit" is attested (`23d6052`). Phases 0–2 below are **inferred** from the
> content of `969e704` and are a description of what shipped, in the order it
> must have been done, not a recovered plan text.

### Phase 0 (inferred) — spec: the port budget, the banking, the constant

Rewrite the affected spec sections *first*, since the port-budget finding
invalidates existing text rather than extending it:

- **§7.1** — the "RTL obligation — row-parity banking, and the accumulate RMW
  that forces it": the RMW's 1R+1W, the two-slices-per-column split, the
  odd-depth requirement, `TMEMRD` arbitrating and **losing**, and the
  terminology guard separating the *physical* row parity from §9.1's *software*
  accumulator parities (two unrelated senses of the word, and the banking is
  invisible to the software convention).
- **§4.6.1** — completion re-derived from the uniform rule; "Provenance of the
  constants" separating the RTL-measured terms (`2·array_dim`,
  `tensor_mac_pipeline_depth`) from the then-unfitted designed pin
  (`tmem_rmw_pipeline_depth`).
- **§4.3** — the new `WAIT_TMEM_PORT` structural gate bullet.
- **§2.2.1 / §3 / §8** + appendices — knock-on edits.

### Phase 1 (inferred) — sim: the RMW pipeline and the new completion offset

- `SimConfig::tmem_rmw_pipeline_depth` (default 3), a peer knob of
  `tensor_mac_pipeline_depth`.
- `tmma_completion_offset() = array_dim + array_latency() + rmw_depth` = **S+54**
  at the defaults; `TMEMLD`/`TMEMZ` stay `start + 1` (they overwrite, so they
  perform no accumulate read and claim no accumulate read port).
- `TensorUnit::accumulate_read_parity(t)` — the row parity of the accumulate
  read active at absolute logical cycle `t`, derived from committed schedule
  state. This is the primitive everything in Phase 2 is built on.

### Phase 2 (inferred) — sim: the `TMEMRD` parity issue gate, counters, tests, measurement

- `TensorUnit::current_tmemrd_port_conflict(row_parity, cycles_ahead)` — the
  REGISTERED status read the scheduler polls.
- `WarpScheduler`: `kTmemrdExecuteLookahead = 2` (the two REGISTERED forward
  edges issue → operand collect → ALU execute), `resolved_tmem_row()` shared
  with the observation-only hazard checker so the two cannot disagree about
  which row is meant, and the gate itself placed **after** the combined issue
  gate so its counter only ever counts an otherwise-ready candidate.
- New `SchedulerIssueOutcome::TMEM_PORT_PARITY`, `WarpRestReason::WAIT_TMEM_PORT`,
  `Stats::tmemrd_parity_gate_cycles`.
- `TraceEvent::tensor_row` / `TensorOp::effective_row` carry the
  **issue-resolved** row — explicitly "what an RTL FIFO entry must carry"
  (`969e704`), i.e. sim work done for the RTL's benefit.
- New `sim/tests/test_tmem_parity_gate.cpp` (6 cases: the alternating block
  window; the two-cycle seam between abutting `TMMA` windows; `cycles_ahead`
  shifting the query by exactly that much; deferral inside a live window; the
  bound holding with a competing warp; the gate's own trace rest reason), plus
  re-pins in the four affected test files.
- Docs sweep: `timing_reference_traces.md` Group E re-derived (E1 62 → 65),
  `trace_and_perf_counters.md`, `perf_sim_arch.md`, `onboarding.md`'s "ungated"
  language reconciled, `CLAUDE.md` pins re-pinned.

### Phase 3 (attested) — `rtl/prim/prim_ram_sdp.sv`, the first storage wrapper

Simple-dual-port RAM (1W + 1R, one clock, `OUTPUT_REG` selecting a 1- or
2-cycle read), to the full four-artifact wrapper discipline:

- The M10K inference template **is** the behavioral model, so artifacts 1 and 2
  cannot diverge.
- Artifact-4 semantics sourced from **CV-52002 / UG-01068 with section
  citations**: mixed-port read-during-write **UNDEFINED at the wrapper
  boundary**, power-up all-zero, and TDP capping at ×20 so any structure wider
  than that must bank.
- Own TB (`rtl/tb/prim_ram_sdp/`), and its own fit probe.

### Phase 4 (attested) — `rtl/core/tensor_mem.sv`

2 row-parity slices × 32 columns over `prim_ram_sdp`, plus:

- the **depth-3 accumulate RMW**: read address presented → CE-gated fabric
  capture of the RAM `q` → 16 wrapping-INT32 adds → write presented, with
  completion firing at the write-present cycle = **S+54**;
- **`TMEMRD` lose-arbitration** (`rd_stall`) — defense-in-depth behind the §4.3
  issue gate, not a live timing path;
- the §7.1 row clamp and the §6.6 zero sweep;
- `tensor_array`'s stall-freeze idiom, which is correctness-critical here rather
  than cosmetic: on a stalled cycle `tensor_array` *holds* `out_row_valid_q`
  high, so an unfrozen `tensor_mem` would accumulate the same row twice.

Verification: SVA + bind (`rtl/formal/tensor_mem_{sva,bind}.sv`); a unit TB
against the `FunctionalTensorMemory` oracle (~336k assertions, stall storms,
both x-assign modes); and an **array+TMEM cluster TB** wiring the shipped
`tensor_array` into `tensor_mem`, pinning completion at exactly S+54 on every
tile including under stalls, and the invariant that **gate-obeying `TMEMRD`
traffic never sees `rd_stall`** — with a gate-*violating* positive control so
the invariant cannot pass vacuously.

### Phase 5 (attested) — fits, budget re-base, closeout

- Probe **P5** (`rtl-ram-sdp`, one `prim_ram_sdp` 256×32 at `OUTPUT_REG=1`):
  does a 256×32 SDP array really land in *one* M10K at 100% fill, and does the
  block's own output register close 150 MHz? This is the per-instance unit the
  entire M10K audit multiplies.
- Probe **P6** (`rtl-tensor-mem`, the whole unit: 64 slices + RMW datapath):
  does the unit close 150 MHz through the 16 fabric INT32 adders, and what does
  it actually cost?
- Budget ledger re-based, `expected.json` pinned to fit truth, the observed
  mixed-port RDW mapping recorded in the wrapper header (while the *contract*
  stays UNDEFINED), and the stale TDP-×16 claims corrected to ×20.

## 5. Verification (as run)

- **Sim:** full Catch2 suite; `969e704` records **25/25** with every bit-exact
  gate holding (real weights, argmax 262 unchanged).
- **Cycle-neutrality control:** benches with no tensor ops moved **exactly 0**
  cycles — the check that the realignment touched only the tensor path.
- **RTL:** `rtl_lint_*` / `rtl_yosys_smoke_*` / `rtl_tb_*` all green (**31 rtl
  CTests**), plus the full suite minus the long real-weight gates (covered by
  the manual flagship runs in the preceding commit).
- **Physical (tier 2):** probes P5 and P6, submitted *and* harvested within
  `23d6052`.
- Evaluation axes per rule 6: the RTL phases are judged on gate pass /
  resources / Fmax; `bench_compare` is not applicable to them.

## 6. Results

**Sim (fixed backend, real weights, everything bit-exact, argmax 262):**

| Workload | Before | After | Δ |
|---|---|---|---|
| Real prefill T=64 | 43,780,355 | **43,681,312** | −99,043 (**−0.23%**) |
| Real decode step, B=16 | 16,806,796 | **16,840,601** | +0.20% (attention +0.53%/step) |

The prefill result is a **net win, and the direction is the interesting part**:
the gate *costs* cycles locally but hands the freed issue slots to other warps —
including the warp-specialized steering warp — on a machine that is issue-bound
at ~0.66 IPC. The decode regression is the mirror image: short drained runs
concentrate the +3-cycle latency term where there is nothing to hand the slot
to.

The deferral itself is nearly free: **8 skipped turns cost +3 machine cycles in
total**.

**Physical:**

| Probe | Result |
|---|---|
| P5 `prim_ram_sdp` 256×32, `OUTPUT_REG=1` | **1 M10K / 0 DSP**, 17 ALM / 51 regs, slack **+3.55 ns** |
| P6 `tensor_mem` (64 slices + RMW) | **52 M10K / 0 DSP**, 3,139 ALM / 4,167 regs, slack **+0.534 ns**, 150 MHz closed |

Budget total re-based ≈222 → **≈210 of ≈557 M10K (≈38%)**.

**Verdict recorded:** 4-way (halves × parity) banking **rejected** — 128-row
slices only half-fill an M10K, so the same capacity would cost 128 blocks
(**+64**) for a conflict-freedom the issue gate already delivers. Kept as a
data-driven fallback with an explicit reopen trigger: sustained growth in
`tmemrd_parity_gate_cycles`.

---

## 7. As-built postscript — deviations discovered during execution

Each item below is a place where the shipped result differs from what the plan
(as far as the surviving evidence shows) set out to do. This list is mandated by
`briskly-orchestrating-oriole.md` Phase 0.

### 7.1 The `TMEMRD` conflict is resolved by a **skip-at-issue gate**, not by stalling at execute

The natural design — and the one the RTL arbiter still physically implements —
is **execute-stage arbitration**: `TMEMRD` requests the read port of its row's
parity, loses to the accumulate read, and stalls. Execution replaced that with a
**pre-issue gate**. `969e704` states it directly: *"TMEMRD conflicts are resolved
at ISSUE, not execute."*

The argument is that the drain-read schedule is **deterministic tens of cycles
ahead**, so nothing needs to be discovered at execute time: a `TMEMRD` candidate
whose resolved row parity equals the parity the drain will read **two cycles from
now** is simply held ineligible this cycle, and the scheduler issues other work
(spec §4.3). The payoff is that `TMEMRD` stays an ordinary ALU-path op —
`969e704`'s own enumeration of what the stall-at-execute design would have cost
reads as the list of things avoided: *"no ALU hold, no variable writeback slot,
no dispatch plumbing"*, with the fixed 1-cycle execute latency and the offset-3
bitmap slot unchanged.

The execute-stage arbiter survives in RTL as **defense-in-depth**, not as a live
timing path: spec §7.1 calls it exactly that, `tensor_mem.sv`'s header repeats
it, and the cluster TB pins the standing invariant that gate-obeying `TMEMRD`
traffic never sees `rd_stall`. Spec §7.1's line *"a hypothetical execute-stage
arbitration loser would therefore wait at most 2 cycles"* is the fossil of the
superseded design — it survives only to state a bound, in the subjunctive.

### 7.2 The two-bounds correction — deferral is bounded by the **drain window**, not by the 2-cycle port bound

`969e704` flags this as a mid-execution correction in so many words: *"Two
bounds, which earlier drafts conflated (spec 7.1 now states both)."*

- **(i) The port-conflict bound is 2 cycles.** Within a drain the blocked parity
  alternates every cycle, and back-to-back tiles' accumulate windows abut without
  overlapping, so the blocked-parity map never holds one parity for more than two
  consecutive cycles — exactly two only at a window seam, where one tile's last
  accumulate row and the next tile's first land on the same parity.
- **(ii) The issue-deferral bound is *not* 2 cycles.** The scheduler's
  round-robin selection shares a **period-2 rhythm** with the parity alternation,
  so a gated `TMEMRD` can be skipped on *every one of its turns* until the drain
  window ends. The correct bound is the **remaining accumulate window** — at most
  `tensor_array_dim` cycles per in-flight `TMMA` drain.

The distinction is load-bearing enough that it is now stated in three places
(spec §4.3, spec §7.1's "Two distinct bounds — do not conflate them", and
`project_status.md`'s standing caveat, which adds the instruction *"Never write
'at most 2 cycles' about the deferral"*), and it is pinned by two of the six
cases in `test_tmem_parity_gate.cpp` (the two-cycle seam case, and the
"deferral stays inside the window with a competing warp" case). The measurement
that made it a non-issue in practice — 8 skipped turns → +3 machine cycles — was
taken to close this question.

### 7.3 `OUTPUT_REG=0` plus unit-owned fabric capture registers

The slices were expected to use the wrapper's own output register (that is the
form P5 was probed in, at `OUTPUT_REG=1`, and it closes timing with +3.55 ns to
spare). They ship at **`OUTPUT_REG=0`** with a unit-owned CE-gated fabric
register as each read path's second stage instead. `23d6052`: *"the wrapper's
internal output stage has no clock enable and would drop a datum under
back-to-back reads + a writeback-stall freeze."*

This is a direct consequence of `tensor_mem`'s stall-freeze obligation: every
register in the unit CE-gates on `tick_en = !stall`, and a register that cannot
be clock-enabled cannot participate. The cost is **+1,536 fabric FF** (512-bit
accumulate capture + 1,024-bit `TMEMRD` capture) with M10K count unchanged, and
P6 is recorded in the budget as the tree's *first `OUTPUT_REG=0` datapoint*.

### 7.4 The **orchestrator**, not `tensor_mem`, owns the two-cycles-ahead parity status

The issue gate needs to know which parity the drain will read two cycles from
now. The unit that owns the memory cannot answer: `tensor_mem` **sees rows only
as they arrive and cannot honestly look ahead**. Spec §4.3 was therefore written
to place the lookahead with the unit that owns the stream schedule — *"the
**orchestrator** publishes the two-cycles-ahead drain-read parity as a
**REGISTERED status signal** the issue stage reads … the TMEM unit itself only
sees rows as they arrive and publishes nothing"* — and `tensor_mem.sv`'s header
carries the same statement in bold from the other side of the boundary.

The consequence is that quasar could not close the loop: the status signal's
producer is a unit that does not exist yet. It ships in this plan as a *sim*
predicate (`TensorUnit::current_tmemrd_port_conflict()`), and the RTL obligation
is handed forward — `briskly-orchestrating-oriole.md` Phase 3d takes it, as a
pure function of the sequencer's stream counters plus the fixed exit/RMW
offsets, lockstep-checked against the sim predicate including across stall
storms.

### 7.5 The TMEM fit landed at **52 M10K, not the 64 first estimated**

The budget's per-instance geometry priced the unit at 64 blocks — 64 slices of
256×32, one M10K each, 100% filled, and P5 had *confirmed* the 1-block figure
standalone. P6 came back at **52**. `23d6052`: *"the unit maps to 52 M10K, not
the audited 64 — the fitter packs same-control slices (identical addr/enables per
(parity, half) group) across the ×40 block boundary, 13 blocks per 16-column
group."*

Each slice is still its own 256×32 SDP `altsyncram`; what the estimate missed is
that in context the fitter packs *same-control* instances into shared physical
blocks. The budget doc records this as **the mult-packing story in reverse**: on
the DSP side (probe P4) in-context packing came out *worse* than the geometry
estimate and refuted it; here in-context packing came out *better*. The lesson
recorded is the same one either way — the per-instance geometry rule is an
estimate, and only a fit in context is truth. `expected.json` was re-pinned to
the fit, and the budget total re-based ≈222 → ≈210.

### 7.6 The work landed in **two commits, not the three the plan sketched**

**Partially grounded — read the caveat.** What the evidence *does* support:
`23d6052`'s message says it implements *"the plan's Phases 3-5"*, so three
distinct plan phases landed in a single commit, and the sim-side phases landed
in a single commit before it (`969e704`) — a two-commit landing over at least
five phases.

The specific collapse the evidence points at is the **fit harvest**. The
standing tier-2 discipline in `rtl/CLAUDE.md` is that a fit is asynchronous:
a changeset lands with a `SYNTH-PENDING` entry in `UNTESTED.md` and the fit is
harvested later, in its own commit. `23d6052` calls out the departure with
deliberate emphasis — *"Fit probes P5/P6 submitted **AND** harvested this
changeset"* — and `UNTESTED.md` carries no `SYNTH-PENDING` entry for either
probe, consistent with the harvest never having been deferred. The remote
Quartus worker being available in-session is the plausible reason a planned
third (harvest) commit was folded in, and it is why spec §4.6.1 still describes
`tmem_rmw_pipeline_depth` as *"a designed RTL pin awaiting its fit … fit/STA
confirmation pending — SYNTH-PENDING"*: that sentence was written for the
two-commit world the plan expected and the harvest overtook it.

**What the evidence does *not* support** is the literal claim that the original
plan document sketched exactly three commits. The plan file is gone, no
surviving source enumerates its intended commit boundaries, and the "three" in
the oriole Phase-0 instruction is itself unattributed. Treat §7.6 as: *five-plus
phases landed as two commits, with the fit harvest demonstrably folded into the
RTL commit rather than following it.*

---

## 8. Obligations left open at closeout

Carried forward, and all of them enumerated in
[`briskly-orchestrating-oriole.md`](../briskly-orchestrating-oriole.md)'s Context:

- **Ladder debt.** Both shipped core units (`tensor_array`, `tensor_mem`) sit at
  **L0/L1/L4**. **L2** (workload trace replay) and **L3** (lockstep cosim) are
  owed, because the sim-side boundary-capture harness `rtl/CLAUDE.md` assumes
  was never built. The array+TMEM cluster TB is hand-driven and stands in for an
  orchestrator that does not exist.
- **The parity-status producer.** Per §7.4, the orchestrator owes the §4.3
  two-cycles-ahead drain-read parity status.
- **The FIFO record.** `TensorOp::effective_row` landed sim-side specifically so
  an RTL command-FIFO entry can carry the issue-resolved row; the RTL FIFO that
  consumes it is oriole's Phase 2/3a.
- **Per-warp in-order completion is now load-bearing for correctness**, not an
  ordering convenience — a `TWAIT imm=N` release *infers* retirement from it
  (spec §4.6.1's RTL obligation). It is an adversarial L1 target for the
  orchestrator, not a free property.
- **The cluster invariant.** "Gate-obeying `TMEMRD` traffic never sees
  `rd_stall`" should graduate from a synthetic-TB check to a standing
  replay/cosim check.
- **`resources/rtl_arch.md` is still (planned)** — `23d6052` explicitly carries
  the per-file-map obligation for `tensor_mem.sv`, `prim_ram_sdp.sv`, and the
  two new TB directories forward rather than discharging it. Oriole Phase 5
  takes it.
