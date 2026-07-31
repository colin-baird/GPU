# briskly-orchestrating-oriole — TENSOR orchestrator RTL: harness-first bring-up to the tensor cluster

**Status: PLANNED — not started.** Written 2026-07-30, immediately after
`partitioned-sniffing-quasar` (sim TMEM RMW realignment + `tensor_mem` RTL,
commits `969e704` + `23d6052`).

## Context

What exists in `/rtl/` after quasar: `tensor_array` (shipped 3-stage MAC
mainline, entry→commit 35, fit-confirmed 112/112 DSP / +0.338 ns) and
`tensor_mem` (row-parity TMEM, depth-3 accumulate RMW, TMEMRD
lose-arbitration; fit-confirmed 52 M10K / +0.534 ns), over the fit-proven
wrappers `prim_mult8_s_p2` and `prim_ram_sdp`, plus `pipe_delay`. Both core
units sit at ladder rungs **L0/L1/L4** — L2 (workload trace replay) and L3
(lockstep cosim) are owed, because the Phase-0 sim-side harnesses mandated
by `rtl/CLAUDE.md` were never built. An array+TMEM cluster TB exists but is
hand-driven, standing in for the orchestrator.

The next unit is the **tensor orchestrator** (spec §4.6.1): command FIFO,
operand staging buffer + SMEM streamer, stream sequencer, drain-side
descriptor tracking, completion serialization. It is the first unit whose
correctness IS a schedule, so hand-derived TB stimulus is structurally
insufficient — the harness debt gates this unit in a way it did not gate
the datapath units. **The plan is therefore harness-first.**

Obligations inherited from quasar that this plan must discharge:
- The orchestrator **owns the §4.3 two-cycles-ahead drain-read parity
  status signal** (tensor_mem cannot look ahead; spec §4.3 now says so).
- The FIFO record carries the **issue-resolved effective row**
  (`TensorOp::effective_row` landed sim-side for exactly this reason).
- **Per-warp in-order completion is load-bearing** (wait_group `TWAIT
  imm=N` infers retirement from it, spec §4.6.1) — an adversarial L1
  target, not an ordering convenience.
- The cluster-level invariant "gate-obeying TMEMRD traffic never sees
  `rd_stall`" graduates from a synthetic TB check to a standing replay /
  cosim check.

The authoritative boundary inventory for everything below is
`resources/timing_discipline.md` rows **7** (opcoll→unit dispatch pull),
**16** (global writeback-stall freeze), **21a/21b** (SMEM ownership
handshake; scheduler FIFO-occupancy gate), **22** (backward completion
decrement) — plus the new array→TMEM edge quasar created.

## Principles

1. **Harness before unit.** No orchestrator RTL lands before the capture +
   replay + lockstep infrastructure exists and has been proven on the two
   units already shipped (which retro-clears their L2/L3 debt).
2. **Control-plane capture, oracle-supplied data.** The timing model moves
   no data bytes, so boundary records are control/timing records; replay
   drives operand bytes from a seeded deterministic generator and checks
   values against the existing functional oracles (`execute_tmma_tile`,
   `FunctionalTensorMemory`). Timing from trace, values from oracle.
3. **Sub-unit ladders, then the cluster ladder.** Four orchestrator
   sub-units each climb L0–L4 (SMEM TB-stubbed), then the cluster
   (orchestrator + tensor_array + tensor_mem) repeats the ladder at its
   outer edges.
4. **Spec is the contract.** Any place the sim's TensorUnit and spec
   §4.6.1 are found to disagree during lockstep bring-up is flagged to the
   user, not resolved unilaterally.
5. Staffing per standing preference: implementation by subagents,
   mechanical gates by validation runs, orchestrator (Fable) reviews the
   sensitive steps — the capture schema, the FIFO show-ahead contract, the
   sequencer beat contract, and the parity-status lookahead.

## Phase 0 — housekeeping + boundary-capture schema (sim-side only)

- **Land `project-plans/partitioned-sniffing-quasar.md`.**
  `resources/project_status.md` (the prefill progression and verdict
  register) and commit `969e704`'s message reference it by path, but the
  file was never copied into the repo (it lived in the session plan
  directory). Land it with an
  **as-built postscript** covering the deviations discovered during
  execution: skip-at-issue gate replacing the stall-at-execute design, the
  two-bounds correction, `OUTPUT_REG=0` + fabric capture registers, the
  orchestrator owning the parity status, 52-not-64 M10K, and the two-commit
  (not three) landing.
- **Define the TENSOR boundary record schema** from the row inventory.
  Record streams, all timestamped in TensorUnit logical cycles:
  - `OP_ACCEPT` {cycle, type, warp, effective_row, tmma_hi, a_base,
    b_base} — row 7's dispatch pull at the orchestrator's accept.
  - `SMEM_EVENT` {cycle, kind ∈ grant_request/acquire/release, fill_read,
    tmemld_burst, base} — row 21a.
  - `TMEM_WRITE` {cycle, row, half, last} / `TMEM_OVW` {cycle, row} — the
    quasar array→TMEM edge (write-present cycles).
  - `COMPLETION` {cycle, warp, type} — row 22.
  - `STALL` {cycle} — row 16's frozen real cycles, recorded so replay can
    re-inject the exact freeze pattern (records above are logical-time;
    the stall stream maps logical→real).
- **Implement the dump**: `--tensor-boundary-trace=<path>` (peer of
  `--trace-file` in the CLI table), observation-only instrumentation in
  the timing model (the TmemHazardTracker precedent: no Reg/Wire, no
  timing effect, stall-idempotent counting).
- **Forcing-function rule applies**: any boundary that cannot be expressed
  as one of these wire-level records indicates an unfinished
  `timing_discipline.md` boundary — finish that refactor first rather
  than bending the schema.
- Gates: dumps byte-identical across repeated runs and across `--jobs`
  parallelism; a golden dump for one small kernel committed as a unit
  test; docs (trace_and_perf_counters.md CLI table + schema section,
  perf_sim_arch.md).

## Phase 1 — replay + lockstep harnesses (`rtl/tb/` C++, sim-side glue)

- **Generic replay comparator**: loads a record file, drives DUT inputs at
  the recorded logical cycles, re-injects the recorded stall pattern on
  the `stall` pin, and compares every DUT output record stream at every
  edge, reporting the first divergence as {cycle, signal, expected, got}.
  Operand bytes per principle 2.
- **Lockstep cosim wrapper**: one process instantiating the Verilated DUT
  and the corresponding C++ stage object (`TensorUnit` for the eventual
  orchestrator; the pure-function oracles for sub-units), driving both
  with constrained-random legal stimulus — FIFO-full backpressure, arrival
  storms from mixed warps, stall storms — comparing cycle-by-cycle.
- **Prove the harness by retro-filling L2 for the shipped units**: replay
  the array-facing and TMEM-facing record subsets over ≥3 captured
  workloads (matmul_shared_cc, the synth gpt2 prefill chain, synth
  attention_decode) against `tensor_array` and `tensor_mem`. This is the
  acceptance test for the harness itself AND clears the standing L2 debt.
- Remove the corresponding **(planned)** tags in `rtl/CLAUDE.md` in the
  same changeset that lands each piece.
- Gates: first-divergence reporting demonstrated on a deliberately broken
  DUT (mutation check); retro-fill runs green in CI at tractable runtime
  (pick record subsets, not the full corpus, for per-commit tier 1; full
  corpus is tier 2).

## Phase 2 — `rtl/common` building blocks

- **`fifo_reg`**: parameterized register-file FIFO for shallow depths.
- **`fifo_ram`**: `prim_ram_sdp`-backed FIFO for the 128-deep command
  queue. **Design decision to pin before coding (Fable-reviewed): the
  show-ahead (FWFT) contract.** The sim reads FIFO-head state
  combinationally in `compute_pipeline_earliest()`; a BRAM read has 1–2
  cycle latency, so the RTL FIFO needs a head shadow register (FWFT) whose
  fill/refill rules must be stated and SVA'd (no-loss/no-dup under
  backpressure + stall storms — the timing_discipline handshake contract
  is the L1 source).
- Command record layout: pin the ~50-bit RTL record {op type, warp,
  effective_row, tmma_hi, a_base, b_base} the budget already prices
  (~2 M10K at 128 deep; width-pairing per the M10K rules).
- Both blocks: own TBs (both x-assign modes), SVA, budget-ledger rows,
  small fit probes (`rtl-fifo-ram`) with expected.json pinned.
- Reuse rule honored: generic blocks in `rtl/common/`, storage via
  `rtl/prim/` instances only.

## Phase 3 — orchestrator sub-units (each L0–L4; SMEM TB-stubbed)

Four sub-units, mirroring §4.6.1's structure. Each gets: directed TB +
SVA (adversarial, spec-derived), its replay subset, lockstep against the
matching sim pure function where one exists, and a fit probe only where it
carries storage (3a; the rest fold into the cluster fit).

- **3a — command front-end**: `fifo_ram` instantiation + arrival-order
  accept + completion serializer (≤1/cycle through the head) + the
  backward per-warp counter-decrement wire (row 22 shape). L1 must
  adversarially pin **per-warp in-order completion** (the wait_group
  contract) — including a mutation test showing an out-of-order fast path
  is caught.
- **3b — operand staging buffer + streamer**: two tile-pair slots, fixed
  two-read aligned bank-row fills (C1), the A-reuse compare
  (`tensor_stage_a_reuse` semantics), `TMEMLD` burst bypass + the
  fill/burst non-overlap rule, the §2.2 XOR row un-permutation applied at
  buffer READ-OUT (off the SMEM path), and the start gate (operands fully
  resident before the weight stream may begin — never a mid-tile stall).
  The SMEM side is a TB-driven memory model honoring the row-21a
  grant/acquire handshake shape; the full §5.7 contract with a real
  `SharedMemoryUnit` is explicitly deferred to the future SMEM cluster.
  **Open design decision (Fable-reviewed, budget-affecting): the staging
  buffer's storage medium** — 2 × 512 B slots read 16 B/cycle; candidates
  are FF arrays (~8 Kb, simple, no new wrapper), MLABs, or an M10K pair;
  decide against a fit probe, record in the budget ledger either way.
- **3c — stream sequencer**: generates the weight/activation beat runs
  against `tensor_array`'s documented boundary contract — 16-beat runs,
  abutting weight runs for back-to-back tiles, activation start exactly
  +1, activation streams never overlapping, `TMEMLD`/`TMEMZ` strict
  ordering with the "execute may land ON the prior completion cycle"
  identity and its bubble timing (interleave gap = `3 + L_tile −
  array_dim` = 41 cycles at the defaults, `L_tile = 54`; derivation and
  regression pin: the 41-cycle TMEMLD-interleave test in
  `sim/tests/test_tensor_orchestrator.cpp`), and completion timing
  handoff to 3d.
- **3d — drain tracker + status**: walks the in-flight TMMA's descriptor
  during its drain, supplying tensor_mem's `acc_row_q` (= effective_row +
  out_row_idx), `acc_half_q`, `acc_last_q`; asserts completion at the
  WRITE-PRESENT cycle (S+54 alignment); and publishes the **REGISTERED
  two-cycles-ahead drain-read parity status** for the §4.3 issue gate —
  a pure function of the sequencer's stream counters plus the fixed
  exit/RMW offsets. Lockstep-check it against the sim's
  `accumulate_read_parity()` / `current_tmemrd_port_conflict()` over the
  full random stimulus set, including across stall storms (the lookahead
  must freeze in logical time with everything else).

## Phase 4 — the tensor cluster

- **`rtl/core/tensor_core_cluster.sv`** — a real synthesizable hierarchy
  node (unlike the TB-only array+TMEM harness, which it retires): the
  orchestrator sub-units + `tensor_array` + `tensor_mem` wired per the
  spec, with the cluster's outer edges exactly the captured boundary set:
  dispatch-in, SMEM interface, completion + parity-status out, stall in.
- **L2**: replay the captured workload corpus at the cluster edges (SMEM
  stub returns seeded-deterministic tile bytes consistent with the
  oracle). Tier 1 = record subsets per commit; full corpus = tier 2.
- **L3**: lockstep the whole cluster against the sim's `TensorUnit` object
  under constrained-random stress. Invariants pinned: S+54 completions;
  16-cycle steady-state cadence; the TMEMLD/TMEMZ bubble formula;
  ≤1 completion/cycle; per-warp completion order; parity-status equality
  with the sim predicate every cycle; **never-loses `rd_stall`** for
  TMEMRD traffic admitted by the (harness-modeled) issue gate, with a
  violating control. The real §4.3 gate stays modeled until the
  issue-stage ladder — an explicit non-goal here.
- **L4**: cluster fit probe (`rtl-tensor-cluster`): expect 112 DSP
  (unchanged), M10K = 52 + command FIFO (+ staging buffer if BRAM-backed),
  slack ≥ 0 at 150 MHz. The interesting risk is control-path timing
  (start gate, FWFT head, sequencer), not resources. SYNTH-PENDING
  discipline as usual.

## Phase 5 — closeout

- **Create `resources/rtl_arch.md`** (it has been (planned) since kickoff
  and the tree now has ~20 files — overdue): the per-file map, peer of
  perf_sim_arch.md, and remove its (planned) tags from `rtl/CLAUDE.md` /
  root CLAUDE.md Key References.
- Docs sweep per the trigger tables (spec only if lockstep surfaced
  ambiguities — each of those is a user decision first); budget ledger
  fit-confirmations; CLAUDE.md narrative + Project Structure blurb;
  memory updates.
- Explicit evaluation-axes note: RTL phases are judged on gate pass /
  resources / Fmax (`bench_compare` is not applicable — rule 6).

## Non-goals

- No SMEM/`SharedMemoryUnit` RTL, no scheduler/scoreboard/issue-stage RTL,
  no writeback arbiter — their boundaries are stubbed/replayed here and
  each gets its own ladder later.
- No runner RTL backend; end-to-end gates stay out of reach until the SM
  integrates.
- No change to sim timing semantics: if replay/lockstep disagree with the
  sim, the SPEC arbitrates and the user decides — this plan must not
  quietly "fix" either side.

## Risks

1. **Schema gaps** — a TENSOR boundary that resists wire-level expression
   means a timing_discipline refactor precedes the capture (by design;
   budget time for it).
2. **Data-plane reproduction** — the XOR un-permutation and A-reuse paths
   must produce bit-exact operand streams from seeded data; gated by
   directed swizzle tests before any random sweep.
3. **FWFT FIFO head-latency mismatch** vs the sim's combinational head
   reads — resolved by the pinned show-ahead contract in P2, checked by
   the 3a lockstep.
4. **Lockstep time-base drift** under stall storms — both sides freeze in
   logical time; the comparator works in logical cycles with the stall
   stream as the real-time map (same discipline the TBs already use).
5. **Worker availability** for the four probes — exit-2 path +
   SYNTH-PENDING entries; never block tier 1 on tier 2.
6. **Scope creep toward SMEM** — the streamer's grant handshake makes it
   tempting; the stub boundary in 3b is the line, and §5.7 stays a
   later cluster's contract.
