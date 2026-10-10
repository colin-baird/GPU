# RTL Implementation Tree (`/rtl/`)

> **Scope:** rules for all work under `/rtl/`. The root project rules (`/AGENTS.md`)
> still apply in full — documentation sync, commit ownership, orchestration. This
> file adds the RTL-specific contract; for files under `/rtl/` it is the more
> specific authority. `rtl/AGENTS.md` is a symlink to this file, mirroring the
> root convention.

## Status

The whole SM (`sm_top`) is composed and runs the end-to-end gates; the multi-SM
`soc_top` (per-SM port splitters and links, the grid-barrier sync node) and the
F2 custom-logic package (`rtl/cl/`) build on it. The verification harness stack —
boundary-trace replay, lockstep cosim, the Verilated SM and CL harnesses, the
runner RTL backend — is in place. Per-unit fit, timing and exploration-window
status lives in `resources/project_status.md` and `/UNTESTED.md`, not here.

Anything tagged **(planned)** in this file does not exist yet: treat it as
unavailable and say so in your report — never improvise a substitute flow.
Remove the tag in the same changeset that lands the real thing.

## What this tree is

The synthesizable SystemVerilog implementation of the GPU defined by
`/resources/gpu_architectural_spec.md`: the SM, the multi-SM SoC, and the AWS F2
custom-logic wrapper. Two physical targets, with different roles:

- **The single SM on the Cyclone V SE 5CSEBA6 (A6, I7) at 150 MHz** — the
  physical authority's device. Unit probes fit there; whole-SM fits run on the
  larger A9 of the same family, and their routing status and the A6 area gap
  are tracked in `resources/project_status.md`.
- **The multi-SM SoC on the AWS F2's VU47P** — the deployment platform
  (`/resources/aws_f2_target.md`): 6 SMs, two per SLR, on the shell's 250 MHz
  clock with the HBM side at 450 MHz. Its builds run on the F2 build host and
  gate nothing; the local multi-SM fit target is the Vivado worker's xcku5p.

**Two authorities:**

- **Verilator is the correctness authority** — lint, module testbenches, and
  the shared compliance/workload gates through the runner RTL backend
  (`--backend=rtl`: the compliance sweep and the cross-backend kernel
  differential run as tier-1 ctests).
  The local toolchain is installed in the devcontainer via the OSS CAD Suite
  (pinned by date in `.devcontainer/Dockerfile`; currently Verilator 5.051,
  Yosys 0.67, SymbiYosys with z3/yices/boolector/bitwuzla, plus gtkwave and
  iverilog), on PATH at `/opt/oss-cad-suite/bin`.
- **Quartus is the physical authority** — resource fit and static timing analysis,
  run on the remote synthesis worker: a Quartus Prime Lite 24.1std VM with
  Cyclone V support, driven over SSH as `quartus-vm` through the launchers in
  `rtl/synth/probes/` (the `quartus-fit` skill) — see
  [/resources/quartus_synthesis_worker.md](/resources/quartus_synthesis_worker.md)
  for access, the job-directory convention, and availability caveats. The geometry
  estimates in `/resources/fpga_resource_budget.md` are hypotheses; only a fit
  report confirms them. Nothing is physically true until a fit says so.

**The C++ simulator is the golden model.** The functional model arbitrates
architectural state; the timing model arbitrates cycle counts;
`/resources/timing_reference_traces.md` arbitrates when sim and RTL disagree at
the cycle level. Both sim and RTL are implementations of the spec — the spec wins,
and a spec ambiguity surfaced by a sim-vs-RTL disagreement is flagged to the user,
not resolved unilaterally.

## Layout

```
rtl/prim/     Primitive wrapper library — the ONLY place device primitives,
              memory-inference templates, or DSP-inference patterns may appear
rtl/common/   Generic synthesizable building blocks (FIFOs, skid buffers,
              arbiters, synchronizers) — pure logic only; any RAM/DSP storage
              inside them is instantiated from rtl/prim/ wrappers. Use-or-add
              is mandatory: see the reuse rule in
              /resources/rtl_coding_standard.md
rtl/core/     SM logic: pipeline stages, exec units, scheduler, memory system
rtl/tb/       Module-level testbenches (Verilator; never synthesized)
rtl/harness/  The Verilated full-SM harness library (SmTopHarness: load/launch/
              drain/readback over Vsm_top) -- consumed by the harness smoke and
              the runner RTL backend; never synthesized
rtl/formal/   SVA property files + SymbiYosys configs (never synthesized)
rtl/synth/    Vendor flow scripts (Tcl), project templates, and the standalone
              per-primitive fit assertions. `synth/probes/` is the Quartus
              flow (Cyclone V, the physical authority); `synth/vivado/` is the
              Xilinx-target peer -- same launch discipline, a different tool
              and a different device, and NOT a gate (see rule 7)
rtl/cl/       The AWS F2 vendor CL package (`cl_gpu_soc/`, an HDK CL_DIR:
              design/build/verif) -- the one place vendor shell/HBM IP wiring
              lives, wrapping `rtl/core/cl_core.sv`. Exempt by location from
              the rule-2 wrapper discipline (it IS the vendor seam); never
              enters the Verilator core builds -- its gate is its own
              stub-based lint (`cl_gpu_soc/verif/lint.sh`) plus the HDK flow
              on the F2 build host (resources/aws_f2_target.md)
```

A per-file map of this tree lives in [/resources/rtl_arch.md](/resources/rtl_arch.md) —
the peer of `perf_sim_arch.md`, same update triggers.

## Rules

### 1. The spec is the contract

RTL implements `gpu_architectural_spec.md`, not the simulator. If the simulator
and the spec disagree, stop and flag it — do not encode simulator behavior the
spec does not require. An intentional cycle-level deviation from the timing model
is a user decision, never a silent landing.

### 2. Primitive wrapper discipline (the load-bearing rule)

No inferred or instantiated RAM, ROM, or multiplier of width ≥ 8×8 anywhere
outside `rtl/prim/`. Every storage structure and every wide multiply goes through
a wrapper module. Each wrapper ships **four artifacts, in the same changeset**:

1. A behavioral model that Verilator simulates.
2. A Quartus mapping — an inference template or an explicit `altsyncram`/DSP IP
   instantiation.
3. A standalone fit assertion in `rtl/synth/` pinning its exact M10K/DSP cost.
4. Documented semantics — read-during-write behavior, power-up state, port
   limits — which the behavioral model must reproduce exactly.

A mismatch between artifact 1 and the real Quartus primitive semantics is the
highest-severity bug class in this tree: it silently invalidates every downstream
test result. Adding, resizing, or re-mapping a wrapper instantiation requires
updating `/resources/fpga_resource_budget.md` in the same changeset — that doc is
the resource ledger, and its estimate-risk caveats shrink as fit-confirmed numbers
replace geometry arithmetic.

### 3. Synthesizable subset, Verilator-clean

Everything outside `rtl/tb/` and `rtl/formal/` must pass
`verilator --lint-only -Wall` and Quartus Analysis & Elaboration. `always_ff` /
`always_comb` only; no `initial` blocks in logic (power-up init lives in
`rtl/prim/` wrappers per the reset policy); no delays; no tristates; one module
per file, filename = module name. Style-level rules — naming, the canonical
registered-process idiom (sync active-low reset, no flop macros), the
`rtl/common/` reuse mandate — live in
[/resources/rtl_coding_standard.md](/resources/rtl_coding_standard.md).

### 4. Timing discipline carries over

Every cross-stage signal is REGISTERED forward or COMBINATIONAL backward per
`/resources/timing_discipline.md` — the same discipline the timing model follows.
RTL module boundaries mirror the sim's stage boundaries so cycle-level A/B against
the timing model stays meaningful. As the root design principles require: sketch
both the forward data wire and the backward stall/control wire before writing any
new cross-stage edge.

### 5. Reset and init policy

Every state element has an explicit reset or a documented power-up value in its
`rtl/prim/` wrapper. No logic may depend on X. Verilator gate runs execute with
both `--x-assign 0` and `--x-assign unique` (each unit TB and lockstep TB is
built and registered in both modes); any behavioral difference between the two
runs is a bug.

### 6. Evaluate RTL changes on the right axes

Cycle counts are *defined* to match the timing model — do not use
`tools/bench_compare.py` to evaluate an RTL change. The RTL evaluation axes are
gate pass/fail, resource cost, and Fmax, via the fit-report comparator
`tools/quartus_compare.py`: `summary` (headline totals, worst setup slack from
the sibling STA summary, the DE-10 Nano gap line), `entity` (the fit report's
per-entity table as a tree) and `diff` (entity-by-entity delta between two
harvested fits, keyed on instance path so a re-pointed module is one row) and
`census` (the endpoint-family census of the `paths_pairs` reports, playbook §4.1).
It reads the reports `harvest.sh` pulls into `rtl/synth/probes/results/<job>/`.

A timing-closure campaign on a unit follows
[/resources/rtl_timing_closure_playbook.md](/resources/rtl_timing_closure_playbook.md):
the contract settled before round 1, the per-round loop, the census-first
verdict, and the scheduled structural rounds.

### 7. Vivado is a second opinion, never a second authority

The worker VM also carries Vivado (Kintex UltraScale+, default part
`xcku5p-ffvb676-2-e`) and the RTL tree can be run through it from
`rtl/synth/vivado/` -- see
[/resources/vivado_synthesis_worker.md](/resources/vivado_synthesis_worker.md)
for the machine and the `vivado-fit` skill for the procedure. It does not move
any gate:

- **Quartus on the A6 remains the physical authority.** A Vivado result closes
  nothing, unblocks nothing, and never supersedes a Quartus number. The 150 MHz
  constraint is a Cyclone V target; a Kintex UltraScale+ -2 part meeting it is
  not news.
- **What it is for** is portability and mapping. RTL that only one vendor's
  front end accepts has a vendor assumption in it, and a second synthesizer
  finds that mechanically. The inference question rule 2 exists to police --
  did storage or arithmetic appear that the design never asked for -- is worth
  asking of two toolchains, and UltraRAM and SRL inference are classes Quartus
  cannot show us at all.
- **Resource counts do not convert.** An ALM is a fractured 8-input adaptive
  cell and a CLB LUT is a 6-input one; never state or imply a ratio. Register
  counts are the one row that should agree, and a Vivado shortfall there means
  flops were absorbed or trimmed, not that the mapping is clever.
- **Rule 2's wrapper discipline is where the port lives.** Every `rtl/prim/`
  wrapper carries its Xilinx steering attribute beside the Quartus one
  (`ram_style` beside `ramstyle`, `use_dsp` beside `multstyle`; each tool
  ignores the other's), so a unit containing a wrapper maps to block RAM /
  LUTRAM / DSP48E2 by intent under Vivado and the whole SM builds through
  `rtl/synth/vivado/submit_sm_top.sh`. `prim_ram_sdp_be` is the one wrapper
  whose Vivado text differs from its Quartus text: Vivado reads the behavioral
  branch, whose row shape is load-bearing for byte-write inference (a packed
  two-dimensional row is NOT inferred as a RAM -- it lands in flops, with the
  `ram_style` attribute ignored under a warning). The M10K/DSP columns of
  `fpga_resource_budget.md` are unchanged by construction; the Xilinx census
  lives in `rtl/synth/vivado/README.md`.
- **Vendor attributes do not carry, silently.** `(* dont_merge *)` and
  `(* keep *)` are Quartus spellings that Vivado ignores without a warning —
  measured at the ALU probe as 13,422 FFs against Quartus's 17,440 for the
  same sources — so every replica bank in the tree carries
  `dont_touch = "yes"` beside them, and a new bank must too. The form
  matters: `dont_touch` on a REGISTER keeps the replica under both tools; on a
  NET it keeps only the net, and an equivalent combinational copy still
  merges and returns as a LUT1 chain. A replica band that has to survive both
  tools is a band of flops (the ALU `LANE_REPL` and `fifo_mlab` idiom). Read a
  Vivado number against the netlist it actually measured.

## Unit bring-up ladder (incremental verification before end-to-end exists)

The end-to-end gates (RISC-V compliance, the cross-backend kernel diffs, the
bit-exact GPT-2 runs over `--rtl` / `--rtl-cl`) are the TOP of the ladder, not
its foundation: they exercise the composed SM, and a unit bug they catch is
expensive to localize. Every unit is therefore also verified in isolation
against two references: the **spec** (directed TBs + SVA) and the **C++ timing
model** (trace replay and lockstep cosim). The sim's stage boundaries mirror RTL
module boundaries (rule 4), which is what makes the second reference usable at
unit granularity.

Every unit climbs the same five rungs. A unit is DONE when all five pass; each
rung is mechanical, so the ladder is an agent-executable definition of done:

- **L0 — lint + elaboration.** `verilator --lint-only -Wall` and the yosys
  parse smoke (`rtl_lint_*`, `rtl_yosys_smoke_*`); Quartus Analysis &
  Elaboration on the worker as part of the unit's first fit.
- **L1 — spec-derived checks.** Directed TB + SVA properties written from the
  spec and `timing_discipline.md`'s boundary contract for this unit (handshake
  no-loss/no-dup, reset, X-discipline, arbitration). Authored adversarially
  (test-author), never derived from observed sim behavior — L1 is the only rung
  that can catch an error BOTH implementations share.
- **L2 — workload trace replay.** The sim runs existing benchmarks with boundary
  capture at the unit's edges (the timing-model boundary-trace dump:
  `--tensor-boundary-trace` on `gpu_sim`, `GPU_SIM_TENSOR_BOUNDARY_TRACE` for
  the self-contained benches; schema is normative in
  `trace_and_perf_counters.md` §4, derived from `timing_discipline.md`'s
  per-boundary inventory); the generic replay harness (`rtl/tb/replay/`)
  drives the captured stimulus into the RTL and compares every output at every
  clock edge, reporting the first divergence with cycle + signal. This imports
  the entire mature workload corpus down to unit granularity with zero
  surrounding RTL.
- **L3 — random lockstep cosim.** One process instantiates the Verilated unit AND
  the corresponding C++ timing-model stage object (the `LockstepHarness` in
  `rtl/tb/lockstep/`), drives both with identical constrained-random legal
  stimulus — backpressure storms, full FIFOs, simultaneous contention the
  workloads never produce — and compares cycle by cycle.
- **L4 — physical.** The standalone fit assertion (exact resources + Fmax in
  isolation) on the remote worker (`rtl/synth/probes/<unit>/expected.json`,
  the `quartus-fit` skill); the unit stays `SYNTH-PENDING` until the result is
  harvested.

`rtl/prim/` wrappers are the exception on L2/L3: their reference is not the
timing model but their own documented primitive semantics (wrapper artifact 4),
checked behaviorally in Verilator. There is no vendor-simulator tier — artifact
4's semantics must be sourced from Intel's device handbook / primitive user
guides, never assumed, and the L4 fit report is the only physical cross-check.
That raises the stakes on rule 2's semantics-mismatch bug class: when handbook
wording is ambiguous (read-during-write corners especially), flag it rather
than pick an interpretation.

**Integration repeats the ladder at cluster boundaries** — e.g., issue +
scoreboard + operand collect as one DUT, replayed and lockstepped at the
cluster's outer edges — up to the full SM, where the runner RTL backend and the
end-to-end gates are the standing regression, and on to the multi-SM `soc_top`
and the CL core (`cl_core`), whose harness smokes and soc end-to-end diffs run
in tier 1.

**The harness stack (landed):** the boundary trace capture (sim-side), the
replay harness (`rtl/tb/replay/`), and the lockstep cosim wrapper
(`rtl/tb/lockstep/`) exist and are proven on the shipped tensor units. New
`rtl/core/` units use them from day one. The capture remains a forcing
function: any sim boundary that cannot be expressed as a wire-level trace
record is a boundary that would not have mapped to RTL — finish that
boundary's `timing_discipline.md` refactor before capturing it.

## Test-authoring timing: settle the microarchitecture first

A unit under active microarchitectural iteration — timing-closure rounds, fit
probes, datapath reshapes — is in its **exploration window**. Authoring
structure-coupled verification collateral (directed L1 scenario suites, SVA,
mutation arms, lockstep models) against a shape still expected to change pays
the full authoring cost once per round for one unit's worth of coverage, so
during the window:

- **Mechanical gates still bind.** L0 everywhere, a smoke TB per new module,
  and whatever existing L2 replay / L3 lockstep collateral survives the reshape
  cheaply keeps running. Tier 1 remains a hard gate — the window relaxes
  *authoring*, never verification.
- **Substantial test authoring is deferred.** No new directed L1 suites, SVA
  properties, mutation arms, or lockstep models for the unit until it settles.
- **The window is tracked.** The unit carries an `UNTESTED.md` entry (alongside
  any `SYNTH-PENDING` tag) for as long as it is open — a unit cannot quietly
  reach DONE with its ladder rungs deferred.

The window **closes** when the unit's microarchitecture is **settled**: timing
closed at its gate constraint, the L4 fit verdict harvested, and the one-time
sim realignment done — the same convergence event the standing small-divergence
policy keys on. At that point the full ladder rebuild (L1 + mutation gates,
recaptured L2, L3 lockstep) is the next work item, and the root dispatch rules
apply in full — in particular the timing-claims enumeration, written once
against the final shape. Deferred is not diluted.

**Bug-yield logging (required).** Every test authoring or update pass appends
one entry to the RTL Test-Yield Log in `resources/project_status.md`: date,
unit, scope of the pass, and each bug it surfaced — or explicitly **"none"**.
Zero-yield entries are mandatory; a bugs-only log cannot show that the effort
isn't paying off. Independently, when any RTL bug is found by any means, record
which gate caught it (authored L1/SVA, replay, lockstep, mutation gate, Quartus,
review). The log exists to answer two questions: do authored tests find bugs,
and what fraction of bugs do they find that nothing else did.

## Validation tiers

- **Tier 1 — per-commit, local, minutes.** All of it is ctest inside
  `cmake --build build --target check`: L0 across the tree (including the F2
  package's stub lint, `rtl_lint_cl_gpu_soc_sms*`), L1–L3 for every unit and
  cluster (`rtl_tb_*`, `rtl_mutant_*`, `rtl_replay_*`, `rtl_lockstep_*`), the
  SM / SoC / CL harness smokes (`rtl_harness_*`, `rtl_soc_*`, `rtl_cl_*`), and
  the fast RTL-backend gate subset (`rtl_e2e_*`). Scope a
  unit with `ctest -R '^rtl_.*<unit>'` while iterating; the full `check` is the
  gate. Hard gate: nothing lands red.
- **Tier 2 — asynchronous, hours, remote.** L4 fit assertions and the
  whole-SM Quartus fit + STA on the synthesis worker via the
  `rtl/synth/probes/` launchers and `harvest.sh` (the `quartus-fit` skill,
  `/resources/quartus_synthesis_worker.md`); on the same VM and under the same
  submit-and-poll discipline, the non-gating Vivado runs of rule 7 (the
  `vivado-fit` skill); and, on the F2 build host, the non-gating HDK builds of
  the CL package (the `f2-build` skill). Submit-and-poll; never block a session
  on any of them. Long runs — a flagship bench's real-weights `--rtl` /
  `--rtl-cl` arm, and the `real_long` sweeps behind `check-long` — are also
  tier 2: run them when the user asks, never as a default gate. (The
  synthetic-weight `*_synth_rtl*` chains are short and sit in tier 1.)
- A change that passed tier 1 but has not yet seen tier 2 is logged in
  `/UNTESTED.md` with a `SYNTH-PENDING` tag; the next tier-2 result clears the
  entry or escalates it.

## Doc triggers (additions to the root trigger table)

| Change type | Required doc updates |
|-------------|---------------------|
| New/changed RTL module with architectural behavior or interface | `gpu_architectural_spec.md` (in place, as at root) |
| RTL file added, removed, renamed, or responsibilities changed | `/resources/rtl_arch.md` |
| Wrapper in `rtl/prim/` added, resized, or re-mapped | `fpga_resource_budget.md` (estimate → fit-confirmed) |
| Vivado flow scripts or a Vivado probe added/changed | `/resources/vivado_synthesis_worker.md` (the machine and the rules) and `rtl/synth/vivado/README.md` (the probe registry); `/resources/rtl_arch.md` as for any file added or renamed |
| Intentional cycle-level divergence from the timing model | Flag to user first; then spec, and `timing_reference_traces.md` if the reference trace was the thing that was wrong |
| Test authoring/update pass on an RTL unit, or an RTL bug found by any gate | Append to the RTL Test-Yield Log in `resources/project_status.md` (zero-yield entries included; every bug names the gate that caught it) |
| Quartus probe launchers, `harvest.sh`, or the worker flow changed | `/resources/quartus_synthesis_worker.md` and the `quartus-fit` skill |
| CL package build scripts, floorplans, or the build-host recipe changed | `rtl/cl/cl_gpu_soc/README.md` and the `f2-build` skill |
| A **(planned)** tool or harness piece lands | Remove its tag here; root `AGENTS.md` Key References if it ships a new doc |
