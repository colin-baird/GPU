# FPGA GPU Accelerator Project

> **Note on this file:** `CLAUDE.md` is the single source of truth; `/AGENTS.md` at the repository root is a symlink to this file. Edit this file; the other view updates automatically. Any agent prompt or document that references `/AGENTS.md` is reading this exact content.

## What This Is

A from-scratch GPU design in Verilog targeting FPGA synthesis and simulation: streaming multiprocessors (SMs) that execute SIMT warps of 32 threads using the RISC-V RV32IM ISA with custom extensions, composed N-wide over one shared HBM address space, running quantized LLM inference (INT8×INT8 → INT32 accumulate).

**Platform.** The only target is an AWS EC2 F2 instance: the VU47P with 16 GB of HBM2, 6 SMs, two per SLR (8 SMs are capacity-bound on the part) ([/resources/aws_f2_target.md](/resources/aws_f2_target.md)). Design decisions, fit and timing work, and performance numbers are judged against that platform. Vivado is the RTL tree's physical authority: the local worker's xcku5p for per-change fits, the F2 HDK build for the deployed shape (`rtl/CLAUDE.md`).

**The earlier single-SM DE-10 Nano (Cyclone V) target is shelved.** Its Quartus flow, fit results, resource ledger and status records stay in the tree as a frozen record in case it is picked up again; they are not maintained, gate nothing, and may go stale. Do not weigh a design choice against the Cyclone V, run Quartus, or bring the DE-10 Nano up in reports or new docs unless the user asks or the text is about one of those retained pieces (the `dramsim3` DDR3 backend is one: it remains a supported simulator backend).

The design is loosely modeled on NVIDIA SM architecture but simplified for FPGA feasibility: integer-only arithmetic, no L2 or coherence between SMs. What exists today:

- **A cycle-accurate C++ performance simulator** (functional + timing models, single-SM and N-SM lockstep) and backend runner, with fixed-latency, F2 HBM fabric (`hbm_f2`) and DRAMSim3 (DDR3-800) external-memory backends.
- **The full custom ISA, modeled end-to-end:** tensor core (TMMA/TMEM/TWAIT), SFU special functions, shared-memory scratchpad + all-warp BARRIER, warp divergence (SETRPC/JOIN with an automatic instrumentation pass), and an asynchronous global→SMEM copy engine.
- **A CUDA-flavored C kernel frontend** (`kernel_cc/`) — the target language for all benchmark kernels.
- **End-to-end GPT-2 124M inference on the simulator, bit-exact vs. the fixed-point reference model:** real-weights prefill at any prompt length 1–1024, autoregressive greedy decode through a runtime-depth KV cache, and batched lockstep decode of up to 16 streams with tensor-core decode attention, on one SM or tensor-parallel across the lockstep multi-SM machine (`--num-sms`; gated at 1/2/3/5/6 SMs and on the 2-SM Verilated CL core) (flagship benches: `tests/gpt2_prefill_cc/`, `tests/gpt2_decode_cc/`).
- **The synthesizable RTL tree** (`/rtl/`): the whole SM, the multi-SM `soc_top` (per-SM port splitters, the grid-barrier sync node), and the F2 custom-logic package (HBM bridge with clock crossing, host windows, shell wrapper), with the simulator realigned to the RTL as built. Per-unit fit and routing status lives in `resources/project_status.md`.

Current measured numbers, bottleneck rankings, standing caveats, and the register of measured-negative/superseded verdicts live in [/resources/project_status.md](/resources/project_status.md) — the current-state synthesis, rewritten in place at every plan closeout. Design history lives in the plan docs under `/project-plans/` (`archived/` once closed). Do not accrete project narrative into this file.

## Architecture at a Glance

- **ISA:** RV32IM + custom tensor-core extension (TMMA tile matmul, TMEMRD/TMEMZ/TMEMLD tensor-memory moves, TWAIT completion gate) and an SFU extension for nonlinear functions (SFU: hardware piecewise-linear evaluation of exp2/recip/rsqrt/SiLU/GELU/sigmoid/tanh/sin/cos/log2 over host-loaded table+descriptor images; TLOOKUP: legacy raw table read, same unit)
- **Pipeline:** Fetch → Decode → Issue (warp scheduler) → Operand Collect → Dispatch → Execute → Writeback
- **Warps:** 32 threads per warp, 4–8 resident warps per SM (parameterizable)
- **Tensor core:** 16×16 weight-stationary array of 16 dot-product units with a broadcast activation row (INT8×INT8→INT32), fed exclusively from shared memory, accumulating into an SM-global Tensor Memory (TMEM, 32 banks × 512 rows); async multi-outstanding via an orchestrator FIFO with per-warp outstanding counters
- **Execution units:** ALU, pipelined multiply, iterative divide, LD/ST, SFU (special functions; serves TLOOKUP too), tensor orchestrator (TENSOR) — each with independent dispatch controllers
- **Memory:** Direct-mapped L1 data cache (write-through, no-write-allocate — store misses write around the cache under byte enables), MSHRs for non-blocking load misses, address coalescing, external memory via Avalon-MM behind a swappable bus wrapper
- **Host interface:** CSR register block for kernel configuration, DMA engine for loading instruction and lookup table BRAMs before launch

## Key References

- **Architectural specification:** [/resources/gpu_architectural_spec.md](/resources/gpu_architectural_spec.md) — the fully specified architectural spec covering ISA, pipeline, memory system, host interface, register file, scoreboard, and all design decisions.
- **Project Status:** [/resources/project_status.md](/resources/project_status.md) — the current-state synthesis: shipped capabilities, flagship measured numbers, bottleneck rankings, standing caveats, RTL bring-up status, and the verdict register (measured negatives / superseded / retired findings). Rewritten in place at every plan closeout — the single home for "where are we and what did we learn".
- **RISC-V ISA reference:** [/resources/RISCV_CARD.md](/resources/RISCV_CARD.md) — reference card for the RISC-V instruction set. The base ISA for this project is RV32IM (integer base + multiply/divide extension).
- **Performance Sim Documentation:** [/resources/perf_sim_arch.md](/resources/perf_sim_arch.md) — a single reference sheet covering every file in the simulator
- **RTL Tree Documentation:** [/resources/rtl_arch.md](/resources/rtl_arch.md) — the peer of `perf_sim_arch.md` for `/rtl/`: every file in the synthesizable tree, each unit's contract points, sim mirror and fit status, plus the `.f` file-list and CMake gate conventions
- **FPGA Resource Budget:** [/resources/fpga_resource_budget.md](/resources/fpga_resource_budget.md) — shelved-target record, not maintained: the M10K block + DSP ledger for the single SM on the DE-10 Nano's Cyclone V. The F2 resource census lives in `rtl/synth/vivado/README.md`
- **Trace & Performance Counters:** [/resources/trace_and_perf_counters.md](/resources/trace_and_perf_counters.md) — operator-facing reference for `--trace`, `--trace-file`, the Chrome/Perfetto track layout and event schema, and the `Stats` counter catalog
- **C++ Coding Standard:** [/resources/cpp_coding_standard.md](/resources/cpp_coding_standard.md) — naming, formatting, ownership, error handling, and structural conventions for all C++ code
- **RTL Coding Standard:** [/resources/rtl_coding_standard.md](/resources/rtl_coding_standard.md) — style conventions for all SystemVerilog under `/rtl/`: the `rtl/common/` reuse rule, naming (`_q`/`_d`/`_n` suffixes), the canonical `always_ff` + synchronous active-low reset idiom (no flop macros), combinational/type/width rules, port-level REGISTERED/COMBINATIONAL classification, and formatting
- **RTL Unit Design Notes:** [/resources/rtl_units/](/resources/rtl_units/) — one note per RTL unit whose correctness rests on an argument too long for its source comments (at most 200 lines: Contract, Schedule, Invariants and what checks them, Why this shape). Present tense, no history, no measurements; most units have none. The rule is `resources/rtl_coding_standard.md` § Comments
- **Timing Discipline:** [/resources/timing_discipline.md](/resources/timing_discipline.md) — cross-stage signaling discipline (REGISTERED / COMBINATIONAL / READY/STALL) for the timing model, with a per-boundary inventory and the phased refactor plan
- **RTL Timing-Closure Playbook:** [/resources/rtl_timing_closure_playbook.md](/resources/rtl_timing_closure_playbook.md) — the repeatable procedure for closing an RTL unit's timing with agents, written during the Cyclone V campaigns (the method carries to Vivado; the Quartus report and tool detail does not, as its header says): the campaign contract (gate posture, cycle-identity, pre-authorized schedule budget, adoption rule), the per-round loop and report-reading census, the signature → lever taxonomy, the peel-vs-structural two-speed rhythm with its pivot triggers, staffing/dispatch templates, verdict discipline, and the failure-mode checklist, plus the area-campaign chapter (§11) that runs the same loop on the resource axis: the two-baseline contract, the Tier A/B/C area lever taxonomy, the `tools/quartus_compare.py` census and the adoption rule
- **Timing Reference Traces:** [/resources/timing_reference_traces.md](/resources/timing_reference_traces.md) — clean-room, hand-calculated cycle-by-cycle reference traces (scoreboard conflicts, branch redirection, memory timing) derived from the spec alone, for judging timing-model fidelity. Independent yardstick: the simulator is compared against it, with sub-cycle ambiguities flagged rather than matched.
- **Vivado Synthesis Worker:** [/resources/vivado_synthesis_worker.md](/resources/vivado_synthesis_worker.md) — the RTL tree's per-change physical gate: Vivado ML Standard 2025.2.1 on the remote worker VM (SSH alias `quartus-vm` from the devcontainer), Kintex UltraScale/UltraScale+, default part `xcku5p-ffvb676-2-e`. Covers the Rosetta wrapper rule, the one-Tcl-script build flow and its out-of-context probe mode, rule V1 (parallelism is RAM admission control, not a thread ladder), and how to read a Vivado number. Written as a delta from the Quartus worker doc, which is still the reference for the machine itself. The operator procedure is the `vivado-fit` skill
- **Synthesis Worker VM (and the shelved Quartus flow):** [/resources/quartus_synthesis_worker.md](/resources/quartus_synthesis_worker.md) — the worker VM both toolchains run on: provisioning chain, liveness check, job-directory convention, availability caveats. Its Quartus-specific content (Prime Lite 24.1std, Cyclone V) describes the shelved flow
- **AWS F2 Target:** [/resources/aws_f2_target.md](/resources/aws_f2_target.md) — the target platform: the VU47P (3 SLRs, 2× HBM2), the 32-pseudo-channel AXI3 HBM fabric and its segmented crossbar, the one-segment-per-SM static mapping (32 ports for up to 8 SMs; the deployment shape is 6 SMs, two per SLR, because 8 are capacity-bound) with the shared-address/owned-write memory model, the deferred per-SM port-widening splitter, the F2-era porting work (Avalon→AXI3 + CDC, shell integration), and the SM-count roofline (batch-1 decode bound per SM by min(array weight feed, memory-level-parallelism supply) behind a 32 B/cycle port face, batched decode by the weight pass plus the KV feed; aggregate HBM bandwidth never binds). The per-change fit gate is the Vivado worker's xcku5p; HDK builds on the part itself run on request
- **Untested Changes Log:** [/UNTESTED.md](/UNTESTED.md) — tracker for changes that passed regression but lack targeted test coverage
- **Onboarding Guide:** [/resources/onboarding.md](/resources/onboarding.md) — introduction to the project, codebase map, build/test/run instructions, and workflow overview for new contributors
- **Refactor Workflow:** [/resources/refactor_workflow.md](/resources/refactor_workflow.md) — phased checklist for behavior-preserving multi-step refactors (regression-as-contract, consolidation review, no test-authoring round).
- **kernel_cc Programming Model:** [/resources/kernel_cc_programming_model.md](/resources/kernel_cc_programming_model.md) — how to write kernels in CUDA-flavored C/C++ (the `kernel_cc` frontend): the `gpu.h` intrinsics, lane-varying control flow and the residual uniformity contract (indirect jumps, full-warp ops, stack depth/span limits), the tensor-core/TMEM/shared-memory model, the per-lane-stack ABI, `add_gpu_kernel()`, and the latency-hiding / register-pressure / divergence performance levers.
- **RTL Tree Contract:** [/rtl/CLAUDE.md](/rtl/CLAUDE.md) — the scoped rules for the RTL implementation effort (`rtl/AGENTS.md` is a symlink to it): Verilator as correctness authority / Vivado as physical authority, primitive-wrapper discipline, synthesizable-subset and reset/X policy, the two validation tiers (per-commit Verilator vs. asynchronous remote Vivado fit/STA), and the RTL additions to the doc trigger table. Loaded automatically when working under `/rtl/`.

## Project Structure

```
/sim/                          # Performance simulator library (C++17): functional model, timing model,
                               #   decoder/stats/config/ELF loader, Catch2 unit tests, DRAMSim3 configs
/runner/                       # Backend router and the gpu_sim executable
/kernel_cc/                    # CUDA-flavored C/C++ kernel frontend (riscv-gcc -> ELF): gpu.h intrinsics,
                               #   crt0 + linker template, the add_gpu_kernel() CMake helper;
                               #   examples/ holds the PRIMARY benchmark kernels
/tests/                        # Backend-agnostic test suites
  common/                        # Shared host-side helpers: launch sequencer (single-SM or the lockstep
                                 #   multi-SM machine at --num-sms > 1; + the two RTL launch runners —
                                 #   the flagship benches' --rtl mode over the Verilated SM and --rtl-cl mode
                                 #   over one persistent Verilated CL core), weight-tile packer,
                                 #   elementwise row-arg helpers, single-copy GPT-2 stage goldens, SFU fixtures,
                                 #   tensor boundary-capture env hook (per-launch trace dumps for RTL replay)
  riscv-isa/                     # Official RISC-V ISA compliance tests
  synthetic/                     # Targeted spec-edge kernels
  rtl_e2e/                       # RTL end-to-end differential: hand-written .S bring-up programs, the
                                 #   manifest, run_kernel_diff.sh (backend-vs-backend --dump-mem compare) and
                                 #   run_issue_diff.sh (backend-vs-backend issue/writeback stream compare)
  divergence_pass/  spill_interleave_pass/   # Toolchain-pass fixtures + expected snapshots
  *_cc/                          # C-primary workload benches (a paired non-_cc dir is the hand-written .S
                                 #   reference baseline). Flagships: gpt2_prefill_cc/ (12-layer prefill at
                                 #   any prompt length) and gpt2_decode_cc/ (decode, batched decode,
                                 #   arbitrary-prompt generation). Per-bench detail: README.md Repository
                                 #   Layout; gates + measured numbers: resources/project_status.md
  run_workload_benchmarks.sh     # Canonical workload benchmark entry point
/tools/                        # Developer tooling: the divergence + spill-interleave asm passes and their
                               #   harnesses, bench_compare.py, the GPT-2 reference model + drivers
                               #   (gpt2_model.py, gpt2_generate.py, gpt2_prefill_ref.py), sfu_tablegen.py,
                               #   the timing-naming lint and signal-diagram extractors/renderer,
                               #   quartus_compare.py (fit-report census/diff for the shelved Quartus flow)
                               #   issue_stream_diff.py (the sim-vs-RTL issue/writeback stream comparator),
                               #   the comment tools (check_comment_only.py, the history / budget / reference
                               #   lints), check_sim_rtl_constants.py (sim timing constants vs the RTL packages),
                               #   rtl_equiv.sh (Yosys equivalence of one RTL unit against a git ref),
                               #   gen_rtl_filelists.py (checks every rtl/*.f against its top's closure),
                               #   lint_rtl_style.py (RTL style lint: `_q` suffix, no-reset tag, no macros)
/rtl/                          # Synthesizable SystemVerilog SM — governed by rtl/CLAUDE.md (rtl/AGENTS.md
                               #   is a symlink); per-unit status in resources/project_status.md
/resources/                    # All design and simulator documentation (see Key References)
/project-plans/                # Phase/refactor plan docs; archived/ = closed plans (the design-history record)
/spreadsheet/                  # GPU.xlsx design spreadsheet
```

Build from the project root: `cmake -B build && cmake --build build -j8`

## Design Principles

1. **Parameterize everything** — warp count, pipeline depths, cache size, execution unit widths are all top-level parameters.
2. **Decouple with FIFOs/buffers** — no single slow stage blocks the pipeline.
3. **Uniform interfaces** — all execution units use valid-in/valid-out with warp tags.
4. **Hide latency via warp switching** — multiple resident warps cover memory and long-latency operation delays.
5. **FPGA-friendly** — DSP slices for multiply, BRAMs for storage, no associative matching or multi-ported structures.
6. **Synchronous pipeline discipline.** Every cross-stage signal in the timing model is either REGISTERED forward (consumer reads producer's `current_*` next cycle, +1 cycle of pipeline depth) or COMBINATIONAL backward (producer asserts mid-cycle, consumer reads same cycle) or — where a same-cycle cone would be unroutable — REGISTERED backward: a stall computed this cycle and consumed as a committed level the next, which obliges a skid rank at every face a not-yet-frozen producer can reach during the lag (the writeback stall, spec §4.7). Backward edges default to COMBINATIONAL; reach for the registered form only when the physical cone forces it, and pay for the lag explicitly. When designing any new cross-stage edge, sketch both the forward data wire and the backward stall/control wire before writing code. If a proposed design has only a forward edge with a registered "response" or "accept" slot, you've reached for a state machine where a ready/stall wire is the canonical hardware answer. The evaluate sweep runs back-to-front so backward producers run before their consumers. See [/resources/timing_discipline.md](/resources/timing_discipline.md).

## Target Workload

Quantized LLM inference: INT8 weights × INT8 activations with INT32 accumulation for matrix operations, and the SFU's hardware piecewise-linear evaluation for nonlinear functions (softmax, GELU, SiLU, RMSNorm/LayerNorm, RoPE). The shipped flagship is GPT-2 124M. The next target is a Llama/Qwen3-class model at 4B–8B parameters on the multi-SM F2 machine (bring-up plan: [/project-plans/boldly-scaling-skua.md](/project-plans/boldly-scaling-skua.md)). The size and speed envelope is spec §9.3: HBM capacity bounds model size, and batch-1 decode is bound per SM by min(the tensor array's 16 B/cycle weight feed, the outstanding-read supply at the HBM controller's latency), never by aggregate HBM bandwidth, and batched decode by the weight pass plus the KV feed.

---

## Agent Definitions

Agent prompts live in `.claude/agents/`; operator procedures live as skills in `.claude/skills/`. Each agent has a focused responsibility and boundaries on what it may modify. The read-only agents carry `disallowedTools: Write, Edit, NotebookEdit` in their frontmatter, so the boundary is enforced for file edits, not only stated. Each agent's frontmatter `model` is the default it is actually used at; override per call only when the task warrants it.

| Agent | File | Model | Responsibility |
|-------|------|-------|---------------|
| **Implementation** | [`.claude/agents/implement.md`](.claude/agents/implement.md) | opus | Writes C++, SystemVerilog and kernel_cc code and updates the docs the trigger table requires. Verifies its own work with the build plus the targeted tests and lint for what it touched. Does not author tests, run the full regression, or benchmark. |
| **Test Authoring** | [`.claude/agents/test-author.md`](.claude/agents/test-author.md) | opus | Writes targeted Catch2 tests — and, for `/rtl/` changes, module testbenches, SVA properties and mutation arms — adversarially against the spec. Does not modify implementation code. |
| **Consolidation Review** | [`.claude/agents/consolidation-reviewer.md`](.claude/agents/consolidation-reviewer.md) | opus | Reads diffs over a git range and reports duplication, dead code, and accumulated cruft — sim, RTL, testbenches, build files and doc prose. Read-only. Used before final commits of large or multi-iteration changes. |
| **Adversarial Review** | [`.claude/agents/adversarial-reviewer.md`](.claude/agents/adversarial-reviewer.md) | fable | Hunts for correctness risks no mechanical gate can catch — shared sim/RTL errors, unsound invariants, cross-unit hangs, wrapper-semantics mismatches, doc claims the code does not honour — and reports each with a concrete failure scenario. Read-only. |
| **Documentation Auditor** | [`.claude/agents/doc-auditor.md`](.claude/agents/doc-auditor.md) | opus | Audits one doc section against the current code and reports severity-tagged misalignments. Read-only — returns findings, writes nothing. Dispatched by the `doc-alignment-audit` skill. |

### Running the gates

There is no validation agent: the orchestrator runs the gates directly, because they are mechanical and their pass/fail needs no model judgment. Dispatch a gate run to a background sub-agent only to keep a long log out of the main context, and then ask it for the summary lines and the failures verbatim, not an interpretation.

- **Build:** `cmake -B build && cmake --build build -j8`.
- **Regression (the hard gate):** `cmake --build build --target check` — `ctest -j`, CPU count capped at 8, excludes the `real_long` label, and sets `GPU_SIM_THREADS=1`. `check-long` runs only on explicit user request and is never a gate. A single test: `ctest --test-dir build -R <name> --output-on-failure`. A kind of test: `ctest --test-dir build -L <label>` with `sim_unit`, `lint`, `rtl_l0` / `rtl_l1` / `rtl_mut` / `rtl_l2` / `rtl_l3` (the ladder rungs) or `shelved` (the Quartus probe tops' lint).
- **RTL tier 1** is ctest too, all inside `check` (the test families per ladder rung are listed in `rtl/CLAUDE.md` § Validation tiers). Scope a unit with `-R '^rtl_.*<unit>'` while iterating. If a Verilated link fails with `undefined reference to V<top>___024root___eval`, the generated class list is stale — remove the `V*.dir` directories whose `.cmake` disagrees with their `.json` and reconfigure.
- **RTL tier 2** (asynchronous, remote, never blocks a session): the `vivado-fit` skill (the physical gate: unit, whole-SM, `soc_top` and `cl_core` probes on the worker's xcku5p at the F2 clocks) and the `f2-build` skill (HDK builds on the VU47P, on the user's request only). A change past tier 1 without a harvested Vivado result gets a `SYNTH-PENDING` entry in `UNTESTED.md`. RTL changes are judged on gate pass/fail, resources and Fmax, never on `bench_compare.py` cycle deltas.
- **Benchmarks:** `bash ./tests/run_workload_benchmarks.sh --build-dir build`; A/B with `python3 tools/bench_compare.py --baseline <git-ref>` (on an uncommitted tree, clear `tools/.bench_history.db` first or the cached baseline produces phantom deltas). Consume the `RESULT` / `SUMMARY` lines.
- Any command expected to run past ~10 minutes goes in the background (`run_in_background`, or `setsid nohup … &` for remote-flow holders); the foreground Bash cap kills it otherwise.

## Orchestration Model

**Default: single-agent.** Handle user requests directly in the main conversation. Dispatch sub-agents when the task genuinely benefits from them — parallel or well-partitioned implementation, adversarial test authoring, adversarial review, wide read-only audits — and shape the staffing to fit the task. There is no fixed dispatch sequence: which agents to use, in what order, at what parallelism, and with which models is a per-task judgment. The agent definitions above are the standing toolbox; their responsibility boundaries (who may modify code, who only reports) always hold.

Staffing heuristics that have worked here: cheaper models for well-specified mechanical implementation; mechanical gates (build, regression, lint) rather than model judgment for verification wherever a gate exists, and never a second model review layered over a solid mechanical gate; the strongest model (`fable`, the adversarial-reviewer) reserved for risks no gate can catch. Parallel implementers that edit overlapping trees run with `isolation: worktree` (worktrees branch from the current `HEAD`, per `worktree.baseRef` in `.claude/settings.json`).

Whatever the staffing, these decision rules are non-negotiable:

- **Regression hard gate.** All regressions must pass before benchmarking, before the next phase, and before any commit. A red gate means fix or revert — never proceed past it.
- **Escalate rather than loop.** If a fix would require changing the architectural spec, redesigning an interface, or the root cause is still ambiguous after two fix attempts, escalate to the user with the failing evidence and a diagnosis — do not attempt a third fix autonomously.
- **Consolidation review before large commits.** Before the final commit of any change that accumulated across 2+ fix iterations, ships ≥ 200 lines of net diff, or touches ≥ 5 files, dispatch the consolidation-reviewer over the change's full diff range (it runs on `opus`; override to `fable` for ≥ 500-line or multi-iteration work — that pass is the last chance to catch subtle semantic-equivalence issues).
- **Enumerate timing claims when dispatching test-author.** For changes that make or modify timing claims (latencies, throughput/pipelining, arbitration priorities, ordering rules, stall/eligibility gates, counter increment timing), list each claim — with its spec section and the file/function holding the logic — in the dispatch prompt. A missing entry usually means a missing test. If the change makes no timing claims, say so explicitly.
- **RTL test authoring waits for a settled microarchitecture.** For units under `/rtl/` in active microarchitectural iteration, substantial test authoring (directed L1 suites, SVA, mutation arms, lockstep models) is deferred until the unit settles (timing closed + fit harvested + sim realignment done); mechanical gates and existing collateral keep running throughout, and the unit carries an `UNTESTED.md` entry while the window is open. Every authoring/update pass — and every RTL bug found by any gate — is logged in the RTL Test-Yield Log in `resources/project_status.md`, zero-yield passes included. Full rule: `rtl/CLAUDE.md` § Test-authoring timing.

For **behavior-preserving multi-phase refactors** (regression-as-contract, no new behavior to test-author against), follow the checklist in [`/resources/refactor_workflow.md`](/resources/refactor_workflow.md). It skips test-authoring and makes consolidation review a first-class phase.

For **auditing documentation alignment** — checking the docs against the current code, either comprehensively or scoped to what changed since a git ref — follow the `doc-alignment-audit` skill (`.claude/skills/doc-alignment-audit/SKILL.md`). It dispatches read-only `doc-auditor` sub-agents, so invoke it only when the user asks to audit / validate / check doc alignment or to re-check docs after a code update. It reports findings into `audit_findings/`; it does not edit docs — resolutions are a separate, user-approved pass under the Documentation Sync rules.

For **adversarial review** — a changeset whose risks are semantic rather than mechanically gated (a new invariant or contract, a cross-unit handshake, a primitive-wrapper semantics claim, a sim/RTL realignment, a soundness argument in a kernel) — dispatch the `adversarial-reviewer` with the diff range and the specific risks you want attacked. Review findings are leads, not verdicts: confirm each against the code (or with a test) before acting on it. Skip it where a mechanical gate already covers the risk.

For **Vivado fits on the synthesis worker** — an L4 fit assertion, a whole-SM / `soc_top` / `cl_core` fit, a timing- or area-campaign round, clearing a `SYNTH-PENDING` entry, harvesting a finished fit — follow the `vivado-fit` skill (`.claude/skills/vivado-fit/SKILL.md`). Vivado on the worker's xcku5p is the per-change physical gate (`rtl/CLAUDE.md` rule 7); the machine and its rules are `resources/vivado_synthesis_worker.md`, and a campaign follows the method of `resources/rtl_timing_closure_playbook.md`.

For **F2 builds of the multi-SM custom-logic package** (`rtl/cl/cl_gpu_soc/` through the AWS HDK on the F2 build host) — follow the `f2-build` skill (`.claude/skills/f2-build/SKILL.md`). An F2 build is the final word on the deployed shape (placement across SLRs, the shell's clocks, slice occupancy), but no change waits on one, and the build host is billed while running: start it only for a task that needs it, and stop it before the session ends.

The `quartus-fit` skill (`.claude/skills/quartus-fit/SKILL.md`) drives the shelved Cyclone V flow. Use it only when the user asks for a Quartus or Cyclone V run.

The rules below (documentation verification, commit ownership, doc sync) apply regardless of staffing — direct work and sub-agent work alike.

### Orchestrator Responsibilities (always apply)

**Documentation verification before every commit:**
Before committing any changeset, verify every doc the **trigger table** (§ Documentation Sync) requires for the changes in the diff. This is a hard gate.

If a sub-agent reports that no spec update was needed, verify this against the trigger table before accepting it — the sub-agent may have missed a documentation obligation.

**Git commit ownership:**
- The orchestrator creates all commits. Sub-agents do not commit.
- Bundle the implementation, spec updates, and tests together in one atomic commit — docs ship in the same commit as the code that motivated them.
- After a session with major changes, ensure a commit with a clear message describing the changes exists.

**AGENTS.md ownership:**
The orchestrator owns `AGENTS.md`. Update it when:
- An agent's responsibilities or constraints change.
- A standing decision rule or gate is added or changed.
- A new documentation artifact is added to the project (add it to Key References).
- The project directory structure changes (update the Project Structure map).

---

## Documentation Sync

**Documentation must always reflect the current state of the codebase. A stale document is a bug.**

This rule applies in every context — sub-agent staffing, direct implementation, and any ad-hoc change regardless of scope. If code changes, the relevant documents change in the same commit.

Each kind of content has exactly one home: architecture → `gpu_architectural_spec.md`; current performance numbers, verdicts, and caveats → `resources/project_status.md` (rewritten in place, never appended); design history → the plan docs in `/project-plans/`; operating instructions → this file. Project narrative must not accrete into `AGENTS.md` or `README.md`.

### Document registry

| Document | What it describes | Owner |
|----------|------------------|-------|
| `resources/gpu_architectural_spec.md` | Authoritative architecture: ISA, pipeline, memory, interfaces, all design decisions | Implementation agent (writes); orchestrator (verifies) |
| `resources/project_status.md` | Current-state synthesis: capabilities, flagship numbers, bottleneck rankings, caveats, verdict register | Orchestrator |
| `resources/perf_sim_arch.md` | Every source file in the simulator and runner: purpose, key types, relationships | Implementation agent (writes); orchestrator (verifies) |
| `resources/trace_and_perf_counters.md` | Operator/tooling reference for `--trace`, `--trace-file`, the Chrome/Perfetto schema, and the `Stats` counter catalog | Implementation agent (writes); orchestrator (verifies) |
| `resources/onboarding.md` | Repository layout, key concepts, build/test/run instructions for new contributors | Orchestrator |
| `resources/refactor_workflow.md` | Phased checklist for behavior-preserving multi-step refactors | Orchestrator |
| `resources/rtl_timing_closure_playbook.md` | Repeatable procedure for RTL timing-closure campaigns: contract, round loop, report census, lever taxonomy, pivot triggers, staffing, failure modes | Orchestrator |
| `resources/kernel_cc_programming_model.md` | Writing kernels in CUDA-flavored C/C++ (the kernel_cc frontend): intrinsics, residual uniformity contract, ABI, `add_gpu_kernel()`, performance levers | Implementation agent (writes); orchestrator (verifies) |
| `resources/timing_discipline.md` | Cross-stage signaling discipline and the per-boundary inventory | Implementation agent (writes); orchestrator (verifies) |
| `resources/timing_reference_traces.md` | Clean-room hand-calculated cycle traces derived from the spec | Orchestrator (re-derived from the spec, never from sim output) |
| `resources/cpp_coding_standard.md`, `resources/rtl_coding_standard.md` | C++ and SystemVerilog style rules | Orchestrator |
| `rtl/CLAUDE.md` | The RTL tree contract: authorities, wrapper discipline, bring-up ladder, validation tiers, RTL doc triggers | Orchestrator |
| `resources/rtl_arch.md` | Every file in `/rtl/`: contract points, sim mirror, fit status, `.f`/CMake conventions | Implementation agent (writes); orchestrator (verifies) |
| `resources/rtl_units/<unit>.md` | Design note for one RTL unit: contract, schedule, invariants and what checks them, why it has this shape | Implementation agent (writes); orchestrator (verifies) |
| `resources/vivado_synthesis_worker.md`, `rtl/synth/vivado/README.md` | The Vivado gate flow on the synthesis worker; the Vivado probe registry and Xilinx resource census | Orchestrator |
| `resources/quartus_synthesis_worker.md` | The synthesis worker VM itself (kept current), and the shelved Quartus flow on it (not maintained) | Orchestrator |
| `resources/fpga_resource_budget.md`, `rtl/synth/probes/README.md` | Shelved-target records: the Cyclone V M10K/DSP ledger and the Quartus probe registry. Not maintained | — |
| `resources/aws_f2_target.md`, `rtl/cl/cl_gpu_soc/README.md` | The F2 platform, memory mapping and roofline; the CL package | Orchestrator |
| `.claude/agents/*.md`, `.claude/skills/*/SKILL.md` | Agent definitions and operator procedures | Orchestrator |
| `README.md` | Quick-start reference: features, layout, build, run, test, benchmark instructions | Orchestrator |
| `AGENTS.md` | Project context, agent definitions, orchestration workflow, documentation rules | Orchestrator |
| `UNTESTED.md` | Changes that passed regression but lack targeted test coverage | Orchestrator |

### Trigger table — what to update and when

| Change type | Required doc updates |
|-------------|---------------------|
| New or changed architectural behavior (pipeline, ISA, memory, interfaces) | `gpu_architectural_spec.md` (in-place edit, not a changelog entry) |
| Plan closeout, new flagship measurement, changed bottleneck ranking, or new standing verdict (measured negative / superseded / retired) | `resources/project_status.md` (rewrite the affected sections in place; do **not** append narrative to `AGENTS.md` or `README.md`) |
| Source file added, removed, or renamed | `perf_sim_arch.md` |
| Source file with significantly changed responsibilities | `perf_sim_arch.md` |
| New/changed trace event, counter track, `WarpTraceState`/`WarpRestReason`, CLI trace flag, or `Stats` field | `trace_and_perf_counters.md` |
| New top-level directory or major restructuring of the repo | `README.md` Repository Layout (the canonical detailed map) and `AGENTS.md` Project Structure (the terse agent-facing map); `resources/onboarding.md` only if its orientation pointers break |
| New feature or capability visible to users (new CLI flags, new execution mode, new benchmark) | `README.md`, `resources/onboarding.md` if it affects workflow |
| New documentation artifact created | `AGENTS.md` Key References |
| Any change under `/rtl/` | The RTL trigger additions in `/rtl/CLAUDE.md` apply **in addition to** this table (spec for architectural behavior, the Xilinx census in `rtl/synth/vivado/README.md` for `rtl/prim/` wrapper changes, `SYNTH-PENDING` entries in `UNTESTED.md` for changes awaiting a Vivado fit) |
| Changed schedule, invariant or shape rationale of an RTL unit that has a design note | `resources/rtl_units/<unit>.md` (in place; the source keeps the one-line invariant) |
| Agent prompt or workflow rule changed | `AGENTS.md` (the agent table and orchestration rules); a script, flag or path an agent or skill cites changed → that agent/skill file |
| New cross-stage accessor in the timing model | Lint passes (`tools/lint_timing_naming.py`, enforced via CTest target `timing_naming_lint`); signal diagram snapshot remains green (`signal_diagram_ast_snapshot`) |
| Change kept without targeted tests | Add entry to `UNTESTED.md` |
| Targeted tests committed for a logged change | Remove entry from `UNTESTED.md` |

### Direct implementation (no sub-agents)

When making changes directly — bug fixes, config changes, doc corrections, tooling changes, refactors — the same documentation obligations apply. The orchestrator is solely responsible for all updates since there is no implementation sub-agent.

**Before starting any direct change:**
- Read the relevant spec sections and source files first, and base changes on what they say.
- Identify which documents will need updating based on the trigger table above.

**Before committing a direct change:**
- Verify the build: `cmake -B build && cmake --build build -j8`.
- Walk the trigger table and confirm every applicable document has been updated.
- For macro structural changes (new directories, new major components, removed subsystems), explicitly check `README.md` and `resources/onboarding.md` — these are the most commonly forgotten.

---

## General Instructions

These apply to all agents and the orchestrator:

- **C (kernel_cc) is the target language for benchmark kernels.** Write new benchmarks and kernel changes in kernel_cc, not hand-written assembly. Poor compilation results (spills, code-size overflows, allocator misbehavior) are problems to be solved — in the toolchain passes, build flags, or source-level discipline per `resources/kernel_cc_programming_model.md` — never a reason to fall back to hand-rolled `.S`. The existing `.S` kernels remain as performance references / A-B parity canaries only; diagnose C-vs-`.S` gaps (spill counts, `unique_lines_histogram`, instruction ratios) and escalate compilation weaknesses as their own work items.
- When user instructions are ambiguous, surface the options under consideration and ask for clarification rather than silently picking one.
- Consult the documentation and implementation files before relying on any interface.
- When creating a new documentation artifact, use Markdown, place it in `./resources`, and add a pointer to the Key References section of `AGENTS.md`.
- Strictly adhere to the architectural spec. Ask before making assumptions or deviations.
- Strictly adhere to the coding standard documentation (`/resources/cpp_coding_standard.md`). Cross-stage accessors in the timing model follow the prefix / postfix / polarity rules documented in `/resources/cpp_coding_standard.md` § Cross-stage accessor naming; the rationale and per-boundary inventory are in `/resources/timing_discipline.md`.
- **Code comments are timeless.** A comment describes the code as it is today, never the repo's history. Never reference `project-plans/` documents, their phase/deliverable/defect numbering ("Phase 3 of <plan>", "P5", "deliverable 9", "defect D6"), or evolution narrative ("previously", "the old code", "added in Phase 2", "since <plan> landed") in any source file — including test files, kernel headers, and CMakeLists comments. State needed rationale in place, briefly and in present tense, or cite the architectural spec section or the unit's design note; design history belongs in the plan docs and git history. What a comment may hold, the header and block budgets, and where derivations, measurements and soundness arguments go instead are `resources/cpp_coding_standard.md` § Comments and `resources/rtl_coding_standard.md` § Comments; `tools/check_comment_only.py --base <ref>` proves a change touched comments only. A regression test's comment states the hazard it guards as a counterfactual ("a completion check against `WARP_SIZE` would hang a divergent load"), not the timeline of the bug it once fixed. Kernel-internal structure labels (an algorithm's "phase 4"), clock/pipeline "phase", and the spec's own "Phase 1" versioning vocabulary are fine — the test is whether the word makes sense to a reader who has never seen the plan docs. Enforced mechanically by `tools/lint_no_plan_refs.py` (CTest target `no_plan_refs_lint`); phase/evolution phrasing is not lintable, so review for it.
- **Never name work by its plan codename.** Plan documents carry randomly generated codenames (bird names and the like); those names are filing labels for the docs, not descriptions of anything. Never use one as the way to refer to work that was done — not in commit messages, PR descriptions, status reports, `resources/project_status.md`, plan docs, `UNTESTED.md` entries, agent dispatch prompts, or user-facing prose (source files are already covered by the timeless-comments rule above). Describe the work by what it actually was: "the reconvergence-stack bring-up" or "the divide-unit narrow rebuild", not "redshank" or "the falcon work". The reader must be able to tell what changed without opening `/project-plans/`. Citing a plan document by its path as a pointer to the full history is fine, but the surrounding sentence must stand on its own without it; the same goes for deliverable/defect identifiers ("P46", "D1") — say what the item was and add the identifier only as a parenthetical for readers cross-referencing the plan.
- When creating new sources of build artifacts, update the global `.gitignore` to exclude them from tracking.
- Use `bash ./tests/run_workload_benchmarks.sh --build-dir build` as the canonical workload benchmark entry point. Benchmark automation and validation should consume its `RESULT` and `SUMMARY` lines rather than scraping individual benchmark binaries directly. It runs benchmarks **concurrently by default** (`--jobs`, default = CPU count capped at 8; `--jobs 1` for a serial sweep) — every reported number is a simulated quantity and the output order is canonical, so a parallel sweep is byte-identical to a serial one. The test suite has the same property: prefer `cmake --build build --target check` (`ctest -j`) over bare serial `ctest`.
- Use `python3 tools/bench_compare.py --baseline <git-ref>` for A/B benchmark comparisons when evaluating architectural changes. The tool builds the baseline in a temporary worktree, runs all benchmarks, computes deltas, and stores results in a local SQLite database for trend analysis. All benchmark binaries in the suite support `--json` for structured output (C-primary entries first; the hand-written `.S` reference baselines follow). Key flags: `--bench <name>` to filter, `--threshold <pct>` to control highlighting, `--history <bench>` to view trends, `--jobs <n>` to bound the concurrent sweep (default CPU count capped at 8; parallel and serial sweeps report identical numbers). The sweep includes the flagship GPT-2 short-sequence entries (`gpt2_prefill_cc`, `gpt2_decode_gen_cc`, `gpt2_decode_batch_cc`); filter with `--bench` for a quick kernel-only pass.
