# Onboarding Guide

This guide is for a new human contributor to the FPGA GPU Accelerator project. Read it top-to-bottom once, then use the linked references as needed.

---

## What This Project Is

A from-scratch GPU simulator and architectural design targeting FPGA synthesis. The goal is a single **streaming multiprocessor (SM)** — similar in concept to an NVIDIA SM — that executes SIMT workloads using the **RISC-V RV32IM ISA** plus two custom instructions, ultimately running quantized LLM inference (INT8 weights × INT8 activations).

The primary deliverable is a **cycle-accurate C++ performance simulator** that models the full pipeline: Fetch → Decode → Issue → Operand Collect → Execute → Writeback. (Dispatch is a "pull model" with no dedicated stage — see *How the Simulator Is Structured* below.) A synthesizable SystemVerilog implementation is being brought up incrementally under `/rtl/` (governed by `rtl/CLAUDE.md`), with the simulator kept realigned to RTL-measured truth. For what is built, what runs end-to-end (GPT-2 124M inference, bit-exact), and the current measured numbers, see [`project_status.md`](project_status.md).

---

## Orientation: Key Concepts

### SIMT Execution

Each **warp** is 32 threads that execute the same instruction in lockstep. The SM holds 4–8 resident warps simultaneously. While one warp stalls (waiting for memory, divide, etc.), the scheduler switches to another warp. This hides latency.

The ISA is vanilla **RV32IM** (integer + multiply/divide) plus:

- **`TMMA.LO rd, rs1, imm12`** / **`TMMA.HI rd, rs1, imm12`** — enqueue a 16×16×16 INT8 tile multiply-accumulate on the weight-stationary tensor core, writing output columns 0–15 (`LO`) or 16–31 (`HI`). `rs1` names the GPR holding the activation SMEM byte base; the `rd` *field* is read as the weight SMEM byte base — not written (`has_rd = false`), routed onto the existing rs2 gather path as a field mux, so `TMMA` costs the same single operand-collector cycle as a plain `MUL` and needs no third GPRF port. `imm12` is the TMEM base row. Both tiles are row-major INT8 in shared memory; the result accumulates (`+=`, wrapping INT32) into a dedicated **SM-global Tensor Memory** (TMEM), *not* the GPRF and *not* per-lane (a dedicated file — §7.1 of the spec). `TMMA` is **async**: it enqueues into the tensor orchestrator's FIFO and returns immediately, presenting nothing at the writeback arbiter.
- **`TMEMRD rd, imm12`** — reads one full TMEM row out to all 32 GPRF lanes (column `c` → lane `c`). The **only** TMEM-reading instruction, and the only TMEM op that skips the orchestrator FIFO — it is also **ungated on the outstanding-tensor counter** (§4.3): it issues at any outstanding count (one structural row-parity read-port gate, §4.3/§7.1, may defer its issue but confers no ordering), and ordering it against the issuing warp's own queued TMEM writes is software's `TWAIT` discipline (reading a still-pending row is UNPREDICTABLE, §7.1). Runs on the **ALU** as an ordinary GPRF writeback (1-cycle unit latency, normal writeback-bitmap slot), unlike the async ops below.
- **`TMEMZ imm12`** — zeros a full TMEM row (all 32 columns), overwrite semantics. Async, rides the tensor orchestrator FIFO like `TMMA`. Use before a `TMMA` pair that should overwrite a tile rather than accumulate onto stale data (`TMMA` always accumulates).
- **`TMEMLD rs1, imm12`** — overwrites a full TMEM row from a single 32-word shared-memory burst read (`tmem[row][c] ← smem_word(gpr[rs1] + 4*c)`); unlike `SHLD`, the immediate is the TMEM row only and is **not** added to the address. Reuses the `custom-2` opcode's previously-reserved `funct3=0x3` slot. Routes to the tensor orchestrator's FIFO like `TMMA`/`TMEMZ`, not to the LD/ST path.
- **`TWAIT imm12`** — issue-stage gate (like `BARRIER`, not a dispatched instruction): the issuing warp stalls until its own outstanding-tensor counter is `≤ imm12` (wait_group semantics; `imm12 = 0` is the full producer-side drain, nonzero releases with up to `imm12` of the warp's own tensor ops still outstanding — the double-buffer overlap idiom, spec §2.5). Needed before restaging an SMEM tile a still-in-flight `TMMA` might still be reading (the async write-after-read hazard) — paired with `BARRIER`, it is also the mechanism for a safe cross-warp TMEM producer/consumer handoff (`TWAIT` the producer's own writes to completion, *then* `BARRIER`, so consumers' `TMEMRD`s see finished data).
- **`SFU rd, rs1, imm12`** / **`TLOOKUP rd, rs1, imm12`** — the special-function unit. `SFU` (`imm12[3:0]` = function ID) evaluates a nonlinear function (EXP2NEG, RECIP/RECIP_NORM, RSQRT, SiLU, GELU, sigmoid, tanh, SIN/COS, LOG2) through a hardware piecewise-linear interpolator over a host-loaded table + descriptor image; `TLOOKUP` is the legacy raw table read over the same BRAM. Both share one execution unit; warp latency is `ceil(32/num_sfu_lanes) + 8` = 24 cycles at the default 2 lanes (spec §2.3).
- **`SHLD rd, rs1, imm12`** / **`SHST rs2, imm12(rs1)`** — per-SM shared-memory (scratchpad) load and store (GPRF). Custom-2 / custom-3 opcodes (`funct3=0x2`), encoded as I-type/S-type loads/stores so the AGU's `rs1 + imm` math is reused unchanged. Word-only, 4-byte aligned. Bank conflicts serialize a warp's 32 word accesses to (max distinct words per bank) cycles, broadcast-merged for same-word reads. See `SimConfig::shared_mem_*` for size/banks/latency knobs and §2.4 / §5.7 of the spec. While the tensor core's SMEM streamer is filling its operand staging buffer (or running a `TMEMLD` burst), it holds the banks' **read ports** exclusively with absolute priority — but that window is now only the fill (a few cycles per tile, §4.6.1/§5.7), not the whole tile period, so a queued `SHLD` is no longer starved by a run of tensor tiles. `SHST` drains concurrently on the independent write ports under the default simple-dual-port banks (`shared_mem_dual_port`; read-during-write hazards against the stream are software's responsibility).
- **`CPSHAPE rs1, rs2` / `CPASYNC rs1, rs2` / `CPWAIT imm12`** — the asynchronous **copy engine** (custom-2 `funct3 = 0x5/0x4/0x6`, spec §2.7): a fixed-function 2D-strided global→SMEM mover. `CPSHAPE` latches a per-warp shape register (global row stride; packed rows/row-bytes/mode), `CPASYNC` enqueues one copy descriptor (global base, SMEM base; LINEAR or swizzled TILE destination walk) and increments the warp's outstanding-copy counter, `CPWAIT` is the `TWAIT`-shaped wait_group gate on that counter. The engine rides the external-memory transport as an id-range client and has absolute priority on the scratchpad write ports (§4.6.2, §5.3.4, §5.7). `matmul_shared` stages its operands this way; kernels with computed operands or pre-tiled blob sources stay on SIMT staging — the boundary rule is in `resources/kernel_cc_programming_model.md`.
- **`BARRIER`** — all-warp synchronization (the `__syncthreads()` analog). Custom-2 opcode at `funct3=0x0` (sharing `SHLD`'s opcode), no operands. With no thread blocks, it synchronizes every resident warp on the SM. It is a functional no-op implemented purely as an issue-stage gate in the warp scheduler: a warp parks on issuing `BARRIER` and resumes only once every resident warp has arrived. Pairs with the scratchpad for producer/consumer patterns (`SHST` → `BARRIER` → `SHLD`), and with `TWAIT` for TMEM producer/consumer patterns (`TWAIT` → `BARRIER` → `TMEMRD`). See §2.5 / §4.9 of the spec.

### Register File

Each of the 32 threads in a warp has its own copy of the 32 RISC-V registers. Register `r0` is always zero. Kernel arguments arrive in `r1`–`r6` at startup.

Separately, the tensor core has a dedicated **SM-global Tensor Memory** (TMEM, spec §7.1) — 32 banks (columns) × 32-bit × 512 rows by default, one shared address space for *all* resident warps, not a per-lane structure like the GPRF. The tensor orchestrator is TMEM's **sole writer** (`TMMA` accumulates, `TMEMLD`/`TMEMZ` overwrite); `TMEMRD` is its **sole reader**. TMEM has no presence on the writeback arbiter at all — the orchestrator writes it directly — and tracks in-flight writes via a per-warp **outstanding-tensor counter** (§8) rather than a per-register scoreboard pending bit.

---

## Repository Layout

```
AGENTS.md                  Workflow rules and agent definitions — READ THIS
README.md                  Quick-start reference
UNTESTED.md                Log of changes lacking targeted tests

sim/                       C++ performance simulator (library)
  include/gpu_sim/           Public headers — start here when reading code
  src/functional/            Functional model (ISA execution, ALU, memory)
  src/timing/                Timing model (pipeline stages, execution units)
  src/                       Decoder, stats, config, ELF loader
  tests/                     Catch2 unit tests

runner/                    Entry point and backend abstraction
  src/main.cpp               CLI entry point
  src/backends/              perf_sim backend (wraps functional + timing models)

rtl/                       Synthesizable SystemVerilog SM (RTL effort; rtl/CLAUDE.md is the
                           tree contract, resources/rtl_coding_standard.md the style guide).
                           prim/ = device-primitive wrappers, common/ = generic building
                           blocks, core/ = SM logic, tb/ = Verilator TBs, formal/ = SVA,
                           synth/vivado/ = remote Vivado fit assertions (the gate), cl/ = AWS F2
                           custom-logic packages (stock HDK CL_DIRs -- the one place vendor
                           IP is instantiated). The tier-1 gates
                           register as CTests (rtl_lint_*, rtl_yosys_smoke_*, rtl_tb_*), so
                           the ordinary check target covers them; the devcontainer ships
                           Verilator/yosys on PATH at /opt/oss-cad-suite/bin

kernel_cc/                 CUDA-flavored C/C++ kernel frontend (compiles to RISC-V ELF)
  include/gpu.h              Intrinsics + CUDA aliases; runtime/ has crt0 + linker template
  cmake/AddGpuKernel.cmake   add_gpu_kernel() helper; examples/ has worked C ports

tests/                     Workload benchmarks and ISA compliance
  riscv-isa/                 Official RISC-V ISA compliance test flow
  *_cc/                      C-primary workload benches (kernel_cc is the target language; a
                              paired non-_cc directory is the hand-written .S reference
                              baseline). Flagships: gpt2_prefill_cc/ (12-layer GPT-2 prefill
                              at any prompt length) and gpt2_decode_cc/ (decode, batched
                              decode, arbitrary-prompt generation via tools/gpt2_generate.py).
                              The full per-directory map is in README.md § Repository Layout;
                              gates and measured numbers in resources/project_status.md
  synthetic/                 Targeted spec-edge kernels
  run_workload_benchmarks.sh   Canonical benchmark runner

tools/                     Developer tooling (Python)
  divergence_pass.py         Warp-divergence assembly instrumentation pass (SETRPC/JOIN insertion,
                              uniform-branch pruning); runs automatically inside add_gpu_kernel()
  bench_compare.py           A/B benchmark comparison and history tracking
  gpt2_generate.py           Text-in / text-out demo driver: tokenize a prompt, run
                              gpt2_generate_cc_bench on it, detokenize the completion, print
                              the cycle split (--verify gates the ids against gpt2_model.py,
                              --verify-logits also every step's int32 logits row)
  lint_timing_naming.py      Cross-stage accessor-naming lint (CTest: timing_naming_lint)
  lint_no_plan_refs.py       No plan-doc references in source comments (CTest: no_plan_refs_lint)
  lint_history_vocab.py      No history, measurements or plan ids in comments (CTest: history_vocab_lint)
  lint_comment_budget.py     Per-file comment budget ratchet, comment_budget.json (CTest: comment_budget_lint)
  lint_comment_refs.py       Cited spec sections, paths and sim symbols exist (CTest: comment_refs_lint)
  check_comment_only.py      Proves a change touched comments only (its tests: CTest check_comment_only)
  comment_strip.py           Shared comment/code splitter and source-tree reader for the comment tools and the mutant drift guard
  check_sim_rtl_constants.py Sim timing constants vs. the RTL packages (CTest: sim_rtl_constants)
  rtl_equiv.sh               Yosys equivalence of an RTL unit against the same unit at a git ref
  quartus_compare.py         Fit-report census/diff for the shelved Quartus flow (summary / entity / diff over the reports
                              harvest.sh pulls into rtl/synth/probes/results/<job>/)
  render_signal_diagram.py   Architecture-poster renderer (DOT/Mermaid/draw.io/SVG/PNG)
  diagram_extract_ast.py     libclang signal-flow extractor (default --source=ast)

resources/                 All design and simulator documentation
  gpu_architectural_spec.md   THE source of truth for all architecture decisions
  project_status.md           Current state: capabilities, measured numbers, caveats, verdicts
  perf_sim_arch.md            Every simulator file documented (start here for the codebase map)
  trace_and_perf_counters.md  Trace generation + Stats performance-counter reference
  cpp_coding_standard.md      Naming, formatting, ownership conventions
  timing_discipline.md        Cross-stage signaling discipline for timing-model stages
  refactor_workflow.md        Phased checklist for behavior-preserving refactors
  RISCV_CARD.md               RISC-V ISA reference card
```

---

## The Two Most Important Documents

1. **`/resources/gpu_architectural_spec.md`** — the complete architectural specification. Before touching any pipeline behavior, ISA semantics, memory system, or execution unit, read the relevant section. If the spec and the code disagree, the spec wins (or you file an issue). Never make architectural assumptions without consulting it.

2. **`/resources/perf_sim_arch.md`** — a file-by-file reference for every source file in the simulator. Use this as a map when navigating the codebase: it describes each file's purpose, public interface, and key methods.

---

## How the Simulator Is Structured

The simulator has two layers that run together:

| Layer | What it does |
|-------|-------------|
| **Functional model** (`sim/src/functional/`) | Executes instructions correctly — computes results, updates register state, performs memory operations. Think of it as the ISA oracle. |
| **Timing model** (`sim/src/timing/`) | Models pipeline timing — when instructions issue, when results are available, how stalls propagate. It calls into the functional model at issue time to get a `TraceEvent` with pre-computed results, then moves that data through the pipeline. |

The two models communicate through **`TraceEvent`** structs (see `include/gpu_sim/trace_event.h`). The functional model fills a `TraceEvent` with per-lane results; the timing model uses those results when the writeback stage fires.

### Pipeline stages (in order)

1. **FetchStage** — round-robin across warps, fills each warp's instruction buffer. Uses a static branch predictor (backward branches predicted taken, forward not taken).
2. **DecodeStage** — decodes raw instruction words into `DecodedInstruction` structs.
3. **WarpScheduler** — picks an eligible warp each cycle (buffer non-empty, scoreboard clear, no issue hazard). Issue-hazard checks come from the scheduler's own *issue bookkeeping* — per-unit structural-hazard countdowns, a binding writeback-slot bitmap, LDST FIFO-occupancy accounting — not from polling downstream stages. Calls `FunctionalModel::execute()` here.
4. **OperandCollector** — models a uniform **1-cycle** operand read delay for every instruction (`TMMA` reads its weight base through the `rd`-field mux on the existing two-source gather path, so it needs no extra gather cycle or third GPRF port either).
5. **Execution units** — ALU (1 cycle; also the owner of branch resolution and `TMEMRD`, the TMEM row→GPR read-back), MultiplyUnit (pipelined scalar `MUL`, configurable depth; `num_multiply_lanes` wide, default 4 — a warp drains through in `ceil(32/lanes)` groups), TensorUnit (the tensor orchestrator: a FIFO of queued `TMMA`/`TMEMLD`/`TMEMZ` ops driving the 16×16 weight-stationary dot-product array and its dedicated SMEM streamer — off-arbiter, async completion via a backward per-warp counter-decrement wire), DivideUnit (iterative), LdStUnit (cache + MSHR), SfuUnit (the special-function PWL evaluator; also serves raw `TLOOKUP`). Each unit pulls its input from the operand collector's committed output and self-selects by target unit (the "pull model" — there is no separate dispatch stage).
6. **WritebackArbiter** — a **single GPRF port**, fixed-priority: a variable-latency load (via its gather buffer) wins over a shared-memory completion, which wins over a ready fixed-latency unit; the preempted source holds while the arbiter's registered writeback stall freezes the issue/execute domain on the following cycle (each fixed-latency unit keeps a skid rank of the result its pipeline would otherwise overwrite, so no issue-to-writeback offset changes). There is no separate accumulator/TMEM port — the tensor orchestrator is TMEM's sole writer and writes it directly, so `TMMA`/`TMEMLD`/`TMEMZ` never contend for the writeback port at all; `TMEMRD` is the only TMEM-adjacent op that uses this port, and it does so as an ordinary ALU-path source like any other ALU op.

### Scoreboard

The scoreboard (`include/gpu_sim/timing/scoreboard.h`) tracks in-flight GPRF destination registers via a pending bit per (warp, register), plus **one outstanding-tensor counter per warp** that replaces the old per-warp accumulator pending array. An instruction cannot issue if any of its GPRF source registers (or its GPRF `rd`) has a pending write; `TMMA`'s `rd`-field register is checked as an ordinary RAW source, not a WAW destination, since the instruction never writes the GPRF. The outstanding-tensor counter is incremented at issue for every `TMMA`/`TMEMLD`/`TMEMZ` and decremented by the tensor orchestrator's backward completion wire when that op's TMEM write commits; it gates exactly one thing — `TWAIT imm` is ineligible while the counter is `> imm`. `TMEMRD` is **not** gated (spec §4.3): it issues like any ALU-path op, and a read of a row one of the warp's own not-yet-retired tensor ops targets is UNPREDICTABLE, so software must place a `TWAIT` first (the timing model's observation-only `TmemHazardTracker` aborts the run on a violation). `TMMA`/`TMEMLD`/`TMEMZ` need no scoreboard ordering against each other — the orchestrator's single FIFO retires every warp's TMEM writes in issue order by construction. The scoreboard is double-buffered: `set_pending` at issue, `clear_pending` at writeback, with `seed_next`/`commit` called once per cycle; the outstanding-tensor counter lives in the same double-buffered state.

### Cross-stage signaling discipline

The timing model is a faithful **synchronous-pipeline** model — this is Principle 6 in `CLAUDE.md`, and the canonical rules live in [`/resources/timing_discipline.md`](timing_discipline.md). Every stage implements the `PipelineStage` contract (`seed_next` / `evaluate` / `commit` / `reset`), and each `tick()` runs three steps: `seed_next()` copies carry-forward state `current_* → next_*`; the `evaluate()` sweep runs back-to-front and writes each stage's `next_*`; `commit()` flips `next_* → current_*`. The discipline has exactly two kinds of cross-stage edge — a **REGISTERED forward** edge (the consumer reads the producer's committed `current_*` one cycle later; every forward data path) and a **COMBINATIONAL backward** control edge (a same-cycle back-pressure or redirect signal, `next_*`). There are no combinational-forward data edges. The Scoreboard is the canonical REGISTERED reference.

**How does back-pressure work?** Two patterns. A *stall computed from committed state* is a REGISTERED `current_*()` accessor the upstream stage reads inline. A *transient stall* is a COMBINATIONAL `next_*()` signal the downstream stage asserts this cycle and the upstream stage reads the same cycle (the cache stall, the branch redirect). The writeback stall is the REGISTERED-backward case: the arbiter computes it this cycle, and every consumer reads `current_writeback_stalled()` next cycle — a one-cycle lag covered by a skid rank at each producer face. And the **warp scheduler does not use back-pressure at all on the issue path** — instead of reading downstream `busy` signals it predicts unit and writeback-port availability from its own issue-history bookkeeping (the per-unit countdowns and the writeback bitmap; see the WarpScheduler stage above). That bookkeeping pattern is the answer when you wonder "how does the scheduler know not to over-issue?".

### Memory system

- **L1 data cache** — direct-mapped, write-through, write-around (a store miss goes straight to the write buffer under byte enables; only a store that finds a same-line fill already in flight allocates). Parameterizable size and line size.
- **MSHRs** — allow multiple outstanding cache misses (non-blocking cache).
- **Address coalescing** — LD/ST instructions from a single warp may access multiple addresses; the coalescing unit merges requests to the same cache line.
- **`SFU`/`TLOOKUP`** bypass the data cache entirely (dedicated table BRAM).
- **External DRAM backend (test vs. bench split)** — the simulator picks between two backends behind the same `ExternalMemoryInterface`:
  - `fixed` (default) — `FixedLatencyMemory`, every request completes after exactly `external_memory_latency_cycles`. Used by all unit tests so cycle counts are predictable.
  - `dramsim3` — `DRAMSim3Memory`, a thin wrapper over upstream DRAMSim3 configured as DDR3-800 (`sim/configs/dram/DDR3_4Gb_x16_800.ini`). Used by performance benchmarks so numbers reflect real DDR3 bandwidth, bank/bus contention, and row-buffer locality. Selected by `SimConfig::memory_backend = "dramsim3"` (or `--memory-backend=dramsim3` on the bench/runner CLI).
  - `hbm_f2` — the AWS F2 deployment path: the per-SM port splitter over Avalon→AXI3 bridge models (`HbmF2Channel`) on one shared `HbmFabric` — register slices, the HBM IP's ports and switch, the 32 HBM2 pseudo-channels as one DRAMSim3 engine (`sim/configs/dram/HBM2_F2_x64_pc.ini`). Built at every SM count; the way to simulate multi-SM performance for the deployment target. Selected by `--memory-backend=hbm_f2`.
  - Architectural details (CDC FIFO model, chunked transfers, reserved request-FIFO regions, the F2 path's crossings and slice map) are in `gpu_architectural_spec.md` §5.6.

---

## Build

Requires: CMake 3.16+, a C++17 compiler. Cross-compiler (`riscv32-unknown-elf-gcc` or similar) is needed only for benchmark kernels.

```bash
cmake -B build
cmake --build build -j8
```

Outputs:
- `build/runner/gpu_sim` — the simulator executable
- `build/sim/tests/test_*` — unit test binaries

---

## Running the Simulator

```bash
# Basic run (timing simulation)
./build/runner/gpu_sim program.elf

# Functional-only (no timing model)
./build/runner/gpu_sim program.elf --functional-only

# Override warp count
./build/runner/gpu_sim program.elf --num-warps=8

# Load lookup table and data
./build/runner/gpu_sim program.elf --lookup-table=table.bin --data=input.bin@0x2000

# Emit stats as JSON
./build/runner/gpu_sim program.elf --json

# Emit human-readable trace to stderr
./build/runner/gpu_sim program.elf --trace

# Emit structured Chrome/Perfetto trace
./build/runner/gpu_sim program.elf --trace-file=trace.json

# Multi-SM lockstep timing: N timing models on one machine clock over one shared memory
./build/runner/gpu_sim program.elf --num-sms=2

# The Verilated RTL backends (built when Verilator is found): one SM, the soc at 2 or 6 SMs,
# or the F2 CL core (1 or 2 SMs; --memory-backend=hbm_f2 puts the simulator's HBM fabric
# behind it)
./build/runner/gpu_sim program.elf --backend=rtl
./build/runner/gpu_sim program.elf --backend=rtl_soc --num-sms=2
./build/runner/gpu_sim program.elf --backend=rtl_cl --num-sms=2 --memory-backend=hbm_f2 \
    --hbm-slice-map=passthrough --hbm-ch-sel-lsb=12
```

The `rtl` and `rtl_soc` backends print `Kernel cycles (launch to quiet):` beside `Total cycles:` — the count to compare against `perf_sim`'s; `rtl_cl`'s `Total cycles:` is the hardware CYCLE register. For the sim-vs-RTL tooling — `--rtl-mem-delay`, `--issue-boundary-trace` on the rtl backend, `tools/issue_stream_diff.py` and `tests/rtl_e2e/run_issue_diff.sh` / `run_kernel_diff.sh` — see the README's backend section.

For the complete reference on trace generation (track layout, event schema, Perfetto workflow) and the full `Stats` performance-counter catalog, see [`/resources/trace_and_perf_counters.md`](trace_and_perf_counters.md).

Kernel arguments are passed as `--arg0=N` through `--arg5=N` and arrive in registers `r1`–`r6`.

**Exit codes.** `gpu_sim` returns a distinct code per outcome (defined in `runner/include/runner/exit_codes.h`): `0` = clean completion (all warps retired), `2` = panic (whole-SM `EBREAK`/fault; a `PANIC: warp= pc= cause=` line goes to stderr, plus `drain_timeout=1` if the post-panic drain stalled), `3` = timeout/hang (`--max-cycles` exhausted with work remaining), `4` = load/config error (bad image, config, lookup table, `--data`, or invocation). Value `1` is unused so an uncaught-exception crash stays distinguishable; downstream `!= 0` checks still mean "failed".

---

## Writing Kernels: the Divergence Pass

Kernels written in `kernel_cc` (see `kernel_cc/examples/`) can use ordinary
lane-varying `if`/`for`/`while` — a bounds guard on `lane_id`, a data-dependent
loop trip count, whatever the C source needs. This works without any extra
effort from the kernel author: `add_gpu_kernel()` (`kernel_cc/cmake/AddGpuKernel.cmake`)
compiles each source to assembly, then runs it through `tools/divergence_pass.py`,
which inserts the `SETRPC`/`JOIN` reconvergence instructions the hardware's
active-mask/reconvergence-stack scheme needs (spec §2.6), before assembling
and linking as usual. You do not invoke the pass yourself and do not write
`SETRPC`/`JOIN` by hand in a C kernel — it is purely a build-pipeline step.

**If the pass rejects a kernel** (a build-time error naming a function), the
cause is one of a small number of static checks: a non-`ret` indirect jump
(a jump table — should not occur under the forced `-fno-jump-tables`), a
cross-function `tail` call, worst-case divergence-stack nesting past
`--max-depth` (default 32), or a `SETRPC`→`JOIN` span exceeding the B-type
±4094-byte immediate reach. The error message names the function and the
specific limit; see `tools/divergence_pass.py`'s module docstring for the
full check list, and `resources/kernel_cc_programming_model.md`'s "residual
uniformity contract" section for what each limit means for kernel authors.
`tools/test_divergence_pass.py` (CTest-registered) is the pass's own
regression suite and a good source of worked examples if you need to see a
specific check trigger.

---

## Testing

### Unit tests

```bash
cmake --build build --target check       # ctest -j -LE real_long (the standing regression)
cmake --build build --target check-long  # the excluded long sweeps (sets the GPU_RUN_LONG_TESTS=1 opt-in)
ctest --test-dir build --output-on-failure   # serial; real_long tests SKIP without the opt-in
```

The `check` target is the regression gate: it runs the suite concurrently (CPU count, capped at 8) and excludes the `real_long` label — the multi-minute Python-validated inference sweeps (`gpt2_generate_real_long`, `gpt2_prefill_real_ref_t200`/`_t288`). Those sweeps are not part of the gate and are hard-gated behind an explicit opt-in: each is wrapped in `tests/common/long_test_guard.sh`, so any ctest invocation without `GPU_RUN_LONG_TESTS=1` in the environment (bare `ctest`, `ctest -R gpt2`, even `ctest -L real_long`) skips them instantly. `check-long` sets the opt-in and runs them on explicit request only. Every test is one simulator process reporting simulated cycles, so parallelism changes wall time only; `check` and `check-long` set `GPU_SIM_THREADS=1`, so a multi-SM or `hbm_f2` simulation runs on one thread (why: `SimConfig::sim_threads`). Bare `ctest` stays serial (CTest has no configure-time default); export `CTEST_PARALLEL_LEVEL=8` to parallelize direct invocations.

Tests live in `sim/tests/`. Each `test_*.cpp` covers a specific subsystem (cache, decoder, scoreboard, branch predictor, timing components, etc.). Top-level CTest also runs Python tooling checks: `timing_naming_lint` and `signal_diagram_ast_snapshot` for timing discipline, `no_plan_refs_lint` (source comments must not reference `project-plans/` documents — state rationale in place or cite the spec), the comment lints `history_vocab_lint`, `comment_budget_lint` and `comment_refs_lint`, and `sim_rtl_constants`. CTest labels scope a run with `ctest --test-dir build -L <label>`: `lint` (the source-tree checks and their self-tests, including `rtl_filelists` and `rtl_style_lint`), `sim_unit` (the Catch2 suites), `rtl_l0` (`rtl_lint_*`, `rtl_yosys_smoke_*`, `rtl_slang_<unit>`), `rtl_l1` (module testbenches), `rtl_mut` (mutation gates), `rtl_l2` (trace replay), `rtl_l3` (lockstep) and `shelved` (the Quartus probe tops), with `sim_unit`, `rtl_l2` and `rtl_l3` applied only under CMake 3.28 or newer, and `timing_naming_lint_selftest` tests the cross-stage lint's evaluation-order check. What a comment may say, its size, and where a longer argument goes (an RTL unit's design note under `resources/rtl_units/`) are the "Comments" sections of `resources/cpp_coding_standard.md` and `resources/rtl_coding_standard.md`.

The tensor core's behavioral reference lives across six dedicated files — `test_tensor_memory.cpp` (TMEM read/write/overwrite/accumulate semantics), `test_tensor_orchestrator.cpp` (FIFO ordering, tile timing, back-to-back double-buffering), `test_tensor_backpressure.cpp` (tensor-FIFO occupancy gating at issue), `test_twait_interlock.cpp` (the `TWAIT` gate and the counter-ungated-`TMEMRD` readback contract), `test_tmem_hazard_tracker.cpp` (the same-warp TMEMRD hazard checker), and `test_smem_stream_arbitration.cpp` (the SMEM-streamer ownership handshake and stream-end release) — plus Group E of `test_reference_traces.cpp`, which cross-checks the orchestrator's cycle-by-cycle timing against the hand-derived traces in `resources/timing_reference_traces.md`.

Warp divergence's behavioral reference is spread similarly: `sim/tests/test_divergence_functional.cpp` (active-mask/reconvergence-stack semantics in the functional model — push/switch/merge/no-op, the uniform-only-op panics, masked `TMEMRD`), Group F of `test_reference_traces.cpp` (the timing-model control path against the hand-derived divergent-branch/JOIN traces in `resources/timing_reference_traces.md`), `tools/test_divergence_pass.py` (the instrumentation pass itself — CFG/IPDOM construction, ret unification, uniform-branch pruning, the static build-time checks), and `tests/gemv_ragged_cc/` (the end-to-end ragged-row GEMV demonstration bench, exercising real runtime divergence through the full build pipeline).

The devcontainer installs the tooling these checks need: Graphviz for diagram rendering plus a version-matched clang/libclang/Python binding stack. It also sets `CLANG_RESOURCE_DIR` so libclang can find compiler builtin headers during AST extraction instead of producing a partial graph.

### ISA compliance

```bash
cd tests/riscv-isa
make
./run_tests.sh
```

### Workload benchmarks

```bash
bash ./tests/run_workload_benchmarks.sh --build-dir build
```

The script emits structured `RESULT` and `SUMMARY` lines. Run a subset with `--bench matmul --bench gemv`. Pass extra flags with `-- --num-warps=8`.

Benchmarks run concurrently by default (`--jobs`, default = CPU count capped at 8; `--jobs 1` for the serial sweep). The reported numbers are all simulated quantities, so concurrency affects only wall time, and the output stays in canonical benchmark order — the `RESULT`/`SUMMARY` stream is byte-identical either way.

Benchmarks default to the **DRAMSim3** backend (DDR3-800). Pass `--fixed-memory` to fall back to the fixed-latency stub. Unit tests stay on the fixed backend regardless — keep them that way unless you really do want a DRAM-aware regression, since DRAMSim3 cycle counts depend on row-buffer state and aren't suitable as oracles.

---

## The Change Discipline (How Changes Land)

Every change follows the same discipline, documented in `AGENTS.md` (how the work is staffed — directly or via sub-agents — is chosen per task):

1. **Implement** — write code + update `gpu_architectural_spec.md` in the same commit.
2. **Validate** — run regressions (all must pass) then run benchmarks.
3. **Test authoring** — write targeted Catch2 tests for the changed subsystem.
4. Commit implementation + spec update + tests together.

If you skip step 2 or leave regressions broken, do not proceed. The spec update and implementation must always be in the same commit.

Deferred tests are logged in `UNTESTED.md` until they are written or the change is reverted.

---

## Coding Conventions

Read `/resources/cpp_coding_standard.md` before writing any C++. Key points:

- `snake_case` for everything (files, types, variables, methods).
- Headers go in `include/gpu_sim/` (or `include/runner/`); implementation in `src/`.
- No raw owning pointers — use `unique_ptr` or value types.
- Double-buffered state: `evaluate()` writes to `next_`, `commit()` flips to `current_`.
- Cross-stage accessors in the timing model follow the prefix (`current_*` / `next_*`), postfix (state predicate / possession predicate / payload accessor), and asserted-blocking polarity rules in `/resources/cpp_coding_standard.md` § Cross-stage accessor naming. The full per-boundary inventory and rationale live in `/resources/timing_discipline.md`. `tools/lint_timing_naming.py` flags violations.
- No exceptions in hot paths; use return values for errors at system boundaries.

When you add a new source file to the simulator, also add a description entry to `resources/perf_sim_arch.md`.

---

## Where to Start

1. Read `AGENTS.md` (5 minutes) — understand the workflow.
2. Read the ISA section of `gpu_architectural_spec.md` (§1–§3) to understand what the machine executes.
3. Read `resources/perf_sim_arch.md` to get a map of the codebase.
4. Build and run the unit tests to confirm your environment works.
5. Run the workload benchmarks to see the simulator in action.
6. Browse `sim/include/gpu_sim/` — the headers are the public contract; read them before the `.cpp` files.

---

## Reference Map

| Question | Where to look |
|----------|--------------|
| What is built and how fast is it right now? | `resources/project_status.md` |
| What does instruction X do? | `resources/gpu_architectural_spec.md` §2 |
| How does the pipeline work? | `resources/gpu_architectural_spec.md` §4 |
| What does file `foo.cpp` do? | `resources/perf_sim_arch.md` |
| How do traces and perf counters work? | `resources/trace_and_perf_counters.md` |
| How is the memory system designed? | `resources/gpu_architectural_spec.md` §5 |
| What are the C++ conventions? | `resources/cpp_coding_standard.md` |
| How do I write a kernel in C/C++? | `resources/kernel_cc_programming_model.md` |
| How are cross-stage signals classified? | `resources/timing_discipline.md` |
| What is RISC-V RV32IM? | `resources/RISCV_CARD.md` |
| What changes lack test coverage? | `UNTESTED.md` |
| What is the change workflow? | `AGENTS.md` |
