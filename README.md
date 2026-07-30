# FPGA GPU Accelerator

This repository contains a from-scratch GPU design aimed at FPGA implementation, plus a C++ performance simulator and runner used to execute and benchmark kernels today. The target machine is a single streaming multiprocessor (SM) that executes 32-thread SIMT warps using RV32IM plus custom instructions for quantized LLM inference.

The architecture is loosely inspired by an NVIDIA SM, but constrained for FPGA feasibility: integer-only arithmetic, a single SM, a small per-SM shared-memory scratchpad with an all-warp `BARRIER`, and hardware warp-divergence support (active mask + reconvergence stack) rather than a full SIMT divergence stack hierarchy.

## Current Scope

- Performance simulator with functional and timing execution modes
- Backend runner that loads ELF or raw binaries and dispatches them through the simulator
- RV32IM decode/execute support plus a weight-stationary tensor core (`TMMA.LO`/`TMMA.HI`, `TMEMRD`, `TMEMZ`, `TWAIT`, `TMEMLD`, `TMEMBASE`), an asynchronous global→SMEM copy engine (`CPSHAPE`/`CPASYNC`/`CPWAIT`, 2D-strided operand staging offload), `SFU`/`TLOOKUP` (hardware piecewise-linear special functions + raw table read), `SHLD`/`SHST` (per-SM shared-memory load/store), `BARRIER` (all-warp synchronization), and warp divergence (`SETRPC`/`JOIN` active-mask + reconvergence-stack scheme)
- Automatic warp-divergence instrumentation (`tools/divergence_pass.py`) wired into `add_gpu_kernel()`, with uniform-branch pruning and observability counters
- Automatic spill-interleave rewrite (`tools/spill_interleave_pass.py`) wired into `add_gpu_kernel()`: per-lane stack spills become an interleaved arena so uniform spills coalesce to one cache line instead of scattering across 32 lanes
- Unit tests for simulator subsystems
- RISC-V ISA compliance flow
- Workload-style benchmarks, **C-primary** (kernel_cc is the target benchmark language): `matmul_shared_cc`, `gemv_cc`, `fused_linear_activation_cc`, `softmax_row_cc`, `embedding_gather_cc`, `layernorm_lite_cc`, plus the SFU demonstrations `softmax_cc` / `rmsnorm_cc`, the warp-divergence demonstration `gemv_ragged_cc`, `mlp_forward_cc` — the first end-to-end inference benchmark, chaining embedding gather -> linear+SiLU -> linear -> RMSNorm -> logits across warps in one launch — `layernorm_full_cc`, mean-subtracted LayerNorm with per-channel gamma/beta fold (int16 in / int8 out): the first kernel to compute real GPT-2 math bit-identically (opt-in `--real` mode verifies layer-0 ln1 on real weights against the Phase-0 golden), `softmax_causal_cc`, the in-kernel causal softmax epilog for GPT-2 attention (int32 score rows -> runtime row-max + causal mask -> max-scaled int8 P + int32 row denominators), `attention_head_cc`, single-head causal attention (T=64, head_dim=64) chaining computed-operand K^T staging, Q.K^T, the softmax, P.V, and a RECIP_NORM + per-column requant epilog in one launch (bit-exact vs the Phase-0 model on all 12 real layer-0 heads; carries the pause-point-#1 K-transpose measurement), and the Phase-3 block building blocks `requant_epilog_cc` (int32->int8 projection requant, PLAIN + GELU modes) and `resid_add16_cc` (int16 static residual carry add) — composed by the real-only `gpt2_block_cc` end-to-end bench that chains ONE FULL TRANSFORMER BLOCK on real layer-0 weights (20+ host launches, every stage bit-exact vs its Phase-0 golden). The hand-written `.S` benches (`matmul` / `matmul_shared` — companion tensor-core kernels sharing the cooperative K-strip staging design — `gemv`, `fused_linear_activation`, `softmax_row`, `embedding_gather`, `layernorm_lite`) remain in the suite as reference baselines / A-B parity canaries

## Architecture At A Glance

- **ISA:** RV32IM + a weight-stationary tensor core (`TMMA.LO`/`TMMA.HI`, `TMEMRD`, `TMEMZ`, `TWAIT`, `TMEMLD`, `TMEMBASE`) + `SFU`/`TLOOKUP` (piecewise-linear special-function evaluator over host-loaded tables: exp2, recip, rsqrt, SiLU, GELU, sigmoid, tanh, sin/cos, log2) + `SHLD`/`SHST` (shared-memory load/store) + `CPSHAPE`/`CPASYNC`/`CPWAIT` (asynchronous 2D-strided global→SMEM copy engine, spec §2.7) + `BARRIER` (all-warp synchronization) + warp divergence (`SETRPC`/`JOIN` per-warp active mask and reconvergence stack, spec §2.6)
- **Pipeline:** Fetch -> Decode -> Issue -> Operand Collect -> Dispatch -> Execute -> Writeback
- **Warps:** 32 threads per warp, with 4-8 resident warps parameterized in config
- **Execution units:** ALU (also runs `TMEMRD`), pipelined scalar multiply (narrow: `num_multiply_lanes`, default 4), `TENSOR` (the tensor orchestrator: a FIFO of queued tile-matmul/TMEM ops driving a 16x16 weight-stationary systolic array and its shared-memory streamer), iterative divide, LD/ST, `SFU` (special functions; `num_sfu_lanes`, default 2)
- **Memory system:** direct-mapped L1 data cache, write-through/write-allocate policy, MSHRs, and address coalescing. External DRAM is modeled by one of two swappable backends — a fixed-latency stub (default for unit tests) and a DRAMSim3 model of the DE-10 Nano DDR3-800 target (default for benchmarks). See `sim/configs/dram/DDR3_4Gb_x16_800.ini` for the canonical config. Also a per-SM **shared-memory scratchpad** (32-bank on-chip BRAM) reached via the `SHLD`/`SHST` instructions; warp accesses serialize on bank conflicts and are broadcast-merged for same-word reads. The tensor core feeds its array from a ~1 KB SMEM->array **operand staging buffer**: the streamer refills it with full-width 128 B aligned bank-row reads (conflict-free by construction, A and B on separate cycles) and the array then consumes it at 16 B/cyc per operand. The streamer holds the banks' **read ports** exclusively, with absolute priority, only while a *fill* is running — a few cycles per tile rather than the whole tile period — so a queued `SHLD` is not starved; `SHST` drains concurrently on the independent write ports (the scratchpad banks are simple-dual-port 1R1W BRAMs by default, `shared_mem_dual_port`; read/write hazards against the stream are software-managed). Tile outputs accumulate into a separate SM-global **Tensor Memory** (TMEM, 32 banks x 32-bit x 512 rows = 64 KB by default), written solely by the tensor orchestrator and read solely by `TMEMRD`. A fixed-function **copy engine** (`CPSHAPE`/`CPASYNC`/`CPWAIT`, spec §2.7/§4.6.2) offloads 2D-strided operand staging from the warps entirely: it rides the external-memory transport as a second, id-range-tagged requester (cache priority on the shared request slot, L1 fully bypassed) and writes rows into the scratchpad conflict-free with absolute priority on the banks' write ports; per-warp outstanding-copy counters plus the `CPWAIT`+`BARRIER` idiom order its async writes against consumers. `matmul_shared` stages through it (−15% cycles, −25% issued instructions at the default shape); kernels with computed operands or pre-tiled sources keep SIMT staging per the boundary rule in `resources/kernel_cc_programming_model.md`.
- **Host/program model:** runner loads programs and optional data/lookup-table images, then executes via the `perf_sim` backend

The architectural source of truth is [`resources/gpu_architectural_spec.md`](resources/gpu_architectural_spec.md).

## Repository Layout

```text
sim/                        Performance simulator library
  include/gpu_sim/            Public headers
  src/                        Functional model, timing model, decoder, stats, loader
  tests/                      Catch2 unit tests

runner/                     Backend abstraction and gpu_sim executable
  include/runner/             Runner headers
  src/                        Main entry point and backend implementations

rtl/                        Synthesizable SystemVerilog SM (rtl/CLAUDE.md is the tree contract;
                            resources/rtl_coding_standard.md the style guide). First unit: the
                            tensor-core systolic array datapath (core/) over the prim/ DSP
                            multiplier wrapper and common/pipe_delay, with Verilator TBs (tb/),
                            bound SVA (formal/), and remote Quartus fit probes (synth/probes/).
                            Tier-1 gates run in ctest as rtl_lint_* / rtl_yosys_smoke_* / rtl_tb_*

kernel_cc/                  CUDA-flavored C/C++ kernel frontend (compiles to RISC-V ELF)
  include/gpu.h               Intrinsics: identity CSRs, CUDA aliases, tensor-core/shared-mem/barrier
  runtime/                    crt0.S (arg capture + per-lane stack), gpu_kernel.ld.in (linker template)
  cmake/                      AddGpuKernel.cmake (add_gpu_kernel() helper)
  examples/                   Worked C kernels (gemv, matmul_shared, gemv_ragged, fused_linear_activation,
                              softmax_row, embedding_gather, layernorm_lite, mlp_forward, layernorm_full,
                              softmax_causal, attention_head, requant_epilog, resid_add16)

tests/                      Benchmarks and ISA test flows
  common/                     Shared kernel .S assets (tensor ISA .insn macros + tile staging)
  riscv-isa/                  RISC-V ISA compliance build/run scripts
  matmul/                     Matmul kernel + benchmark harness
  matmul_shared/              Companion tensor-core matmul (fully commented cooperative K-strip kernel) + harness
  gemv/                       GEMV kernel + benchmark harness
  gemv_cc/                    C (kernel_cc) port of gemv + A/B parity bench
  gemv_ragged_cc/             C (kernel_cc) ragged-row gemv: warp-divergence demonstration bench
  matmul_shared_cc/           C (kernel_cc) port of matmul_shared + A/B parity bench
  fused_linear_activation/    Fused linear + activation benchmark
  softmax_row/                Softmax-row benchmark (.S reference)
  softmax_row_cc/             C (kernel_cc) softmax-row port -- primary
  embedding_gather/           Embedding gather benchmark (.S reference)
  embedding_gather_cc/        C (kernel_cc) embedding-gather port -- primary
  layernorm_lite/             Lightweight layernorm benchmark (.S reference)
  layernorm_lite_cc/          C (kernel_cc) layernorm-lite port -- primary
  fused_linear_activation_cc/ C (kernel_cc) fused linear+SiLU port -- primary
  softmax_cc/                 C (kernel_cc) softmax bench: SFU EXP2NEG + in-kernel RECIP_NORM epilog
  rmsnorm_cc/                 C (kernel_cc) RMSNorm bench: SFU RSQRT on a cross-lane sum-of-squares
  mlp_forward_cc/             C (kernel_cc) end-to-end MLP-forward inference bench: gather -> linear+SiLU -> linear -> RMSNorm -> logits chained in one launch -- the first end-to-end inference benchmark
  layernorm_full_cc/          C (kernel_cc) mean-subtracted LayerNorm (per-channel gamma/beta fold, int16 in / int8 out): the first kernel to compute real GPT-2 math -- synthetic bit-exact bench + opt-in --real mode checking layer-0 ln1 on real weights against the Phase-0 golden
  softmax_causal_cc/          C (kernel_cc) in-kernel CAUSAL softmax epilog for GPT-2 attention (Phase 2b): int32 [T][T] scores -> max-scaled int8 P (masked entries 0) + int32 row denominators; runtime row-max + sum SMEM+BARRIER trees, branchless causal mask. Synthetic-only (no P golden by design; real validation is end-to-end in Phase 2c)
  attention_head_cc/          C (kernel_cc) single-head causal attention (Phase 2c): int8 Q/K/V from DRAM -> int8 context in one launch, chaining the computed-operand K^T staging, Q.K^T, the inline 2b softmax, P.V, and a RECIP_NORM + per-column requant epilog. Bit-exact vs `_attention_fixed` (synthetic CI + --real: all 12 layer-0 heads vs the Phase-0 golden). Carries the pause-point-#1 K-transpose-repack measurement (full vs staging-only vs staging-only-no-transpose)
  gpt2_prefill_cc/            GPT-2 prefill: Phase-1 plumbing (512 MiB memory map, host multi-launch sequencer tests/common/launch_sequencer.h, artifact loading; producer->consumer smoke) AND the Phase-4 FLAGSHIP -- gpt2_prefill_cc_bench chains all 12 blocks + ln_f + lm_head, producing last-token logits BIT-EXACT to the Phase-0 model (argmax 262 ' the'). Real mode (opt-in, skips without weights) + always-run synthetic-small end-to-end CI regression (2 layers, d_model 128) vs a C++ golden from tests/common/gpt2_stage_goldens.h
  requant_epilog_cc/          C (kernel_cc) int32->int8 projection requant epilog (Phase 3): PLAIN (matmul_static+sat8) + GELU (fc1 pre-GELU-Q4.11 requant, |x|>=16 passthrough vs gpu_gelu, post-GELU requant) modes; synthetic CI bench both modes bit-exact vs a C++ golden (sfu_evaluate for GELU)
  resid_add16_cc/             C (kernel_cc) int16 static residual carry add (Phase 3, V3 static16): two rescales shifted separately, summed in int32, sat16; synthetic CI bench
  gpt2_block_cc/              GPT-2 block-0 END-TO-END bench (Phase 3): one full transformer block (real layer-0 weights) chained as 20+ fine-grained host launches, every stage bit-exact vs its Phase-0 golden (block output blk0_resid2 element-exact). Reuses layernorm_full/attention_head/matmul_shared/requant_epilog/resid_add16 ELFs; REAL-ONLY (skips without weights). Prints the Phase-3 per-stage cycle table + perf snapshot
  gpt2_decode_cc/             GPT-2 autoregressive decode (in progress, project-plans/quietly-caching-heron.md): pinned per-layer KV-cache map (int8 head-major [12][96][64] K + V) and the host decode-loop harness. Real mode harvests the prompt's K/V from the prefill chain's qkv stages and verifies every cached byte vs the blkL_qkv goldens; the always-run synthetic mode adds a stubbed 32-step decode-loop bookkeeping test. Also hosts gemv_scalar_cc_bench: CI for the scalar-path M=1 GEMV kernel + the opt-in --measure projection-path comparison (matmul_shared padded to M=64 beat the scalar path 1.4-1.55x on every decode shape; the scalar path saturates the 4-lane multiply unit). Phase 3: gpt2_decode_step_cc_bench (real-only CTest gpt2_decode_step_real) runs prefill + one full decode step with all 111 stage gates bit-exact vs the tools/gpt2_model.py decode goldens (argmax 262 -> 614). Phase 4 (THE deliverable): gpt2_decode_gen_cc_bench loops run_decode_step for N-token greedy GENERATION -- real mode (--real --steps N, default 32) reproduces the fixed free-running trace exactly with every step's int32 logits row bit-exact vs decode_logits_i32.bin; the always-run synth mode runs the SAME step machinery with embedding feedback vs a C++ golden. Registered in run_workload_benchmarks.sh (synth). BATCHED LOCKSTEP decode (project-plans/widely-weaving-wren.md): gpt2_decode_batch.h's run_decode_step_batched advances B independent streams per step (rows 0..B-1 of the already-M-padded staging buffers, one stream-major KV copy each) and gpt2_decode_step.h is now its B=1 adapter; gpt2_decode_batch_cc_bench drives it with --batch B / --steps N / --prefill-each / --json. Real gate A (--real --batch 16) requires all 16 streams' per-step logits rows bit-exact vs decode_logits_i32.bin over the full 50257-column true vocab; real gate B (--real --batch 2) adds a rotated second prompt gated stream-vs-solo with a positive control; the always-run synth mode (B in {1,2,4}) gates each distinct-prompt stream against the C++ golden AND against its own batch-1 re-run, plus a pad-row invariant check, plus (via --dup-prompts, which gives stream s prompt s%2) the two prefill-memoization gates gpt2_decode_batch_synth_memo / _memo_replicate. Shares the real prefill with the other decode benches through gpt2_decode_prefill.h, and the synth fixture + host golden trace with the other decode benches through gpt2_decode_synth.h (one seeded weight/constant/embedding image and one synth_golden_trace, so no two benches can drift). Registered in run_workload_benchmarks.sh (synth)
  attention_decode_cc/        Variable-T single-row decode attention (decode Phase 2): one launch computes one layer's all-head attention for the single new token against T_cur cached keys/values from the pinned KV cache (2b softmax chain, no causal mask, RECIP_NORM + per-column requant epilog). Always-run synthetic CI, bit-exact vs the C++ decode-row golden across T_cur {1,33,65,96} x head counts x warp counts. A second compile-time arm (`AD_BATCHED`, project-plans/widely-weaving-wren.md Phase 2) covers one layer x all heads x all B lockstep decode streams in ONE launch over a flattened (head, stream) work space, with B and the per-stream strides as runtime params words; the same bench sweeps it at n_stream 1/2/3 (including work spaces that do not divide the warp count)
  synthetic/                  Targeted spec-edge kernels

tools/                      Developer tooling (Python)
  divergence_pass.py          Warp-divergence assembly instrumentation pass (SETRPC/JOIN insertion)
  spill_interleave_pass.py    Spill-interleave assembly pass (off(sp) spills -> tp-relative interleaved arena)
  bench_compare.py            A/B benchmark comparison and history tracking
  lint_timing_naming.py       Cross-stage accessor-naming lint
  gpt2_model.py               GPT-2 124M Phase-0 tool (numpy-only): float reference + fixed-point quant study + artifact/golden emitter

resources/                  Design and simulator documentation
```

## Prerequisites

Required:

- CMake 3.16+
- A C++17 compiler

Optional, depending on what you want to run:

- `riscv64-unknown-elf-gcc`, `riscv32-unknown-elf-gcc`, or `riscv64-elf-gcc` for workload benchmark kernel builds
- `riscv64-unknown-elf-gcc` for the RISC-V ISA compliance flow in `tests/riscv-isa/`
- Graphviz (`neato`) for regenerating `tools/signal_diagram.svg` / `.png`
- Python libclang bindings plus matching clang resource headers for the AST signal-diagram extractor and timing-naming lint

If no supported RISC-V cross-compiler is installed, the benchmark targets are skipped at CMake configure time.

The devcontainer installs these optional tooling dependencies automatically, including Graphviz and a version-matched clang/libclang stack for the AST extractor.

## Build

Build everything from the repository root:

```bash
cmake -B build
cmake --build build -j8
```

This produces:

- `build/runner/gpu_sim` for program execution
- `build/sim/tests/test_*` for simulator unit tests
- `build/tests/.../*_bench` for workload benchmarks when a RISC-V cross-compiler is available

## Running Programs

The main entry point is `build/runner/gpu_sim`.

```bash
# Run an ELF with the default backend
./build/runner/gpu_sim program.elf

# Functional-only execution
./build/runner/gpu_sim program.elf --functional-only

# Override configuration and warp count
./build/runner/gpu_sim program.elf --config=config.json --num-warps=4

# Load a lookup table image
./build/runner/gpu_sim program.elf --lookup-table=table.bin

# Load a data blob at a specific address
./build/runner/gpu_sim program.elf --data=input.bin@0x2000

# Emit human-readable or structured traces
./build/runner/gpu_sim program.elf --trace
./build/runner/gpu_sim program.elf --trace-file=trace.json

# Emit stats as JSON
./build/runner/gpu_sim program.elf --json
```

Run `./build/runner/gpu_sim --help` for the full CLI.

### Exit codes

`gpu_sim` returns a distinct exit code per outcome so scripts can tell a panic
from a hang from a bad invocation:

| Code | Meaning |
|------|---------|
| `0` | Clean completion — all warps retired (`STATUS.DONE`). |
| `2` | Panic — a whole-SM `EBREAK` / hardware fault. A `PANIC: warp= pc= cause=` line is printed to stderr (with `drain_timeout=1` appended if the post-panic drain stalled). |
| `3` | Timeout / hang — `--max-cycles` exhausted with work still resident. |
| `4` | Load / config error — bad program image, config, lookup table, `--data` spec, or invocation. |

Value `1` is unused, so an uncaught-exception crash stays distinguishable. The
codes are defined once in `runner/include/runner/exit_codes.h`.

## Writing Kernels in C/C++

Kernels can be written in CUDA-flavored **C/C++** (compiled by `riscv-gcc`)
instead of hand-written assembly, via the `kernel_cc/` frontend. Include
`gpu.h`, define `kernel_main`, and use intrinsics for the custom instructions:

```c
#include "gpu.h"
int kernel_main(uint32_t in, uint32_t out, uint32_t a2,
                uint32_t a3, uint32_t a4, uint32_t a5) {
    uint32_t row = blockIdx.x * 32 + threadIdx.x;   // or gpu_warp_id()/gpu_lane_id()
    gpu_store_u32(out + row * 4, gpu_load_u32(in + row * 4) + a2);
    return 0;
}
```

Build it with the `add_gpu_kernel()` CMake helper (see `tests/gemv_cc/`); the
resulting ELF runs through the unchanged runner and bench flow. Lane-varying
control flow (`if`/`for`/`while` on `lane_id` or on loaded data) is supported —
`add_gpu_kernel()` runs every source through two automatic assembly passes: a
spill-interleave pass (`tools/spill_interleave_pass.py`) that rewrites per-lane
stack spills into an interleaved arena so a uniform spill coalesces to one
cache line instead of scattering across 32 per-lane stacks, then a divergence
instrumentation pass (`tools/divergence_pass.py`) that inserts hardware
reconvergence points — so a kernel just writes ordinary C (see
`tests/gemv_ragged_cc/` for a worked divergent example). A residual contract still applies — indirect jumps must
be warp-uniform, tensor ops/`BARRIER`/kernel exit require the full warp — and
the tensor core's immediate-only TMEM row addressing (`gpu_tmma_lo`/`gpu_tmma_hi`/
`gpu_tmemrd`/`gpu_tmemz`/`gpu_tmemld` all take compile-time-literal rows, never a
register) is unrelated and unchanged. The gemv port
matches the hand-written assembly. See
[resources/kernel_cc_programming_model.md](resources/kernel_cc_programming_model.md)
for the full programming model, the residual uniformity contract, and performance guidance.

## Testing

### Simulator Unit Tests

From the repository root:

```bash
cmake --build build --target check     # ctest -j (parallel — the fast path)
ctest --test-dir build --output-on-failure   # serial
```

The `check` target runs the whole suite concurrently (CPU count, capped at 8).
Every test is one single-threaded simulator process reporting simulated cycle
counts, so parallelism costs nothing in fidelity; it takes the full suite —
including the long real-weights GPT-2 benches — from ~9 minutes to under 3.
Bare `ctest` stays serial because CTest has no configure-time default; export
`CTEST_PARALLEL_LEVEL=8` if you want direct invocations parallel too.

Top-level CTest also runs Python timing-discipline checks, including the
accessor lint and the AST signal-diagram snapshot.

Or run only the simulator tests:

```bash
ctest --test-dir build/sim --output-on-failure
```

### RISC-V ISA Compliance Tests

The ISA flow builds test ELFs under `tests/riscv-isa/build` and executes them through the runner in functional-only mode.

```bash
cd tests/riscv-isa
make
./run_tests.sh
```

Useful options:

```bash
./run_tests.sh --backend=perf_sim
./run_tests.sh --sim=../../build/runner/gpu_sim
./run_tests.sh --verbose
```

## Workload Benchmarks

The canonical benchmark entry point is:

```bash
bash ./tests/run_workload_benchmarks.sh --build-dir build
```

This script runs the current benchmark suite and emits structured lines in the form:

```text
RESULT name=<bench> status=<pass|fail|missing> cycles=<N|na> issued_instructions=<N|na> ipc=<V|na>
SUMMARY total=<N> passed=<N> failed=<N>
```

Run a subset or pass options through to each benchmark executable:

```bash
bash ./tests/run_workload_benchmarks.sh --build-dir build --bench gemv --bench matmul
bash ./tests/run_workload_benchmarks.sh --build-dir build -- --num-warps=8
```

The script defaults to the DRAMSim3 backend (DE-10 Nano DDR3-800 at `sim/configs/dram/DDR3_4Gb_x16_800.ini`); pass `--fixed-memory` to fall back to the fixed-latency stub for ad-hoc runs:

```bash
bash ./tests/run_workload_benchmarks.sh --build-dir build --fixed-memory
```

Benchmarks run **concurrently by default** (`--jobs`, default = CPU count capped at 8; `--jobs 1` for the serial sweep). Each benchmark is a separate single-threaded process and everything the suite reports is a simulated quantity — cycles, issued instructions, IPC — so concurrency changes only how long the sweep takes, never what it measures. Output stays in the canonical benchmark order regardless of completion order, so the `RESULT` / `SUMMARY` stream is byte-identical to the serial sweep's.

```bash
bash ./tests/run_workload_benchmarks.sh --build-dir build --jobs 4
```

For A/B comparisons against a baseline git ref:

```bash
python3 tools/bench_compare.py --baseline HEAD~1
```

`bench_compare.py` builds the baseline in a temporary worktree, runs both sides under DRAMSim3 by default, stores results in `tools/.bench_history.db`, and prints a delta table. Pass `--fixed-memory` to compare under the fixed-latency stub instead.

### GPT-2 124M prefill (flagship demo)

The full GPT-2 124M prefill runs the 64-token study prompt through all 12 transformer blocks + final LayerNorm + the 50304-wide lm_head, on the simulator, producing next-token logits **bit-exact** to the Phase-0 fixed-point reference model. It is host-driven multi-launch (embedding gather → 12 blocks → ln_f → lm_head), reusing the layernorm_full / attention_head / matmul_shared / requant_epilog / resid_add16 kernels unchanged.

The real-weights bench is **opt-in** and skips (exit 77) without the weights. Prepare them once with `tools/gpt2_model.py` (download `model.safetensors` per that tool's instructions; the weights are never committed), which emits `models/gpt2/artifacts/`. Then:

```bash
# full 12-layer prefill, real weights (fixed-latency backend)
./build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --real --artifacts-dir=models/gpt2/artifacts
# honest DE-10 DDR3-800 cycle count
./build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --real --artifacts-dir=models/gpt2/artifacts \
    --memory-backend=dramsim3 --dramsim3-config-path=sim/configs/dram/DDR3_4Gb_x16_800.ini
```

It prints per-layer + stage-class (matmul / attention / epilog / LN / resid) cycle breakdowns, cycles/token, tokens/s at the 150 MHz fabric clock, and the top-10 logits; it verifies the last token's int32 logits bit-exact and that argmax == 262 (` the`, the float model's top-1). The always-run synthetic-small variant (`gpt2_prefill_cc_bench` with no args) exercises the same launch chain end-to-end in CI. The chain runs fused-epilog matmuls by default (requant/GELU/residual applied in `matmul_shared`'s writeback — `project-plans/keenly-fusing-swift.md`), stages them through the async copy engine (`project-plans/swiftly-ferrying-osprey.md`), runs the last-token lm_head as a 4-warp `MM_MT16` narrow-M launch (M pads to 16), and runs the four projections warp-specialized by default in real mode (`MM_WARP_SPEC`: one steering warp issues all TMMAs A-tile-major while seven fleet warps run the fused epilogs from the second TMEM parity — `project-plans/solely-steering-stork.md`; `--no-wspec-matmul` restores the data-parallel A/B arm): **43.8M cycles / ~219 tokens/s** fixed, 46.4M / ~207 tokens/s on the DDR3 model. The synthetic CI chain keeps the data-parallel builds (its K=128 shapes sit below the measured warp-spec window boundary). `GPT2_NO_FUSE=1` selects the classic unfused chain for A/B; `GPT2_STAGE_CYCLES=1` prints per-launch cycle/issue/unit stats. `--decomposed-attn` runs attention as four DRAM-staged launches per head (`S = Q·Kᵀ` → `softmax_causal` → `P·V` → the `attn_ctx_epilog` kernel) instead of the fused single-launch `attention_head`; that is the arm every non-64 length uses, and at T=64 it stays a bit-exact A/B gate costing +3.0% (45.07M cycles).

**Arbitrary prompt length.** Prefill is not tied to T=64: `--prompt-file=<int32 ids.bin>` (with `--prompt-len=L`) runs any prompt of 1–1024 tokens — the ceiling is the model's own position-embedding extent — and the synthetic chain takes `--seq-len=T`. The prompt pads internally to a 64-granular `T_padM` (matmul M) and a 128-granular `T_padN` (score columns), the elementwise stages run at the real row count, and the logits are read at row L−1; padding is exact because attention is causal and every other stage is per-row. Lengths are bounded by the fixed 512 MiB map, which the bench checks and reports (T=1024 needs ~398 MB). Because there are committed goldens only for the study prompt, other lengths are gated against the Phase-0 fixed-point model:

```bash
# tokenize a prompt, truncate to exactly 200 ids, gate the run bit-exact vs gpt2_model.py
python3 tools/gpt2_prefill_ref.py --prompt-len 200 --text-file my_prompt.txt
```

Measured (fixed backend, 8 warps): 166,366,382 cycles at T=200 and 230,291,935 at T=288, both with the last-token int32 logits row bit-exact vs the reference. CTests `gpt2_prefill_real_ref_t200` / `_t288` (opt-in) and the always-run `gpt2_prefill_cc_synth_t160` / `_t40` cover the padded paths.

End-to-end inference (prefill + batch-1 greedy decode through the KV cache) — first emit the decode goldens (`python3 tools/gpt2_model.py decode models/gpt2 --emit`), then:

```bash
# full 32-token generation (~30 min sim; the CTest regression uses --steps 4)
./build/tests/gpt2_decode_cc/gpt2_decode_gen_cc_bench --real --steps 32 --artifacts-dir=models/gpt2/artifacts
```

It generates the 32-token greedy continuation one token at a time and verifies every generated id and every step's int32 logits row bit-exact against the fixed-point model's free-running trace (` the year of the year of …`). The M=1 projections and lm_head run the narrow-M `MM_MT16` tensor build (4-warp launches, M padded to 16 instead of 64): ~10.1M cycles/token, ~14.8 tokens/s at 150 MHz on the fixed backend; ~15.0M / ~10.0 tokens/s on the DDR3 model, where batch-1 decode sits near the ~124 MB/token weight-streaming wall.

**Batched lockstep decode** (`project-plans/widely-weaving-wren.md`) amortizes that wall over B independent token streams. The `MM_MT16` decode matmuls already compute 16 A rows and discard 15, so making rows 0..B-1 live — one stream's activation per row, one stream-major KV-cache copy each — buys B tokens per step for the same five matmul launches and the same ~124 MB weight stream:

```bash
# 16 streams per step; every stream gated bit-exact against the decode golden
./build/tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench --real --batch 16 --steps 2 \
    --artifacts-dir=models/gpt2/artifacts

# spot independence: stream 1 runs a rotated prompt, gated against its own batch-1 re-run
./build/tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench --real --batch 2 --steps 2 \
    --artifacts-dir=models/gpt2/artifacts

# always-run synthetic CI (no weights): B in {1,2,4}, distinct prompt per stream
./build/tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench --batch 4 --steps 2

# always-run prefill-memoization gates: stream s takes prompt s%2, so two streams
# share a prompt group. With --prefill-each every stream is genuinely prefilled and
# same-prompt caches must come out byte-identical; without it the shared prompt is
# replicated by host byte copy and the replicated streams must still be golden-exact.
./build/tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench --batch 4 --steps 1 \
    --dup-prompts --prefill-each
./build/tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench --batch 4 --steps 1 --dup-prompts
```

Flags: `--batch B` (1..16 real, 1..4 synth — an unbuilt row count is rejected up front with the list of built ones), `--steps N` (decode steps after prefill), `--prefill-each` (force a genuine per-stream prefill instead of replicating an identical prompt's KV region by host byte copy — the gates are all on the decode steps), `--dup-prompts` (synth only: give stream `s` prompt `s % 2` so two streams share a prompt group, which is what exercises the memoization/replication path), `--looped-attention` / `--batched-attention` / `--tensor-attention` / `--no-tensor-attn` (force one attention arm; the tensor arm is the DEFAULT and `--no-tensor-attn` is the permanent scalar-oracle flag — see below), `--json`.

**Attention arms.** Three interchangeable, bit-identical builds of `attention_decode_kernel.c`. LOOPED is one launch per stream per layer; **BATCHED** (`AD_BATCHED`, the shape-aware default at B ≥ 2) is one launch per layer over the flattened `(head, stream)` work space; **TENSOR** (`AD_TENSOR`, the **default** since the P7 sweep; `--no-tensor-attn` forces the scalar oracle) keeps the batched arm's structure and moves both matmuls onto the tensor core in M-padded per-`(head, stream)` form — `S = q·Kᵀ` streamed from the KV cache's Kᵀ mirror block, then `ctx = p·V` from native V. Measured on the real B=16 configuration (fixed backend, 8 warps): the attention class drops **11.19M → 4.31M cycles/step (2.59×, 47.5% → 25.9% of the step)** and the step **23.54M → 16.67M (1.41×, 101.94 → 143.97 aggregate tok/s)**, bit-exact on every gate. On the DDR3-800 model the same step is **22.43M cycles → 107.00 aggregate tok/s**; quote both, because the fixed/DDR3 gap **widens** from 1.23× to 1.35× (the tensor arm compresses the same K/V staging traffic into a shorter step, and on DDR3 the matmul class rises to 59.7% while attention falls to 22.5%). There is no crossover — it wins at every measured `T_cur` (1..512) and warp count (1/2/4/8), and the win grows with KV depth (1.59× at T=16, 3.01× at T=96, 4.66× at T=512 on the unit bench) because 15/16 of the array's N slots are idle by construction — a single decode query row against a 16-wide array — so the padding cost is fixed and **batch-independent**, and arm selection keys on T rather than B. Two caveats worth knowing: the Kᵀ mirror costs **+50% KV-cache DRAM** (which lowers the batched depth caps to T ≤ 592 at B=8 and T ≤ 288 at B=16), and it is maintained by **host-side** cache writers in this harness, so its ~147 KB/step of scattered transposed byte-stores cost **zero simulated cycles** — on real hardware that work is real and belongs in the qkv requant epilog. See `project-plans/firmly-braiding-finch.md` § "P6 revision".

Attention has two interchangeable, bit-identical arms. The **looped** arm (v1) issues one `attention_decode` launch per stream per layer; the **batched** arm issues one launch of the `AD_BATCHED` build covering the flattened `n_head × n_stream` `(head, stream)` work space, which both removes the B−1 launch serializations and packs the wave tail (12 heads over 8 warps is 2 waves at 75% occupancy per stream; 192 units over 8 warps is 24 fully packed waves). The default is shape-aware — batched at B ≥ 2, looped at B = 1, where the arms do identical work and the extra params reads cost 1.2%.

Measured on the fixed backend at 8 warps, batched arm: step cycles grow from 10.11M at B=1 (cycle-identical to the batch-1 path, which stays on the looped arm) to 22.12M at B=16 — **1.38M cycles/token, ~108.5 aggregate tokens/s, 7.3x batch-1** — with the matmul class flat at 8.47M/step for every B. Against the looped arm the batched attention class is 10.2–11.8% cheaper from B=2 on (11.07M → 9.76M at B=16, step −5.6%, 102.4 → 108.5 tok/s). The win is bounded by what the kernel is: at T_cur=65 one launch already runs at 0.82 IPC with the 4-lane scalar multiply unit 62% busy and zero completion-gate stall, so batching packs waves and drops launch prologues rather than filling idle slots.

### Completing Your Own Prompt

The benches above replay the committed study prompt so they can be gated bit-exactly. To run **arbitrary text** through the same machinery — real GPT-2 124M weights, real tensor-core kernels, real cycle counts — use the demo driver, which tokenizes, runs the simulator, and detokenizes the completion:

```bash
python3 tools/gpt2_generate.py --text "The capital of France is" --steps 8
```

It prints the completion plus the prefill/decode cycle split and the stage-class breakdown. `--verify` additionally recomputes the same prompt's greedy trace with the Phase-0 fixed-point model (`tools/gpt2_model.py gen-ref`) and requires the simulator's token ids to match it exactly; `--verify-logits` strengthens that to every step's raw int32 logits row. Other flags are `--steps N`, `--prompt-len L`, `--num-warps`, `--memory-backend`, `--text-file`, `--json`, and `--pad-id`. Wall clock is minutes per token — the prefill is ~43.8M simulated cycles at 64 tokens (more at longer lengths) and each decode step ~10.1M.

A prompt of 64 or fewer tokens is prefilled at the fixed T=64 shape, so it costs the same ~43.76M cycles whatever its length (measured: 43,755,231 for the 64-token study prompt, 43,755,524 for a 5-token one) — a short prompt buys latency only in the decode steps that follow. A longer prompt prefills at its exact length on the decomposed attention arm and costs proportionally more (measured standalone: 166.4M cycles at T=200).

Prompt limits here are **memory budgets, not kernel shapes**: **1–1024 prompt tokens** (the `wpe` position-embedding extent — the model's own context limit) provided the prefill scratch map fits below the pinned KV-cache base, and **prompt + generated** bounded by the cache plus its score/P scratch fitting the 512 MiB map above that base (at batch 1 that is the full 1024). Every violation is a loud failure quoting the numbers rather than a silent clamp. A prompt of `L ≤ 64` is padded out to T=64 and its logits read from row `L-1`, which is exact rather than approximate: attention is causal and every other stage is per-row, so row `L-1` cannot depend on the padding.

The long free-running path is a standing test, not just a demo: `ctest -R gpt2_generate_real_long` prefills a 200-token prompt and generates 100 tokens at a runtime KV depth of 304, requiring both the ids and every step's raw int32 logits row to be bit-exact against the fixed-point model. It simulates ~1.2 billion cycles, so it is by far the slowest test in the suite.

The underlying bench can also be driven directly with a file of int32 token ids (`tools/gpt2_model.py prompt models/gpt2 --text "…" --out ids.bin` writes one, and the committed `study_tokens.bin` is a valid input):

```bash
./build/tests/gpt2_decode_cc/gpt2_generate_cc_bench --prompt-file=ids.bin --steps=8 \
    --artifacts-dir=models/gpt2/artifacts
```

Flags: `--prompt-file=`, `--prompt-len=L` (truncate the file to its first `L` ids), `--steps=N`, `--pad-id=`, `--expect-first=ID` (gate `g[0]`, used by the CTest against the study prompt's known argmax 262), `--ref-ids-file=F` / `--ref-logits-trace=F` (gate the generated ids and every step's int32 logits row against `tools/gpt2_model.py gen-ref --logits-trace-out`), `--json`. Generation is greedy argmax only.

## Configuration And Tracing

The simulator configuration lives in `SimConfig` and can be supplied from JSON plus CLI overrides. Important runtime controls include:

- `--num-warps=<N>`
- `--functional-only`
- `--max-cycles=<N>`
- `--trace` / `--trace-text`
- `--trace-file=<path>`
- `--json`
- `--arg0=<N>` through `--arg5=<N>`
- `--start-pc=<N>`
- `--memory-backend=<fixed|dramsim3>` (default `fixed` for the runner; benchmarks default to `dramsim3`)
- `--dramsim3-config-path=<file.ini>` (required when `--memory-backend=dramsim3`)
- `--shared-mem-size-words=<N>` (default 8192 = 32 KB; size of the per-SM scratchpad)
- `--shared-mem-fifo-depth=<N>` (default 4; depth of the second decoupling FIFO between the AGU and `SharedMemoryUnit`)
- `--shared-mem-banks=<N>` (default 32; must be a power of two and ≤ `WARP_SIZE`)
- `--shared-mem-bram-latency-cycles=<N>` (default 1; fixed BRAM latency added on top of bank-conflict serialization)

Structured trace output written via `--trace-file` is suitable for Chrome trace viewers and Perfetto. For a complete reference — track layout, slice coalescing, instant-event schema, counter track catalog, and the `Stats` performance-counter fields — see [`resources/trace_and_perf_counters.md`](resources/trace_and_perf_counters.md).

## Documentation

- [Architectural specification](resources/gpu_architectural_spec.md)
- [Performance simulator file reference](resources/perf_sim_arch.md)
- [Trace generation and performance counters](resources/trace_and_perf_counters.md)
- [C++ coding standard](resources/cpp_coding_standard.md)
- [Writing kernels in C/C++ (kernel_cc)](resources/kernel_cc_programming_model.md)
- [RISC-V ISA reference card](resources/RISCV_CARD.md)
- [Untested changes log](UNTESTED.md)
- [Project workflow instructions](AGENTS.md)

## Target Workload

The design is aimed at quantized LLM inference: `INT8 x INT8 -> INT32` accumulation for matrix-heavy kernels, with lookup-table-assisted nonlinear functions such as softmax, GELU, SiLU, and layer norm. The intended demo range is roughly 100M-300M parameter models.

### Tensor Core Programming Model

The tensor core computes 16x16x16 INT8 tile matmuls directly out of the shared-memory scratchpad, accumulating into a dedicated SM-global **Tensor Memory** (TMEM, 32 banks x 32-bit x 512 rows = 64 KB by default) — not the GPRF and not per-lane. Five `custom-0` instructions drive it: `TMMA.LO rd, rs1, imm12` / `TMMA.HI rd, rs1, imm12` each enqueue one 16x16x16 multiply-accumulate (`rs1` names the activation SMEM byte base; the `rd` *field* is read as the weight SMEM byte base — a field mux onto the existing second-operand gather path, not a GPRF write — and `imm12` is the TMEM base row), writing output columns 0-15 (`LO`) or 16-31 (`HI`); `TMEMRD rd, imm12` reads one TMEM row out to all 32 GPRF lanes (column `c` → lane `c`) and runs on the ALU as an ordinary GPRF writeback; `TMEMZ imm12` zeros a full TMEM row; `TMEMLD rs1, imm12` overwrites a full TMEM row from a single 32-word SMEM burst read (the immediate is the TMEM row only — it is *not* added to the address). `TMMA`/`TMEMLD`/`TMEMZ` are **async and multi-outstanding**: issuing one only enqueues it into the tensor orchestrator's FIFO and increments the issuing warp's outstanding-tensor counter (§8); the orchestrator retires every warp's TMEM-writing ops in strict FIFO (arrival) order, at most one completion per cycle, decrementing the counter over a backward wire. `TWAIT imm12` stalls the issuing warp until its own counter is `<= imm12` (v1 requires `imm12 = 0`, i.e. a full producer-side drain) — the mechanism for safely restaging an SMEM tile a still-in-flight `TMMA` is reading (the async SMEM write-after-read hazard), and, paired with `BARRIER`, for a safe cross-warp producer/consumer TMEM handoff. Because a lone 16x16 tile's `TMEMRD` would leave half the warp's lanes with foreign data (there is no lane masking), the standard output shape is a **16-row x 32-column super-tile**: two N-adjacent weight tiles accumulated into the LO and HI halves of the same TMEM rows via `TMMA.LO` then `TMMA.HI`, followed by one `TMEMRD` per row for a full 32-lane readback and a single coalesced `SW`. TMEM rows are **base-relative literals** — `imm12` must be a compile-time literal (never computed from a register), but it names a row relative to a 12-bit **per-warp TMEM base register** written by `TMEMBASE imm12` (`custom-2`, issue-consumed): every TMEM reference resolves to `(tmem_base + imm12) & 0xFFF`. Per-warp output regions therefore use the **set-once idiom** — one `warp_id`-selected `TMEMBASE` followed by a single shared kernel body of base-relative literals — mirrored by per-warp SMEM staging regions. The array is weight-stationary and double-buffered, so back-to-back tiles are bubble-free in steady state, completing one every 16 cycles (256 MAC/cyc peak). `TMMA` operands come from the shared-memory scratchpad via a ~1 KB **operand staging buffer** (`tensor_stage_pair_slots`): the streamer prefetches each tile pair with 128 B aligned bank-row reads while the previous tile streams, skipping the activation refetch when consecutive `TMMA`s share an A tile (`tensor_stage_a_reuse`, the `TMMA.LO`/`TMMA.HI` idiom), and a tile's stream may only *start* once both operands are resident — the array is never stalled mid-tile. Because the streamer holds the scratchpad **read ports** only for those fill cycles, a queued `SHLD` waits at most one fill window rather than a whole run of tiles; `SHST` drains concurrently on the banks' write ports under the default dual-port configuration (`shared_mem_dual_port`), with the `TWAIT` restaging discipline guarding the data hazard. `N=1` (GEMV-shaped) workloads run the array at 1/16 utilization in v1. See `tests/matmul_shared/matmul_shared_kernel.S` for the canonical hand-written tiling pattern and `resources/gpu_architectural_spec.md` §2.2 / §2.2.1 / §4.6.1 / §7.1 for full semantics.
