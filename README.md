# FPGA GPU Accelerator

This repository contains a from-scratch GPU design aimed at FPGA implementation, plus a C++ performance simulator and runner used to execute and benchmark kernels today. The target machine is a single streaming multiprocessor (SM) that executes 32-thread SIMT warps using RV32IM plus custom instructions for quantized LLM inference.

The architecture is loosely inspired by an NVIDIA SM, but constrained for FPGA feasibility: integer-only arithmetic, a single SM, a small per-SM shared-memory scratchpad with an all-warp `BARRIER`, and no divergence handling.

## Current Scope

- Performance simulator with functional and timing execution modes
- Backend runner that loads ELF or raw binaries and dispatches them through the simulator
- RV32IM decode/execute support plus custom `VDOT8`, `MOV_G2A`/`MOV_A2G` (accumulator moves), `TLOOKUP`, `SHLD`/`SHST` (per-SM shared-memory load/store), `SHLDA`/`SHSTA` (shared-memory ↔ accumulator load/store), and `BARRIER` (all-warp synchronization)
- Unit tests for simulator subsystems
- RISC-V ISA compliance flow
- Workload-style benchmarks for `matmul`, `matmul_shared` (a 2D-blocked shared-memory variant of `matmul`), `gemv`, `fused_linear_activation`, `softmax_row`, `embedding_gather`, and `layernorm_lite`

## Architecture At A Glance

- **ISA:** RV32IM + `VDOT8` (+ `MOV_G2A`/`MOV_A2G` accumulator moves) + `TLOOKUP` + `SHLD`/`SHST` (shared-memory load/store) + `SHLDA`/`SHSTA` (shared-memory ↔ accumulator load/store) + `BARRIER` (all-warp synchronization)
- **Pipeline:** Fetch -> Decode -> Issue -> Operand Collect -> Dispatch -> Execute -> Writeback
- **Warps:** 32 threads per warp, with 4-8 resident warps parameterized in config
- **Execution units:** ALU, pipelined scalar multiply, pipelined `ACCUM` (`VDOT8`/`MOV_G2A`, the dedicated accumulator-file writer), iterative divide, LD/ST, `TLOOKUP`
- **Memory system:** direct-mapped L1 data cache, write-through/write-allocate policy, MSHRs, and address coalescing. External DRAM is modeled by one of two swappable backends — a fixed-latency stub (default for unit tests) and a DRAMSim3 model of the DE-10 Nano DDR3-800 target (default for benchmarks). See `sim/configs/dram/DDR3_4Gb_x16_800.ini` for the canonical config. Also a per-SM **shared-memory scratchpad** (32-bank on-chip BRAM) reached via the `SHLD`/`SHST` instructions (and the accumulator variants `SHLDA`/`SHSTA`, which move words directly between the scratchpad and the accumulator file); warp accesses serialize on bank conflicts and are broadcast-merged for same-word reads.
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

kernel_cc/                  CUDA-flavored C/C++ kernel frontend (compiles to RISC-V ELF)
  include/gpu.h               Intrinsics: identity CSRs, CUDA aliases, accumulator/shared-mem/barrier
  runtime/                    crt0.S (arg capture + per-lane stack), gpu_kernel.ld.in (linker template)
  cmake/                      AddGpuKernel.cmake (add_gpu_kernel() helper)
  examples/                   Worked C ports (gemv, matmul_shared)

tests/                      Benchmarks and ISA test flows
  riscv-isa/                  RISC-V ISA compliance build/run scripts
  matmul/                     Matmul kernel + benchmark harness
  matmul_shared/              2D-blocked shared-memory matmul kernel + harness
  gemv/                       GEMV kernel + benchmark harness
  gemv_cc/                    C (kernel_cc) port of gemv + A/B parity bench
  matmul_shared_cc/           C (kernel_cc) port of matmul_shared + A/B parity bench
  fused_linear_activation/    Fused linear + activation benchmark
  softmax_row/                Softmax-row benchmark
  embedding_gather/           Embedding gather benchmark
  layernorm_lite/             Lightweight layernorm benchmark
  synthetic/                  Targeted spec-edge kernels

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
resulting ELF runs through the unchanged runner and bench flow. Mind the two
hardware rules — no intra-warp divergence (control flow must be warp-uniform) and
the separate accumulator file (`vdot8`/`gpu_a2g`, literal indices). The gemv port
matches the hand-written assembly. See
[resources/kernel_cc_programming_model.md](resources/kernel_cc_programming_model.md)
for the full programming model and performance guidance.

## Testing

### Simulator Unit Tests

From the repository root:

```bash
ctest --test-dir build --output-on-failure
```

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

For A/B comparisons against a baseline git ref:

```bash
python3 tools/bench_compare.py --baseline HEAD~1
```

`bench_compare.py` builds the baseline in a temporary worktree, runs both sides under DRAMSim3 by default, stores results in `tools/.bench_history.db`, and prints a delta table. Pass `--fixed-memory` to compare under the fixed-latency stub instead.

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
- `--shared-mem-size-words=<N>` (default 4096; size of the per-SM scratchpad)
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

`VDOT8` accumulates into a dedicated **16-entry per-lane accumulator register file** (separate from the 32-entry GPRF), indexed by the low 4 bits of its `rd` field — so it reads only `rs1`/`rs2` from the GPRF and gathers operands in a single cycle. `VDOT8` and `MOV_G2A` execute on a dedicated **`ACCUM` execution unit** (separate DSP slices from the scalar multiplier), the sole fixed-latency writer of the accumulator file; `MOV_A2G` (acc→GPR read-back) stays on the ALU as an ordinary GPRF writeback. The programming model for a dot product is: zero-init the accumulator with `MOV_G2A acc, x0`, run the `VDOT8` accumulate loop, then read the result back into a GPR with `MOV_A2G rd, acc`. Tiling across **multiple independent accumulator indices** lets back-to-back `VDOT8`s issue one per cycle (a same-accumulator chain serializes on the accumulator scoreboard bit, as forwarding is not yet implemented). `SHLDA`/`SHSTA` move words directly between the scratchpad and the accumulator file (`SHLDA` loads `acc[rd&0xF] ← shmem[rs1+imm]`, `SHSTA` stores `shmem[rs1+imm] ← acc[rs2&0xF]`; addressing is always a GPR), letting a tiled matmul stage `VDOT8` partial sums to/from shared memory without a GPRF round-trip — a `SHLDA` accumulator load retires on the accumulator port and takes precedence over the `ACCUM` unit; when both want the port the same cycle, the arbiter raises the global writeback stall for that one cycle so the preempted `ACCUM` result re-presents next cycle.
