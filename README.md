# FPGA GPU Accelerator

This repository contains a from-scratch GPU design aimed at FPGA implementation, plus a C++ performance simulator and runner used to execute and benchmark kernels today. The target machine is a set of streaming multiprocessors (SMs) that execute 32-thread SIMT warps using RV32IM plus custom instructions for quantized LLM inference. They are composed N-wide over one shared HBM address space, and the primary deployment platform is an AWS F2 instance.

The architecture is loosely inspired by an NVIDIA SM, but constrained for FPGA feasibility: integer-only arithmetic, no L2 or coherence between SMs, a small per-SM shared-memory scratchpad with an all-warp `BARRIER`, and hardware warp-divergence support (active mask + reconvergence stack) rather than a full SIMT divergence stack hierarchy.

## Current Scope

- Performance simulator with functional and timing execution modes
- Backend runner that loads ELF or raw binaries and dispatches them through the simulator
- RV32IM decode/execute support plus a weight-stationary tensor core (`TMMA.LO`/`TMMA.HI`, `TMEMRD`, `TMEMZ`, `TWAIT`, `TMEMLD`, `TMEMBASE`), an asynchronous global→SMEM copy engine (`CPSHAPE`/`CPASYNC`/`CPWAIT`, 2D-strided operand staging offload), `SFU`/`TLOOKUP` (hardware piecewise-linear special functions + raw table read), `SHLD`/`SHST` (per-SM shared-memory load/store), `BARRIER` (all-warp synchronization), and warp divergence (`SETRPC`/`JOIN` active-mask + reconvergence-stack scheme)
- Automatic warp-divergence instrumentation (`tools/divergence_pass.py`) wired into `add_gpu_kernel()`, with uniform-branch pruning and observability counters
- Automatic spill-interleave rewrite (`tools/spill_interleave_pass.py`) wired into `add_gpu_kernel()`: per-lane stack spills become an interleaved arena so uniform spills coalesce to one cache line instead of scattering across 32 lanes
- Unit tests for simulator subsystems
- RISC-V ISA compliance flow
- Workload-style benchmarks, **C-primary** (kernel_cc is the target benchmark language): the microbenches `matmul_shared_cc`, `gemv_cc`, `fused_linear_activation_cc`, `softmax_row_cc`, `embedding_gather_cc`, `layernorm_lite_cc`; the SFU demonstrations `softmax_cc` / `rmsnorm_cc`; the warp-divergence demonstration `gemv_ragged_cc`; the end-to-end `mlp_forward_cc`; and the GPT-2 kernel chain (`layernorm_full_cc`, `softmax_causal_cc`, `attention_head_cc`, `attn_ctx_epilog_cc`, `requant_epilog_cc`, `resid_add16_cc`, `attention_decode_cc`), composed end-to-end by `gpt2_block_cc`, `gpt2_prefill_cc`, and `gpt2_decode_cc` — every stage gated bit-exact against the Phase-0 fixed-point model (see the per-directory notes below and [`resources/project_status.md`](resources/project_status.md) for gates and measured numbers). The hand-written `.S` benches (`matmul`, `matmul_shared`, `gemv`, `fused_linear_activation`, `softmax_row`, `embedding_gather`, `layernorm_lite`) remain in the suite as reference baselines / A-B parity canaries

## Architecture At A Glance

- **ISA:** RV32IM + a weight-stationary tensor core (`TMMA.LO`/`TMMA.HI`, `TMEMRD`, `TMEMZ`, `TWAIT`, `TMEMLD`, `TMEMBASE`) + `SFU`/`TLOOKUP` (piecewise-linear special-function evaluator over host-loaded tables: exp2, recip, rsqrt, SiLU, GELU, sigmoid, tanh, sin/cos, log2) + `SHLD`/`SHST` (shared-memory load/store) + `CPSHAPE`/`CPASYNC`/`CPWAIT` (asynchronous 2D-strided global→SMEM copy engine, spec §2.7) + `BARRIER` (all-warp synchronization) + warp divergence (`SETRPC`/`JOIN` per-warp active mask and reconvergence stack, spec §2.6)
- **Pipeline:** Fetch -> Decode -> Issue -> Operand Collect -> Dispatch -> Execute -> Writeback
- **Warps:** 32 threads per warp, with 4-8 resident warps parameterized in config
- **Execution units:** ALU (also runs `TMEMRD`), pipelined scalar multiply (narrow: `num_multiply_lanes`, default 4), `TENSOR` (the tensor orchestrator: a FIFO of queued tile-matmul/TMEM ops driving a 16x16 weight-stationary dot-product array (16 dot-product units with a broadcast activation row) and its shared-memory streamer), iterative divide, LD/ST, `SFU` (special functions; `num_sfu_lanes`, default 2)
- **Memory system:** direct-mapped L1 data cache, write-through/write-around (no-write-allocate) policy, MSHRs, and address coalescing. External DRAM is modeled by one of two swappable backends — a fixed-latency stub (default for unit tests) and a DRAMSim3 DDR3-800 model (default for benchmarks). See `sim/configs/dram/DDR3_4Gb_x16_800.ini` for the canonical config. Also a per-SM **shared-memory scratchpad** (16-bank on-chip BRAM by default, so a warp is served in 2 lane phases) reached via the `SHLD`/`SHST` instructions; warp accesses serialize on bank conflicts and are broadcast-merged for same-word reads. The tensor core feeds its array from a ~1 KB SMEM->array **operand staging buffer**: the streamer refills it with full-width 128 B aligned bank-row reads (conflict-free by construction, A and B on separate cycles) and the array then consumes the activation tile at 16 B/cyc and takes the weight tile whole in one cycle. The streamer holds the banks' **read ports** exclusively, with absolute priority, only while a *fill* is running — a few cycles per tile rather than the whole tile period — so a queued `SHLD` is not starved; `SHST` drains concurrently on the independent write ports (the scratchpad banks are simple-dual-port 1R1W BRAMs by default, `shared_mem_dual_port`; read/write hazards against the stream are software-managed). Tile outputs accumulate into a separate SM-global **Tensor Memory** (TMEM, 32 banks x 32-bit x 512 rows = 64 KB by default), written solely by the tensor orchestrator and read solely by `TMEMRD`. A fixed-function **copy engine** (`CPSHAPE`/`CPASYNC`/`CPWAIT`, spec §2.7/§4.6.2) offloads 2D-strided operand staging from the warps entirely: it rides the external-memory transport as a second, id-range-tagged requester (cache priority on the shared request slot, L1 fully bypassed) and writes rows into the scratchpad conflict-free with absolute priority on the banks' write ports; per-warp outstanding-copy counters plus the `CPWAIT`+`BARRIER` idiom order its async writes against consumers. `matmul_shared` stages through it (−15% cycles, −25% issued instructions at the default shape); kernels with computed operands or pre-tiled sources keep SIMT staging per the boundary rule in `resources/kernel_cc_programming_model.md`.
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
                            resources/rtl_coding_standard.md the style guide). Core units so far:
                            the tensor-core dot-product array and TMEM (core/) over the prim/
                            wrappers and common/pipe_delay, with Verilator TBs (tb/), bound SVA
                            (formal/), and remote fit probes (synth/vivado/, the gate; synth/probes/, the shelved Quartus flow). tb/replay/
                            replays sim-captured tensor boundary traces into the RTL (see
                            resources/trace_and_perf_counters.md section 4; benches dump captures
                            via GPU_SIM_{TENSOR,MEM,COPY,ISSUE}_BOUNDARY_TRACE[_LAUNCH] env vars) and tb/lockstep/
                            runs constrained-random lockstep cosim. Tier-1 gates run in ctest as
                            rtl_lint_* / rtl_yosys_smoke_* / rtl_tb_* / rtl_replay_* / rtl_lockstep_*
  cl/                       AWS F2 custom-logic packages, each shaped as a stock HDK CL_DIR
                            (design/, build/scripts, build/constraints, verif/) so the vendor flow
                            consumes it unmodified. cl_gpu_soc/ wraps rtl/core/cl_core.sv in the F2
                            small_shell boundary and the HBM IP -- the only place vendor IP is
                            instantiated. Its verif/lint.sh is the local gate; see its README.md

kernel_cc/                  CUDA-flavored C/C++ kernel frontend (compiles to RISC-V ELF)
  include/gpu.h               Intrinsics: identity CSRs, CUDA aliases, tensor-core/shared-mem/barrier
  runtime/                    crt0.S (arg capture + per-lane stack), gpu_kernel.ld.in (linker template),
                              gpu_memory_map.h (the runtime data map: one home, substituted into the
                              linker script by CMake and included by the host benches)
  cmake/                      AddGpuKernel.cmake (add_gpu_kernel() helper)
  examples/                   Worked C kernels (gemv, matmul_legacy + matmul_gemm + matmul_narrow + mm_common.h, gemv_ragged, fused_linear_activation,
                              softmax_row, embedding_gather, layernorm_lite, mlp_forward, layernorm_full,
                              softmax_causal, attention_head, requant_epilog, resid_add16)

tests/                      Benchmarks and ISA test flows
  common/                     Shared kernel .S assets (tensor ISA .insn macros + tile staging) and
                              host-side helpers (launch sequencer — single-SM or the lockstep
                              multi-SM machine at --num-sms > 1 — goldens, sim_overrides.h: the
                              --hbm-*/--mem-*/--sim-threads/clock pass-through every bench applies,
                              sim_threads_json_identity.sh: a bench's --json at 1 vs N threads)
  riscv-isa/                  RISC-V ISA compliance build/run scripts
  matmul/                     Matmul kernel + benchmark harness
  matmul_shared/              Companion tensor-core matmul (fully commented cooperative K-strip kernel) + harness
  gemv/                       GEMV kernel + benchmark harness
  gemv_cc/                    C (kernel_cc) port of gemv + A/B parity bench
  gemv_ragged_cc/             C (kernel_cc) ragged-row gemv: warp-divergence demonstration bench
  matmul_shared_cc/           C (kernel_cc) port of matmul_shared + A/B parity bench
  copy_bw_cc/                 Copy-engine bandwidth probe: streams global->SMEM with no
                              consumer, so achieved read bandwidth is supply-limited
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
  softmax_causal_cc/          C (kernel_cc) causal softmax epilog for GPT-2 attention: int32 score rows -> max-scaled int8 P + int32 row denominators, runtime row count and stride; synthetic-only CI (real validation is end-to-end via attention)
  attention_head_cc/          C (kernel_cc) single-head causal attention (T=64): K^T staging, Q.K^T, the softmax, P.V, and the requant epilog in one launch. Synthetic CI + --real (all 12 layer-0 heads bit-exact) + the --decomposed per-stage A/B gate
  attn_ctx_epilog_cc/         C (kernel_cc) attention context epilog as a standalone launch (per-row RECIP_NORM + per-column requant); the one extra kernel of the decomposed prefill-attention path. Synthetic CI
  gpt2_prefill_cc/            GPT-2 prefill FLAGSHIP: 12 blocks + ln_f + lm_head, last-token logits bit-exact vs the Phase-0 model (argmax 262 ' the'). Real mode runs at any prompt length 1..1024 (--prompt-file/--prompt-len; the synth chain takes --seq-len); always-run synthetic-small CI. Also hosts the decomposed prefill-attention arm and the shared chain/synth-fixture headers the decode benches reuse
  requant_epilog_cc/          C (kernel_cc) int32->int8 projection requant epilog, PLAIN + GELU modes; synthetic CI bit-exact vs a C++ golden
  resid_add16_cc/             C (kernel_cc) int16 static residual carry add; synthetic CI
  gpt2_block_cc/              One full transformer block end-to-end on real layer-0 weights (20+ host launches, every stage bit-exact vs its Phase-0 golden); real-only, prints the per-stage cycle table
  gpt2_decode_cc/             GPT-2 autoregressive decode: the pinned tile-major KV-cache map (K, V, and the K^T mirror the tensor decode-attention arm streams; runtime depth), gpt2_decode_step_cc_bench (one step, all 87 stage gates; 111 on the unfused chain), gpt2_decode_gen_cc_bench (N-token greedy generation vs the fixed-point free-running trace), gpt2_decode_batch_cc_bench (batched lockstep decode of B streams with real/synth independence gates and prefill memoization), and gpt2_generate_cc_bench (arbitrary-prompt generation, driven text-in/text-out by tools/gpt2_generate.py). Shared step/prefill/synth-fixture headers keep the benches drift-free
  attention_decode_cc/        Variable-T single-row decode attention: one launch = one layer's heads (x B lockstep streams in the AD_BATCHED arm) for the new token at runtime KV depth up to 1024. Three bit-identical builds — looped, AD_BATCHED, and the AD_TENSOR default (both matmuls on the tensor core) — swept bit-exact across T_cur/warps/B in CI
  synthetic/                  Targeted spec-edge kernels
  rtl_e2e/                    RTL end-to-end differential collateral: tiny hand-written .S bring-up programs (programs/), the manifest naming each program's warp count, arguments and result regions, the multi-SM kernel_cc kernels (kernels/) and their manifests (multi_sm.manifest at 2 SMs, multi_sm6.manifest at 6), and run_kernel_diff.sh, which runs every entry once per backend with byte-identical command lines (plus per-side --extra-a / --extra-b arguments, e.g. perf_sim --functional-only against perf_sim's lockstep machine) and compares the --dump-mem captures byte for byte; run_issue_diff.sh does the same with --issue-boundary-trace and hands the two streams to tools/issue_stream_diff.py, which localizes where the sim's and the RTL's schedules first diverge; run_kernel_diff.sh --compare-output also requires each entry's whole stdout and stderr byte-identical between the sides, which is how the six-SM manifest is checked against itself at 1 vs 4 and 32 simulation threads

tools/                      Developer tooling (Python)
  divergence_pass.py          Warp-divergence assembly instrumentation pass (SETRPC/JOIN insertion)
  spill_interleave_pass.py    Spill-interleave assembly pass (off(sp) spills -> tp-relative interleaved arena)
  bench_compare.py            A/B benchmark comparison and history tracking
  lint_timing_naming.py       Cross-stage accessor-naming lint
  lint_no_plan_refs.py        No plan-doc references in source comments (--report-extended: build/flow files, defect ids)
  lint_history_vocab.py       No history, measurements or plan ids in source comments (allowlist: history_vocab_allow.txt)
  lint_comment_budget.py      Per-file comment budget ratchet against comment_budget.json
  lint_comment_refs.py        Spec sections, paths and sim symbols cited in comments must exist
  check_comment_only.py       Proves a change to .sv/C++ files touched comments only
  comment_strip.py            Shared comment/code splitter and source-tree reader for the comment tools and the mutant drift guard
  check_sim_rtl_constants.py  Sim timing constants vs. the RTL package values, pair by pair
  rtl_equiv.sh                Yosys equivalence proof of an RTL unit against the same unit at a git ref
  quartus_compare.py          fit-report census/diff for the shelved Quartus flow: per-entity ALM/register/DSP tree and entity-by-entity delta between two harvested Quartus fits
  issue_stream_diff.py        Sim-vs-RTL issue/writeback stream comparator: first divergence, per-warp per-unit drift
  gpt2_model.py               GPT-2 124M fixed-point reference tool (numpy-only): float reference + fixed-point quant study + artifact/golden emitter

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

# Capture result regions from external memory after a clean run (repeatable).
# Nothing is written if the run panics or times out.
./build/runner/gpu_sim program.elf --dump-mem=out.bin@0x20000:1024

# Emit human-readable or structured traces
./build/runner/gpu_sim program.elf --trace
./build/runner/gpu_sim program.elf --trace-file=trace.json

# Emit stats as JSON
./build/runner/gpu_sim program.elf --json
```

Run `./build/runner/gpu_sim --help` for the full CLI.

### Execution backends

`--backend=<name>` selects the machine the program runs on. Every backend accepts
the same launch flags (`--num-warps`, `--arg0`..`--arg5`, `--data`,
`--lookup-table`, `--dump-mem`, `--max-cycles`) and returns the same exit codes,
so one command line works on any of them; `perf_sim` and `rtl` also print the
same register-dump text (the multi-SM `rtl_soc` and `rtl_cl` carry no GPR probe
and print none).
`--rr-launch-phase=N` (perf_sim only; the RTL ignores it) seeds both round-robin
pointers with the value they hold on the first cycle after launch, mod 8 — in
hardware they free-run from reset, so a sim-vs-RTL issue-stream comparison passes
the phase the RTL harness's launch landed on (spec §4.3).

- `perf_sim` (default) -- the C++ functional + timing models. With `--num-sms=N`
  it runs a multi-SM kernel as N timing models in lockstep on one machine clock
  over one shared memory, each behind its own port splitter (spec §6.8), with
  the grid barrier joined by the §4.9.1 sync node's registered ranks; the first
  `Total cycles:` line is the machine's wall clock and a per-SM report follows
  for each SM. With `--memory-backend=hbm_f2` the splitters' channels are the
  F2 bridge models on one shared HBM fabric (spec §5.6.2's simulator mirror),
  and the machine block also reports the wall time per simulated cycle and the
  per-pseudo-channel traffic. `--sim-threads=N` (default 4, or `GPU_SIM_THREADS`;
  1–32, capped at the CPUs the process may use) spreads each machine cycle's SM
  ticks and the HBM fabric's DRAM-channel ticks over N threads — a wall-time
  knob only, every count simulates identically (measured speedups:
  `resources/project_status.md`; `--trace` runs on one thread, so its
  per-cycle lines stay in order). `--functional-only` runs the same kernel as N sequential per-SM
  epoch slices (the memory-image golden).
- `rtl` -- the Verilated synthesizable SM (`rtl/core/sm_top.sv`), driven through
  the host-side harness in `rtl/harness/sm_top/`. Built only when Verilator is
  present at configure time; otherwise `--backend=rtl` reports
  `rtl backend not built (requires Verilator)` and exits 4.
- `rtl_soc` -- the Verilated multi-SM machine (`rtl/core/soc_top.sv`, built
  at 2 SMs and at the six-SM deployment shape): one broadcast image, all SMs
  launched together, one shared memory behind per-SM ports, completion at the
  all-SMs-DONE join. `--num-sms` picks the elaboration (2 or 6; any other count
  is refused); no register dump. Same Verilator-presence rule as `rtl`.
- `rtl_cl` -- the Verilated F2 CL core (`rtl/core/cl_core.sv`: the CSR control
  plane, the load windows, the multi-SM machine and the per-channel Avalon→AXI3
  bridges with their clock crossings), driven over its host surface
  (`rtl/harness/cl_core/`). `--num-sms` picks the elaboration, 1 or 2. Memory:
  `--memory-backend=fixed` (the default) is the harness's own fixed-latency AXI3
  slaves; `--memory-backend=hbm_f2` puts the simulator's HBM fabric (switch,
  controller latencies, DRAMSim3 pseudo-channels — or its `axi_fixed` slave)
  behind the RTL bridges, and requires the elaboration's address map,
  `--hbm-slice-map=passthrough --hbm-ch-sel-lsb=12` (every access below 512 MB on
  pseudo-channel 0). `Total cycles:` is the hardware CYCLE register; no register
  dump. Same Verilator-presence rule as `rtl`.

```bash
# Run a program on the RTL
./build/runner/gpu_sim program.elf --backend=rtl --num-warps=1 --arg0=131072 \
    --dump-mem=out.bin@0x20000:1024
```

Differences to expect from `--backend=rtl`: `--functional-only` is accepted and
ignored (hardware has no functional-only mode); `Total cycles:` is counted from
the launch pulse and includes the harness's 64-cycle completion settle window,
so a completed run also prints `Kernel cycles (launch to quiet):` — the same
count with the window taken off, the line to put beside the timing model's
number (still **not** the timing model's number: the RTL ships registered ranks
the sim does not); the external memory is a fixed-latency slave calibrated from
`external_memory_latency_cycles` so a global load costs the same memory cycles
on both machines (`--rtl-mem-delay=<N>` overrides the derived delay for
calibration experiments); `--trace` prints the RTL's own per-cycle
issue/dispatch/writeback line; and one kernel launch per process is the
contract (block RAM survives reset, so the harness rejects a second launch).

The cross-backend differential runs the same programs on both and compares the
captured memory regions byte for byte:

```bash
bash tests/rtl_e2e/run_kernel_diff.sh --build-dir build --backend-b rtl
```

Naming one memory model for the simulator and the CL core alike takes the same
flags on both sides (`--extra-a` / `--extra-b` append per side):

```bash
bash tests/rtl_e2e/run_kernel_diff.sh --build-dir build \
    --manifest tests/rtl_e2e/multi_sm.manifest --backend-b rtl_cl \
    --extra-a --memory-backend=hbm_f2 --extra-b --memory-backend=hbm_f2 \
    --extra-a --hbm-slice-map=passthrough --extra-b --hbm-slice-map=passthrough \
    --extra-a --hbm-ch-sel-lsb=12 --extra-b --hbm-ch-sel-lsb=12 \
    --extra-a --hbm-dram-channels=1 --extra-b --hbm-dram-channels=1
```

(`--hbm-dram-channels=1` is only a speed knob: under that map every access
lands on pseudo-channel 0, so one engine channel times the run identically.)

When the bytes agree but the cycle counts do not, the issue-stream
differential says where the two schedules first part: both backends accept
`--issue-boundary-trace=<path>` (the same ISSUE / WB / WB_STALL record
format), and the comparator aligns the two files on their first issue and
reports the first divergence with context plus the per-warp, per-unit drift
and the issue→writeback latency of each machine per unit:

```bash
bash tests/rtl_e2e/run_issue_diff.sh --build-dir build --test s3_load_store --out-dir /tmp/isd
python3 tools/issue_stream_diff.py /tmp/isd/s3_load_store.a.trace /tmp/isd/s3_load_store.b.trace
```

The three flagship GPT-2 benches (`gpt2_prefill_cc_bench`,
`gpt2_decode_gen_cc_bench`, `gpt2_decode_batch_cc_bench`) additionally accept
`--rtl`, which re-targets their whole multi-launch chain at the Verilated SM —
one fresh harness instance per launch over the sim's own memory, so every
host-side gather and bit-exact stage golden checks RTL execution. Requires the
Verilator build. Set `GPU_SIM_LAUNCH_DUMP=1` to get a per-launch cycle line from
either mode for sim-vs-RTL comparison.

`--rtl` composes with `--memory-backend=<fixed|dramsim3>`. The default puts a
fixed-latency memory behind the SM's Avalon port; `dramsim3` puts the
DDR3-800 model there instead, so the RTL's own numbers carry bank conflicts,
row locality and refresh:

```bash
build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --rtl \
    --memory-backend=dramsim3 \
    --dramsim3-config-path=sim/configs/dram/DDR3_4Gb_x16_800.ini
```

DRAM mode is a **performance** instrument only. The fixed-latency mode remains
the one every correctness gate runs in, because the lockstep and replay
harnesses calibrate against a memory with a single latency constant.

The same three benches also accept `--rtl-cl`, the second RTL arm: it runs the
chain on the Verilated **CL core** (`rtl/core/cl_core.sv`, elaborated with
`NUM_SMS=1`, or the two-SM elaboration under `--num-sms=2`) driven the way a host drives it — CSR pokes on the AXI4-Lite face
and images through the load window — so it exercises the launch surface the
F2 runner will use. Two differences from `--rtl` matter:

* **One persistent machine for the whole chain**, where `--rtl` builds a fresh
  harness per launch. Relaunch, the per-launch GPR sweep and the `CTRL.RESET`
  sequence are therefore under the bit-exact stage goldens, not just a smoke
  test. One chain per process is the contract — a second chain over a different
  model is refused rather than served silently on stale machine state.
* **The memory is the F2 path's.** The default is the harness's fixed-latency
  AXI3 slaves; `--memory-backend=hbm_f2 --hbm-slice-map=passthrough
  --hbm-ch-sel-lsb=12` puts the simulator's HBM fabric behind the RTL bridges
  (the same flags give the matching simulator run). The DDR3 model has no AXI
  form, so `--memory-backend=dramsim3` is refused with `--rtl-cl` instead of
  being quietly downgraded.

`--rtl` and `--rtl-cl` name two different machines and are mutually exclusive.
`GPU_SIM_LAUNCH_DUMP=1` gives the same per-launch cycle line on both arms; under
`--rtl-cl` the cycles are the hardware `CYCLE` register's launch→DONE count.

```bash
build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --rtl-cl
```

### Multi-SM inference

Every GPT-2 bench (and both Python drivers, `tools/gpt2_prefill_ref.py` and
`tools/gpt2_generate.py`) takes `--num-sms=N` (1–8). At N > 1 each launch runs
on the lockstep multi-SM machine — the same one `gpu_sim --num-sms` drives — and
the kernels split the work by their `sm_id` strap, tensor-parallel:

* **Matmuls are column-parallel:** SM *s* owns a contiguous block of the
  output's 128-column SM tiles, so it reads only its own block of weight
  columns.
* **Elementwise stages** (LayerNorm, requant, residual, softmax, context epilog)
  deal rows over the SM-global warp grid; decode attention deals its
  `(head, stream)` units the same way.
* **Prefill attention runs in head-slot rounds**, one head per SM per launch.
* **The launch boundary is the grid-wide barrier** between stages (every SM
  drains, and the next launch starts with cold L1s).

Results are bit-exact against the same goldens at every SM count.

Under `--memory-backend=hbm_f2` a multi-SM chain also **places the matmul
weights in HBM slice 1** (`0x2000_0000`), which the `local` slice map makes
private to each SM, instead of slice 0, the one pseudo-channel every SM shares
(spec §5.6.2, §6.8). `--place-weights` / `--no-place-weights` force either
placement for an A/B.

```bash
build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --num-sms=6 --memory-backend=hbm_f2
python3 tools/gpt2_generate.py --text "The capital of France is" --steps 2 --verify --num-sms 6
build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --rtl-cl --num-sms=2 --seq-len=40
```

A multi-SM run costs roughly N times the wall clock of a single-SM run of the
same cycle count, because the simulator ticks every SM. Measured speedups and
the standing caveats are in
[`resources/project_status.md`](resources/project_status.md).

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
cmake --build build --target check       # ctest -j -LE real_long (the standing regression)
cmake --build build --target check-long  # the excluded long sweeps (sets the GPU_RUN_LONG_TESTS=1 opt-in)
ctest --test-dir build --output-on-failure   # serial; real_long tests SKIP without the opt-in
```

The `check` target is the regression gate: it runs the suite concurrently
(CPU count, capped at 8) and excludes the `real_long` label — the multi-minute
Python-validated inference sweeps (`gpt2_generate_real_long`,
`gpt2_prefill_real_ref_t200`/`_t288`) that would otherwise dominate the
sweep's wall clock by an order of magnitude. Those sweeps are not part of the
gate and are hard-gated behind an explicit opt-in: each is wrapped in
`tests/common/long_test_guard.sh`, so every ctest invocation without
`GPU_RUN_LONG_TESTS=1` in the environment — bare `ctest`, `ctest -R gpt2`,
even `ctest -L real_long` — skips them instantly. `check-long` sets the
opt-in and runs them on explicit request only. Every test is one simulator process reporting simulated
cycle counts, so parallelism costs nothing in fidelity. Both targets set `GPU_SIM_THREADS=1`, so a
multi-SM or `hbm_f2` test runs on one thread (why: `SimConfig::sim_threads`). Bare `ctest` stays
serial because CTest has no configure-time default; export
`CTEST_PARALLEL_LEVEL=8` if you want direct invocations parallel too.

Top-level CTest also runs Python timing-discipline checks, including the
accessor lint and the AST signal-diagram snapshot.
CTest labels scope a run with `ctest --test-dir build -L <label>` — `lint`
(the source-tree checks and their self-tests, including `rtl_filelists` and
`rtl_style_lint`), `sim_unit`, `rtl_l0` (including `rtl_slang_<unit>`),
`rtl_l1`, `rtl_mut`, `rtl_l2`, `rtl_l3` and `shelved` — and
`timing_naming_lint_selftest` tests the accessor lint's evaluation-order check.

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
./run_tests.sh --backend=rtl          # same sweep on the Verilated SM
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

The script defaults to the DRAMSim3 backend (DDR3-800 at `sim/configs/dram/DDR3_4Gb_x16_800.ini`); pass `--fixed-memory` to fall back to the fixed-latency stub for ad-hoc runs. The three `*_sms6` entries (the GPT-2 flagships on six SMs) pin `--num-sms=6 --memory-backend=hbm_f2` as their own arguments, which follow the sweep's. A spec line in the script is `name:path[:args]`.

```bash
bash ./tests/run_workload_benchmarks.sh --build-dir build --fixed-memory
```

Benchmarks run **concurrently by default** (`--jobs`, default = CPU count capped at 8; `--jobs 1` for the serial sweep). Each benchmark is a separate process (a concurrent sweep runs each on one thread with `GPU_SIM_THREADS=1` unless you set it) and everything the suite reports is a simulated quantity — cycles, issued instructions, IPC — so concurrency changes only how long the sweep takes, never what it measures. Output stays in the canonical benchmark order regardless of completion order, so the `RESULT` / `SUMMARY` stream is byte-identical to the serial sweep's.

```bash
bash ./tests/run_workload_benchmarks.sh --build-dir build --jobs 4
```

For A/B comparisons against a baseline git ref:

```bash
python3 tools/bench_compare.py --baseline HEAD~1
```

`bench_compare.py` builds the baseline in a temporary worktree, runs both sides under DRAMSim3 by default, stores results in `tools/.bench_history.db`, and prints a delta table. Pass `--fixed-memory` to compare under the fixed-latency stub instead. The sweep includes the flagship GPT-2 entries (`gpt2_prefill_cc`, `gpt2_decode_gen_cc`, `gpt2_decode_batch_cc`) at their default short-sequence configurations; use `--bench <name>` (repeatable) for a quick kernel-only pass. Benchmarks run concurrently (`--jobs`, default = CPU count capped at 8) — every reported number is a simulated quantity, so a parallel sweep is identical to a serial one.

### GPT-2 124M prefill (flagship demo)

The full GPT-2 124M prefill runs the 64-token study prompt through all 12 transformer blocks + final LayerNorm + the 50304-wide lm_head, on the simulator, producing next-token logits **bit-exact** to the Phase-0 fixed-point reference model. It is host-driven multi-launch (embedding gather → 12 blocks → ln_f → lm_head), reusing the layernorm_full / attention_head / matmul_shared / requant_epilog / resid_add16 kernels unchanged.

The real-weights bench is **opt-in** and skips (exit 77) without the weights. Prepare them once with `tools/gpt2_model.py` (download `model.safetensors` per that tool's instructions; the weights are never committed), which emits `models/gpt2/artifacts/`. Then:

```bash
# full 12-layer prefill, real weights (fixed-latency backend)
./build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --real --artifacts-dir=models/gpt2/artifacts
# DDR3-800 (dramsim3 backend) cycle count
./build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --real --artifacts-dir=models/gpt2/artifacts \
    --memory-backend=dramsim3 --dramsim3-config-path=sim/configs/dram/DDR3_4Gb_x16_800.ini
```

It prints per-layer + stage-class (matmul / attention / epilog / LN / resid) cycle breakdowns, cycles/token, tokens/s at the 150 MHz fabric clock, and the top-10 logits; it verifies the last token's int32 logits bit-exact and that argmax == 262 (` the`, the float model's top-1). The always-run synthetic-small variant (`gpt2_prefill_cc_bench` with no args) exercises the same launch chain end-to-end in CI. The chain runs fused-epilog matmuls by default (requant/GELU/residual applied in `matmul_shared`'s writeback — `project-plans/keenly-fusing-swift.md`), stages them through the async copy engine (`project-plans/swiftly-ferrying-osprey.md`), runs the last-token lm_head as a 4-warp narrow-M launch (M pads to 16) — on the warp-specialized `matmul_narrow` build under the DRAMSim3 backend, on the data-parallel `MM_MT16` build under the fixed-latency backend (the two builds' merits invert with memory latency) — and runs the four projections warp-specialized by default in real mode (`MM_WARP_SPEC`: one steering warp issues all TMMAs A-tile-major while seven fleet warps run the fused epilogs from the second TMEM parity — `project-plans/solely-steering-stork.md`; `--no-wspec-matmul` is the data-parallel matmul oracle, reverting both the projections and the narrow-M lm_head slot to their bit-identical data-parallel builds): **~43.7M cycles / ~220 tokens/s** fixed, ~46.4M / ~207 tokens/s on the DDR3 model (current figures and the bottleneck ranking live in [`resources/project_status.md`](resources/project_status.md)). The synthetic CI chain keeps the data-parallel builds for the 64-row matmuls (its K=128 shapes sit below the measured warp-spec window boundary); the narrow-M slot follows the backend rule above. `GPT2_NO_FUSE=1` selects the classic unfused chain for A/B; `GPT2_STAGE_CYCLES=1` prints per-launch cycle/issue/unit stats. `--decomposed-attn` runs attention as four DRAM-staged launches per head (`S = Q·Kᵀ` → `softmax_causal` → `P·V` → the `attn_ctx_epilog` kernel) instead of the fused single-launch `attention_head`; that is the arm every non-64 length uses, and at T=64 it stays a bit-exact A/B gate costing +3.0% (45.07M cycles).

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

It generates the 32-token greedy continuation one token at a time and verifies every generated id and every step's int32 logits row bit-exact against the fixed-point model's free-running trace (` the year of the year of …`). The M=1 projections and lm_head run 4-warp narrow-M launches (M padded to 16 instead of 64) — the warp-specialized `matmul_narrow` build under DRAMSim3, the data-parallel `MM_MT16` build under the fixed backend (`--no-wspec-matmul` forces the data-parallel oracle everywhere): ~10.1M cycles/token, ~14.8 tokens/s at 150 MHz on the fixed backend; ~11.2M / ~13.4 tokens/s on the DDR3 model, where batch-1 decode approaches the ~124 MB/token weight-streaming wall. The four projections run the fused-epilog builds of those narrow-M shapes — requant / GELU / requant+residual applied to the TMEM readback, only the live rows stored — so a decode step has no one-row requant, GELU or residual launches, and the LayerNorm stages take the split-row `LN_SPLIT` build (every warp of every SM on the row) at one or two rows; `GPT2_NO_FUSE=1` restores the unfused chain for A/B.

**Batched lockstep decode** (`project-plans/widely-weaving-wren.md`) amortizes that wall over B independent token streams. The narrow-M decode matmuls already compute 16 A rows and discard 15, so making rows 0..B-1 live — one stream's activation per row, one stream-major KV-cache copy each — buys B tokens per step for the same five matmul launches and the same ~124 MB weight stream:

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

**Attention arms.** Three interchangeable, bit-identical builds of `attention_decode_kernel.c`. **LOOPED** is one launch per stream per layer (the B=1 default, kept cycle-identical to the original batch-1 path); **BATCHED** (`AD_BATCHED`) is one launch per layer over the flattened `(head, stream)` work space; **TENSOR** (`AD_TENSOR`, the batched-path **default**; `--no-tensor-attn` forces the scalar oracle) keeps the batched structure and moves both matmuls onto the tensor core in M-padded per-`(head, stream)` form — `S = q·Kᵀ` streamed from the KV cache's Kᵀ mirror block, then `ctx = p·V` from native V. The tensor arm wins at every measured KV depth and warp count (no crossover), roughly 2.5× on the attention class at the real B=16 shape, and its win grows with depth. Two caveats: the Kᵀ mirror costs +50% KV-cache DRAM (lowering the batched depth caps), and it is maintained by host-side cache writers at zero simulated cost — on real hardware that transposed append is real work. Current measured numbers, the depth caps, and the full caveat are in [`resources/project_status.md`](resources/project_status.md); the design history is `project-plans/archived/firmly-braiding-finch.md` § "P6 revision".

### Completing Your Own Prompt

The benches above replay the committed study prompt so they can be gated bit-exactly. To run **arbitrary text** through the same machinery — real GPT-2 124M weights, real tensor-core kernels, real cycle counts — use the demo driver, which tokenizes, runs the simulator, and detokenizes the completion:

```bash
python3 tools/gpt2_generate.py --text "The capital of France is" --steps 8
```

It prints the completion plus the prefill/decode cycle split and the stage-class breakdown. `--verify` additionally recomputes the same prompt's greedy trace with the Phase-0 fixed-point model (`tools/gpt2_model.py gen-ref`) and requires the simulator's token ids to match it exactly; `--verify-logits` strengthens that to every step's raw int32 logits row. Other flags are `--steps N`, `--prompt-len L`, `--num-warps`, `--num-sms`, `--memory-backend`, `--text-file`, `--json`, `--pad-id`, and `--bench-arg=<flag>` (repeatable, forwarded to the bench). Wall clock is minutes per token — the prefill is ~43.8M simulated cycles at 64 tokens (more at longer lengths) and each decode step ~10.1M.

A prompt of 64 or fewer tokens is prefilled at the fixed T=64 shape, so it costs the same ~43.7M cycles whatever its length (a 5-token prompt measures within ~300 cycles of the 64-token study prompt) — a short prompt buys latency only in the decode steps that follow. A longer prompt prefills at its exact length on the decomposed attention arm and costs proportionally more (measured standalone: 166.4M cycles at T=200).

Prompt limits here are **memory budgets, not kernel shapes**: **1–1024 prompt tokens** (the `wpe` position-embedding extent — the model's own context limit) provided the prefill scratch map fits below the pinned KV-cache base, and **prompt + generated** bounded by the cache plus its score/P scratch fitting the 512 MiB map above that base (at batch 1 that is the full 1024). Every violation is a loud failure quoting the numbers rather than a silent clamp. A prompt of `L ≤ 64` is padded out to T=64 and its logits read from row `L-1`, which is exact rather than approximate: attention is causal and every other stage is per-row, so row `L-1` cannot depend on the padding.

The long free-running path is a registered test, not just a demo: `gpt2_generate_real_long` prefills a 200-token prompt and generates 100 tokens at a runtime KV depth of 304, requiring both the ids and every step's raw int32 logits row to be bit-exact against the fixed-point model. It simulates ~1.3 billion cycles — by far the slowest test in the suite — so it carries the `real_long` label and the `GPU_RUN_LONG_TESTS=1` opt-in gate: the default `check` sweep excludes it, plain ctest invocations skip it instantly, and it runs via the `check-long` target on demand.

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
- `--tensor-boundary-trace=<path>` (TENSOR boundary-capture record file for RTL replay/lockstep harnesses)
- `--memory-boundary-trace=<path>` (MEMORY boundary-capture record file — the L1 ↔ external-memory boundary, same purpose)
- `--copy-boundary-trace=<path>` (COPY boundary-capture record file — the async global→SMEM copy engine's accept / line-issue / write-port / completion boundary, same purpose)
- `--issue-boundary-trace=<path>` (ISSUE/WRITEBACK boundary-capture record file — the issue→operand-collect edge and the writeback arbiter's port decisions, same purpose; also accepted by `--backend=rtl`, which writes the same record format from the Verilated SM)
- `--json`
- `--arg0=<N>` through `--arg5=<N>` (decimal or `0x`-prefixed hexadecimal, at most `0xFFFFFFFF`; a malformed value is rejected)
- `--dump-mem=<file>@<addr>:<len>` (repeatable; after a CLEAN run, writes `len` raw bytes of external memory from `addr` to `file`. A panic or timeout writes nothing, and a malformed or out-of-range spec is rejected before the run starts with exit code 4 rather than producing a truncated file. `addr` and `len` accept decimal or `0x` hex.)
- `--start-pc=<N>`
- `--memory-backend=<fixed|dramsim3|hbm_f2>` (default `fixed` for the runner; benchmarks default to `dramsim3`). `hbm_f2` is the AWS F2 deployment path (spec §5.6.2): the per-SM port splitter over Avalon→AXI3 bridge models on one shared HBM fabric — register slices, the HBM IP's ports, the 32 pseudo-channels as one DRAMSim3 engine at 900 MHz — built at every SM count. Naming it sets `--fpga-clock-mhz` to 250 and `--dram-clock-mhz` to 900 unless given.
- `--dramsim3-config-path=<file.ini>` (required when `--memory-backend=dramsim3`)
- `--hbm-config-path=<file.ini>` (the pseudo-channel model; default `sim/configs/dram/HBM2_F2_x64_pc.ini`), `--hbm-fabric-model=<dramsim3|axi_fixed>` (`axi_fixed` = a per-port fixed-latency AXI3 slave, the Verilated CL core's twin), `--axi-clock-mhz=<MHz>` (450), `--hbm-channels-per-sm=<N>` (4), `--hbm-ch-sel-lsb=<bit>` (29, the 512 MB pseudo-channel grain; 12 stripes a small footprint across channels), `--hbm-slice-map=<local|identity|passthrough>` (`local` = the committed placement: SM *s*'s private slices on pseudo-channels 4s+1..4s+3 and slice 0 shared on the first unowned pseudo-channel, identical on every SM, per spec §6.8; `identity` = the control plane's reset default; the two coincide at one SM; `passthrough` = the bridge's `SLICE_REMAP = 0` build, SM address bits [31:29] naming the pseudo-channel — the Verilated CL core's map), `--hbm-dram-channels=<N>` (32; fewer tick faster), `--hbm-reg-slice-axi=<0|1>`, `--hbm-bridge-{ar,aw,w}-depth=<N>` (4/4/8), `--hbm-cdc-latency-cycles=<N>` (5, `fifo_async`'s push-to-head), `--hbm-ip-read-latency-axi=<N>` (43), `--hbm-ip-write-resp-latency-axi=<N>` (43), `--hbm-axi-fixed-{read,bresp}-{latency,skew}-axi=<N>` (17/7, 2/1) — the `hbm_ip_*` values are calibrated against published measurements of the same HBM controller, the write-response one by assumption, until an F2 instance measures them (`resources/aws_f2_target.md` § Calibration basis, `UNTESTED.md`)
- `--fpga-clock-mhz=<MHz>` (default 150; GPT-2 prefill/decode-step benches only). Sets the DRAM:fabric tick ratio for the `dramsim3` backend and the clock the bench's tokens/s line is computed at. Compute-side cycle counts are clock-invariant, so lowering it shortens memory latency *measured in fabric cycles* without changing the work — the knob for asking what a slower, more closeable fabric clock would buy. It has no effect under the `fixed` backend, whose `external_memory_latency_cycles` is a fabric-cycle constant.
- `--shared-mem-size-words=<N>` (default 8192 = 32 KB; size of the per-SM scratchpad)
- `--shared-mem-fifo-depth=<N>` (default 4; depth of the second decoupling FIFO between the AGU and `SharedMemoryUnit`)
- `--shared-mem-banks=<N>` (default 16; must be a power of two and ≤ `WARP_SIZE`). A warp's 32 lanes are therefore served in 2 bank phases, and the **bank row** — `shared_mem_banks × 4` = 64 B at the default — is the alignment quantum every `TMMA`/`TMEMLD` operand base must satisfy (a violation is a fatal cause-`0xA` panic).
- `--shared-mem-bram-latency-cycles=<N>` (default 1; fixed BRAM latency added on top of bank-conflict serialization)

Structured trace output written via `--trace-file` is suitable for Chrome trace viewers and Perfetto; `--tensor-boundary-trace`, `--memory-boundary-trace`, `--copy-boundary-trace`, and `--issue-boundary-trace` write separate machine-oriented records of the tensor orchestrator's, the L1↔external-memory, the copy engine's, and the issue/writeback spine's boundary events. For a complete reference — track layout, slice coalescing, instant-event schema, counter track catalog, and the `Stats` performance-counter fields — see [`resources/trace_and_perf_counters.md`](resources/trace_and_perf_counters.md).

## Documentation

- [Architectural specification](resources/gpu_architectural_spec.md)
- [Project status](resources/project_status.md) — current capabilities, flagship measured numbers, bottleneck rankings, standing caveats, verdict register
- [Performance simulator file reference](resources/perf_sim_arch.md)
- [Trace generation and performance counters](resources/trace_and_perf_counters.md)
- [C++ coding standard](resources/cpp_coding_standard.md)
- [Writing kernels in C/C++ (kernel_cc)](resources/kernel_cc_programming_model.md)
- [RISC-V ISA reference card](resources/RISCV_CARD.md)
- [Untested changes log](UNTESTED.md)
- [Project workflow instructions](AGENTS.md)

## Target Workload

The design is aimed at quantized LLM inference: `INT8 x INT8 -> INT32` accumulation for matrix-heavy kernels, with the SFU's piecewise-linear evaluation for nonlinear functions such as softmax, GELU, SiLU, RMSNorm/LayerNorm and RoPE. The primary platform is an AWS F2 instance with 6 SMs and 16 GB of HBM (see [resources/aws_f2_target.md](resources/aws_f2_target.md)). GPT-2 124M is the shipped flagship; the next target is a Llama/Qwen3-class model at 4B-8B parameters (bring-up plan: [project-plans/boldly-scaling-skua.md](project-plans/boldly-scaling-skua.md); size and speed envelope: spec §9.3).

### Tensor Core Programming Model

The tensor core computes 16x16x16 INT8 tile matmuls directly out of the shared-memory scratchpad, accumulating into a dedicated SM-global **Tensor Memory** (TMEM, 32 banks x 32-bit x 512 rows = 64 KB by default) — not the GPRF and not per-lane. Five `custom-0` instructions drive it: `TMMA.LO rd, rs1, imm12` / `TMMA.HI rd, rs1, imm12` each enqueue one 16x16x16 multiply-accumulate (`rs1` names the activation SMEM byte base; the `rd` *field* is read as the weight SMEM byte base — a field mux onto the existing second-operand gather path, not a GPRF write — and `imm12` is the TMEM base row), writing output columns 0-15 (`LO`) or 16-31 (`HI`); `TMEMRD rd, imm12` reads one TMEM row out to all 32 GPRF lanes (column `c` → lane `c`) and runs on the ALU as an ordinary GPRF writeback; `TMEMZ imm12` zeros a full TMEM row; `TMEMLD rs1, imm12` overwrites a full TMEM row from a single 32-word SMEM burst read (the immediate is the TMEM row only — it is *not* added to the address). `TMMA`/`TMEMLD`/`TMEMZ` are **async and multi-outstanding**: issuing one only enqueues it into the tensor orchestrator's FIFO and increments the issuing warp's outstanding-tensor counter (§8); the orchestrator retires every warp's TMEM-writing ops in strict FIFO (arrival) order, at most one completion per cycle, decrementing the counter over a backward wire. `TWAIT imm12` stalls the issuing warp until its own counter is `<= imm12` (v1 requires `imm12 = 0`, i.e. a full producer-side drain) — the mechanism for safely restaging an SMEM tile a still-in-flight `TMMA` is reading (the async SMEM write-after-read hazard), and, paired with `BARRIER`, for a safe cross-warp producer/consumer TMEM handoff. Because a lone 16x16 tile's `TMEMRD` would leave half the warp's lanes with foreign data (there is no lane masking), the standard output shape is a **16-row x 32-column super-tile**: two N-adjacent weight tiles accumulated into the LO and HI halves of the same TMEM rows via `TMMA.LO` then `TMMA.HI`, followed by one `TMEMRD` per row for a full 32-lane readback and a single coalesced `SW`. TMEM rows are **base-relative literals** — `imm12` must be a compile-time literal (never computed from a register), but it names a row relative to a 12-bit **per-warp TMEM base register** written by `TMEMBASE imm12` (`custom-2`, issue-consumed): every TMEM reference resolves to `(tmem_base + imm12) & 0xFFF`. Per-warp output regions therefore use the **set-once idiom** — one `warp_id`-selected `TMEMBASE` followed by a single shared kernel body of base-relative literals — mirrored by per-warp SMEM staging regions. The array is weight-stationary and double-buffered, so back-to-back tiles are bubble-free in steady state, completing one every 16 cycles (256 MAC/cyc peak). `TMMA` operands come from the shared-memory scratchpad via a ~1 KB **operand staging buffer** (`tensor_stage_pair_slots`): the streamer prefetches each tile pair with 128 B aligned bank-row reads while the previous tile streams — both tiles on every fill, with no residency compare — and a tile's stream may only *start* once both operands are resident — the array is never stalled mid-tile. Because the streamer holds the scratchpad **read ports** only for those fill cycles, a queued `SHLD` waits at most one fill window rather than a whole run of tiles; `SHST` drains concurrently on the banks' write ports under the default dual-port configuration (`shared_mem_dual_port`), with the `TWAIT` restaging discipline guarding the data hazard. `N=1` (GEMV-shaped) workloads run the array at 1/16 utilization in v1. See `tests/matmul_shared/matmul_shared_kernel.S` for the canonical hand-written tiling pattern and `resources/gpu_architectural_spec.md` §2.2 / §2.2.1 / §4.6.1 / §7.1 for full semantics.
