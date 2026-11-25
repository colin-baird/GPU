# kernel_cc — Writing Kernels in CUDA-flavored C/C++

`kernel_cc` lets you author GPU kernels for this simulator in ordinary **C (or
header-only C++)**, compiled by the existing `riscv64-unknown-elf-gcc`, instead
of hand-written RISC-V assembly. It is a thin layer — an intrinsics header, a
startup shim, a linker script, and one CMake helper — over the real toolchain;
there is **no custom compiler and no toolchain modification**. The "looks like
CUDA" surface is a header/macro façade over plain C compiled for RV32IM, not
clang's CUDA frontend.

The goal is leverage: the compiler does register allocation and instruction
scheduling for the scalar RV32IM glue while you place a handful of intrinsics for
the custom instructions (the tensor core, shared-memory load/store, BARRIER, …).
For a compute-bound kernel this comes close to hand-written assembly; a
register-bound kernel (many baked TMEM-row cases, many staging bases live at
once) pays a larger gap — see Performance guidance below.

> **Hardware truths that differ from real CUDA — read these first.**
> 1. **Intra-warp divergence is supported, with a residual contract.**
>    Lane-varying `if`/`for`/`while` — on `lane_id`, on loaded data, on
>    anything — works directly: the build pipeline auto-inserts SETRPC/JOIN
>    reconvergence points around every branch the compiler cannot prove
>    warp-uniform (spec §2.6). What is still off-limits: indirect jumps/
>    function pointers/computed `goto` must be warp-uniform; `TMMA`/
>    `TMEMLD`/`TMEMZ`/`TWAIT`/`BARRIER`/kernel exit require the full warp;
>    and there are build-time limits on divergence-stack nesting depth and
>    per-region span. See "The residual uniformity contract" below for the
>    complete list and how each is enforced. `gpu_select()` is now a
>    *performance* choice rather than a correctness requirement — see
>    "Performance guidance."
> 2. **Weight-stationary tensor core, not a per-lane accumulator file.** A 16x16
>    dot-product array computes 16x16x16 INT8xINT8->INT32 tile matmuls directly out
>    of the shared-memory scratchpad, accumulating into a dedicated SM-global
>    Tensor Memory (TMEM) — not the GPRs, not per-lane. `gpu_tmma_lo`/
>    `gpu_tmma_hi` enqueue one tile-matmul each; `gpu_tmemrd` reads a full TMEM
>    row out to all 32 GPRF lanes; `gpu_tmemz` zeros a row.
> 3. **TMMA is async and multi-outstanding; TMEM rows are base-relative
>    compile-time literals.** Issuing a TMMA only enqueues it — completion is
>    asynchronous. Ordering a tensor op against anything else is **software's**
>    obligation, in two places: an explicit `gpu_twait()` **before the first
>    `gpu_tmemrd` of a same-warp readback sequence** (reading a row one of your
>    own unretired tensor ops targets is UNPREDICTABLE), and an explicit
>    `gpu_twait()` before **restaging** an SMEM tile a still-outstanding TMMA
>    might be reading. The TMEM `row` argument is
>    encoded as a 12-bit immediate — it must be a real compile-time constant, not
>    a runtime variable — but it names a row **relative to the per-warp TMEM base
>    register**: `effective_row = (base + row) & 0xFFF`. Per-warp output regions
>    are selected by the **set-once idiom** — `gpu_set_tmem_base(base)` once from
>    `gpu_warp_id()`, then a single shared kernel body of base-relative literals
>    — not by duplicating the body across `warp_id` cases with distinct rows. See
>    "The tensor core" below for the full contract and the worked pattern.

## Quick start

A kernel defines `kernel_main`; the hardware preloads kernel arguments
ARG0..ARG5, and the `crt0.S` shim marshals them into the parameters:

```c
#include "gpu.h"
int kernel_main(uint32_t arg0, uint32_t arg1, uint32_t arg2,
                uint32_t arg3, uint32_t arg4, uint32_t arg5) {
    uint32_t row = blockIdx.x * 32 + threadIdx.x;   // CUDA aliases, or gpu_warp_id()/gpu_lane_id()
    uint32_t v   = gpu_load_u32(arg0 + row * 4);
    gpu_store_u32(arg1 + row * 4, v + arg2);
    return 0;                                        // returning ends the warp (crt0 issues ECALL)
}
```

Build it (CMake), mirroring `tests/gemv_cc/CMakeLists.txt`:

```cmake
add_gpu_kernel(my_kernel SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/my_kernel.c)
# ${my_kernel_ELF} now holds the ELF path; hand it to a bench via a compile def:
target_compile_definitions(my_bench PRIVATE MY_KERNEL_ELF="${my_kernel_ELF}")
```

The compiled ELF drops into the **unchanged** ELF loader, runner (`gpu_sim
<elf> --num-warps=N --arg0=… …`), and bench/`run_workload_benchmarks.sh` flow,
exactly like an assembly kernel.

## Files

| File | Role |
|------|------|
| `kernel_cc/include/gpu.h` | Intrinsics header (identity CSRs, CUDA aliases, tensor-core/shared-mem/TLOOKUP/SFU/barrier intrinsics, `gpu_select`, INT8 pack/unpack, global load/store). |
| `kernel_cc/runtime/crt0.S` | The real `_start`: captures ARG0..ARG5 from x1..x6, sets a per-lane stack, zeroes `.bss`, calls `kernel_main`, ECALLs. |
| `kernel_cc/runtime/gpu_kernel.ld.in` | Linker-script template; `@IMEM_BYTES@` is substituted by CMake from `GPU_INSTR_MEM_BYTES`. |
| `kernel_cc/cmake/AddGpuKernel.cmake` | `add_gpu_kernel()` — compiles C/C++ → ELF with the runtime and the configured linker script. |
| `kernel_cc/examples/gemv_kernel.c` | Worked port of `tests/gemv/gemv_kernel.S` (tensor-core GEMV; N=1 against the 16-row tile, an accepted v1 inefficiency). |
| `kernel_cc/examples/matmul_legacy.c`, `matmul_gemm.c`, `matmul_narrow.c`, `mm_common.h` | Tensor-core matmul in three execution shapes over one shared staging / epilog layer (`mm_common.h`): the barriered data-parallel oracle at the recommended 64×128 SM tile (`matmul_legacy.c`; 2×4 warp grid, 32×32 sub-tiles, cooperative double-buffered A+B staging; register-bound example), the warp-specialized 64×128 shape at 8 warps (`matmul_gemm.c`), and the warp-specialized narrow-M 16×128 shape at 4 warps (`matmul_narrow.c`), which is what the GPT-2 decode-step projections and the last-token lm_head launch by default under the DRAMSim3 backend (under the fixed-latency backend the chain keeps the data-parallel `MM_MT16` build of `matmul_legacy.c`, which is faster when fetch latency is not the constraint and doubles as the bit-identical oracle, selected everywhere with `--no-wspec-matmul`). Both narrow-M shapes also build with every `MM_FUSE` mode; there arg3's M is the **live** row count, which may be below the 16-row tile, the walk rounds it up to whole tiles, and the fused epilog stores only the live rows (`mm_common.h`'s live-row bound). The decode step launches those fused builds for its four projections, so each writes its finished int8/int16 row and the one-row requant / GELU / residual launches drop out. The `.S` kernels are older-geometry A/B references. |
| `kernel_cc/examples/fused_linear_activation_kernel.c` | Tensor-core linear layer + bit-exact SFU SiLU epilog (port of `fused_linear_activation_kernel.S`). |
| `kernel_cc/examples/softmax_row_kernel.c` | SFU EXP2NEG softmax row (port of `softmax_row_kernel.S`, bit-exact). |
| `kernel_cc/examples/embedding_gather_kernel.c` | Per-lane gather-copy (port of `embedding_gather_kernel.S`). |
| `kernel_cc/examples/layernorm_lite_kernel.c` | SFU RSQRT layernorm-lite (port of `layernorm_lite_kernel.S`, bit-exact). |
| `kernel_cc/examples/gemv_ragged_kernel.c` | The warp-divergence demonstration kernel — ragged-row GEMV, one row per lane, bounds-guard early return; see "Worked example" below. |
| `kernel_cc/examples/mlp_forward_kernel.c` | The first end-to-end inference kernel — embedding gather -> linear+SiLU -> linear -> RMSNorm -> logits, chained across warps in one launch via SMEM-resident A-tile-major activations (bench: `tests/mlp_forward_cc/`); see "Chaining layers" below. |
| `kernel_cc/examples/layernorm_full_kernel.c` | The first kernel to compute real GPT-2 math — mean-subtracted LayerNorm (int16 in / int8 out) with per-channel γ/β fold: two cross-lane SMEM+BARRIER reductions (Σx, then Σc'²), `RSQRT`, and the signed×unsigned MULHSU requant idiom (see the SFU section). Bit-exact to `tools/gpt2_model.py` `_ln_apply`; bench `tests/layernorm_full_cc/` has an opt-in `--real` mode against real layer-0 weights. The `LN_SPLIT=1` build (`layernorm_split_cc_kernel`) is the split-row form for one- and two-row launches: every warp of every SM works on every row, with the statistics computed redundantly per SM and the output split over the SMs by channel group (the *SM-redundant reduction* idiom below); same args, same bytes out. It is faster at one and two rows, but its rows run serially, so from four rows on the row-per-warp form is faster and the decode chain keeps it (`kLnSplitMaxRows`, `tests/gpt2_decode_cc/gpt2_decode_batch.h`; measurements in `resources/project_status.md`). |
| `kernel_cc/examples/softmax_causal_kernel.c` | The in-kernel CAUSAL softmax epilog for GPT-2 attention (Phase 2b) — int32 [T][T] score rows → runtime row-max (SMEM+BARRIER max tree, invalid lanes seeded `INT32_MIN`) + branchless causal mask → `EXP2NEG` → max-scaled int8 P (masked entries 0) + int32 row denominators (sum tree). Bit-exact to the softmax steps of `tools/gpt2_model.py` `_attention_fixed`; `EXP2NEG(u)` on an `(int64)delta*M` product (MUL/MULH pair) with a u16 clip; fully warp-uniform (see the zero-arm-select note above). Bench `tests/softmax_causal_cc/` is synthetic-only (the P·V + `RECIP_NORM` normalization is Phase 2c's epilog). |
| `kernel_cc/examples/attention_head_kernel.c` | The attention core (Phase 2c) — single-head causal attention (T=64, head_dim=64), int8 Q/K/V from DRAM → int8 context in one launch. Chains the **computed-operand Kᵀ transpose staging** (see below), Q·Kᵀ via TMMA, the inline 2b softmax, P·V via TMMA, and the **RECIP_NORM unpack epilog** (see below). Bit-exact to `tools/gpt2_model.py` `_attention_fixed` (bench `tests/attention_head_cc/`: synthetic CI + `--real` over all 12 real layer-0 heads). Illustrates two IMEM levers: per-phase `GPU_NOINLINE` helpers (keep uniform CSRs un-spilled so the ownership guards prune) and looping the 8 TMEM super-tiles via a `gpu_set_tmem_base` switch + base-relative literal rows (instead of an 8× unroll). |
| `kernel_cc/examples/requant_epilog_kernel.c` | The int32-accumulator → int8 projection **requant epilog** (Phase 3). Reads `matmul_shared`'s raw int32 C, folds the per-column int32 bias in the accumulator domain, applies a per-column int32 M with a shared rounding shift, and saturates to int8. Two COMPILE-TIME ELFs from one source: **PLAIN** (`matmul_static` + sat8; qkv/attn-proj/fc2) and **GELU** (`REQUANT_EPILOG_GELU`: the fc1 pre-GELU-Q4.11 requant, the branchless `|x|≥16` linear passthrough via **sign-shift AND masks** vs `gpu_gelu` fid 5, then the post-GELU per-column requant — mirrors `fixed_forward`). Elementwise (no barriers); the requant shift arrives as a kernel ARG so the 64-bit variable-shift lowering prunes (runtime divergence 0). Bench `tests/requant_epilog_cc/` (both modes bit-exact; GELU golden via `sfu_evaluate` on the **gpt2** image). |
| `kernel_cc/examples/resid_add16_kernel.c` | The int16 static residual carry add (Phase 3, V3 `static16`). `acc = sra_round(h·M16h, s16) + sra_round(delta·M16a, s16)` (two rescales shifted **separately**, summed in int32), then sat16 — bit-identical to `fixed_forward`'s `resid_add` (resid16 branch). The column tiling is compile-time and the six kernel args are exactly the ABI's six (no param block); elementwise, s16 as an ARG (divergence 0). Bench `tests/resid_add16_cc/`. Like `layernorm_full` and `requant_epilog`, the ROW COUNT is a RUNTIME launch value (packed into arg5's high half — see "Runtime row counts" below), so ONE ELF per width serves prefill, decode and every batched B. |
| `kernel_cc/examples/gemv_scalar_kernel.c` | Pure scalar-path SIMT M=1 GEMV (decode Phase 2 prototype): raw int32 `y[1][N] = x[1][K]·W[K][N]`, no tensor core / TMEM / SMEM / barriers. Lanes own **adjacent** output columns (coalesced W line per k-row; `x[k]` a uniform broadcast); carried row pointer instead of an address multiply; `N % 32 == 0` contract makes the wave guard warp-uniform (0 SETRPC/JOIN, 39 instr). **Measured loser** for the decode projections: the one-MUL-per-MAC stream saturates the narrow 4-lane multiply unit (~70% mul-busy) and runs ~1.4–1.55× slower than `matmul_shared` padded to M=64 on every decode shape — kept as the measurement baseline for the GEMV hardware-lever record (`tests/gpt2_decode_cc/gemv_scalar_cc_bench --measure`). |
| `kernel_cc/examples/attention_decode_kernel.c` | Variable-T single-row decode attention for ALL heads of one layer (decode Phase 2): for the one new token, per head, scalar per-lane q·K dots over `T_cur` cached keys (K/V read from the pinned head-major, then TILE-MAJOR XOR-swizzled KV cache, `tests/gpt2_decode_cc/gpt2_decode_layout.h`), the 2b softmax chain with the `t < T_cur` validity as branchless sign-shift-AND data (no causal mask — the last row attends to every cached position), P·V with adjacent-column lane ownership (coalesced V loads), and the RECIP_NORM + per-column requant epilog. Heads sweep warps in uniform waves, 2 barriers/wave; runtime `T_cur` arg; per-phase `GPU_NOINLINE` (the attention_head lesson). **The cache depth is fully runtime** (`project-plans/firmly-braiding-finch.md` P5): the one depth-dependent KV stride is a params word and the per-warp score/P rows live in DRAM scratch, leaving SMEM only the 32-word reduction row — see "When SMEM is the dimension's ceiling" below. Bit-exact to the last-row slice of `_attention_fixed` (`gpt2_golden::attention_decode_row_reference`); bench `tests/attention_decode_cc/` (T_cur ∈ {1,33,65,96,512,1024} × real/synth head counts × warp counts; divergence 0). A second COMPILE-TIME arm, **`AD_BATCHED`** (`project-plans/widely-weaving-wren.md` Phase 2), covers one layer × all heads × all B lockstep decode streams in ONE launch over a **flattened `(head, stream)` work space** (see "Flatten nested work spaces" below) with the batch size and the three per-stream strides as runtime params words, so one ELF per head count serves every B. Per-`(head, stream)` math and the phase helpers are shared, unmodified source, and the batched `kernel_main` is `#if`-guarded, so the two arms differ only in their wave decomposition and their stream-biased bases. |

## Programming model

### SIMT identity

Read-only CSRs, with CUDA-flavored aliases (the `.y`/`.z` components are 0/1 and
optimize away). `blockDim.x` is the fixed 32-lane warp width; `gridDim.x` is the
resident-warp count.

| Native | CUDA alias | Meaning |
|--------|-----------|---------|
| `gpu_lane_id()` | `threadIdx.x` | lane index in warp, 0..31 |
| `gpu_warp_id()` | `blockIdx.x` | warp index in SM |
| `gpu_num_warps()` | `gridDim.x` | resident warp count — the count this **launch** made resident (spec §6.4), not the SM's elaborated maximum, so `--num-warps=2` reads 2 |
| — | `blockDim.x` | 32 (constant) |
| `gpu_global_thread_id()` | — | `warp_id*32 + lane_id` (SM-local) |
| `gpu_sm_id()` | — | this SM's index in a multi-SM configuration; 0 on a single SM (spec §6.4) |
| `gpu_num_sms()` | — | the configuration's SM count; 1 on a single SM |
| `gpu_grid_warp_id()` / `gpu_grid_num_warps()` | — | this warp's index in the SM-interleaved grid (`warp_id*num_sms + sm_id`) / the grid's size (`num_sms*num_warps`) |

Multi-SM kernels partition work with `gpu_sm_id()`/`gpu_num_sms()` exactly the
way single-SM kernels partition with `warp_id`/`num_warps` — a strided loop or
per-SM row-band ownership over the shared global address space. Every SM of a
launch runs the same ELF on the same six arguments, so the strap is the only
thing that tells them apart. The GPT-2 kernels use four idioms, all of which
reduce to the single-SM code at one SM:

| Idiom | Helper | Used by |
|---|---|---|
| **SM-global warp grid** — a warp-dealt loop (`unit = wave*num_warps + warp`) runs over the whole machine by swapping in `gpu_grid_warp_id()` / `gpu_grid_num_warps()`. The grid order is SM-interleaved (`warp*num_sms + sm_id`), so a wave smaller than the grid spreads over every SM. | `gpu.h` | LayerNorm, requant, residual, causal softmax, context epilog (rows); `attention_decode` (`(head, stream)` units) |
| **Contiguous SM share** — SM *s* owns `[floor(s*T/N), floor((s+1)*T/N))` of *T* units, so adjacent units stay on one SM. | `mm_sm_col_lo/hi` (`kernel_cc/examples/mm_common.h`) | every matmul build: whole SM tiles of output columns (column-parallel: an SM reads one block of weight columns) |
| **Slot round** — SM *s* runs the whole problem on its own buffer set, slot *s* of *n*, every base advanced by `s << sh`; the round rides in the high half of a 16-bit count argument (`GPU_SLOT_WORD`, `kernel_cc/include/gpu_slot.h`, shared with the host) and SMs `s >= n` exit at entry. | `gpu_slot_offset` / `gpu_slot_idle` (`gpu.h`) | one attention head per SM: `attention_head` (arg5), the plain matmul builds (arg3), `softmax_causal` and `attn_ctx_epilog` (arg5) |
| **SM-redundant reduction** — when a row is too small to split usefully but too slow on one warp, every SM computes the row's exact integer reductions itself (its warps splitting the row, combined through SMEM), then writes only its contiguous share of the output. No cross-SM exchange is needed because an integer sum does not depend on its order. | `ln_sm_sum` (`layernorm_full_kernel.c`) | the `LN_SPLIT` LayerNorm (Σx and Σc'² per SM, output channel groups split over the SMs) |

An SM-wide reduction is priced by its **scratchpad access count**, because the
`SharedMemoryUnit` serves one access at a time (~16 cycles each on the fast path,
spec §5.7). The naive form — every warp stores its 32 partials, then every warp
reads all `num_warps × 32` words — is hundreds of serial accesses per value.
`ln_sm_sum` instead lets warp 0 alone read the columns (`num_warps` loads give each
lane its column sum), fold its 32 lanes with a five-step butterfly through its own
scratch row, store the total as one word, and every warp read that word back:
about `2·num_warps + 11` accesses and two barriers. The butterfly needs no barrier
of its own, since a warp's own `SHST` is visible to its later `SHLD` (the shared
FIFO is in-order with no bypass, spec §5.7); a cross-warp read still needs the
`__syncthreads()`.

A grid-dealt or share-split kernel keeps every SM-local resource — SMEM regions,
TMEM bases, `__syncthreads()` — keyed on the local `warp_id`, and every warp of an
SM still executes the same barrier count (the wave count is grid-wide). One
divergence-pass hazard is specific to these bounds: a value the compiler parks
in a frame slot comes back through the spill-interleave pass's **tp-relative**
reload, which the pass must treat as lane-varying, so a spilled share bound
turns a uniform loop into an instrumented one (and can push a SETRPC span past
its 4 KB reach). The data-parallel matmul therefore re-derives its share at
each use from **volatile** CSR reads (which gcc cannot hoist into a spill) and
pins the one carried bound in `s0` (the warp-specialized ones compute it once
and pass it to their role functions, where arguments are uniform); the `MM_SIMT_STAGE` oracle builds, whose pressure spills
the raw arg3, run no slot rounds. The host side of all three — the multi-SM
launch path in `tests/common/launch_sequencer.h` and the GPT-2 chain's round
loops — is described in `README.md` § Multi-SM inference. The runtime is
already multi-SM safe: `crt0.S` keys the per-lane stack and the interleaved
spill arena on the SM-global warp index `sm_id*num_warps + warp_id`, so no two
SMs' stacks overlap. The linker template reserves **64** 32 KB gwarp blocks
(8 SMs × 8 warps, every shape the RTL elaborates; `kernel_cc/runtime/gpu_memory_map.h`),
so the launch shape is bounded by `num_sms × num_warps ≤ 64`; crt0's
arena guard EBREAKs (panic) on a gwarp beyond the reservation rather than
running its stack through `.bss`. Within one launch, **writes must stay in the SM's own
output regions** (cross-SM overlapping writes are undefined, spec §5.4) and
writable globals (`.bss`/`.data` stores) are cross-SM shared state — don't use
them; reads of host-staged data are legal from any SM. **Any per-warp DRAM
scratch a kernel carves out must be keyed on the SM-global warp index**, never
on `warp_id` alone: on N SMs, warp *w* of every SM runs the same code in the
same epoch, and a warp-local key makes them all write one row (the
attention-decode score/P rows are the shipped example). `gpu_sm_id()` and
`gpu_num_sms()` are warp-uniform to the divergence pass, so a per-SM shard
bound costs no instrumentation.

### The residual uniformity contract

Lane-varying control flow — `if`/`for`/`while` on `lane_id`, on `warp_id`, on
loaded data, on anything — is supported directly. You do not need to
restructure a kernel to avoid a data-dependent branch. This works because
every `add_gpu_kernel()` build runs each source file through a three-stage
pipeline (see `kernel_cc/cmake/AddGpuKernel.cmake`):

1. **Compile to assembly** (`riscv-gcc -S`).
2. **Instrument** (`tools/divergence_pass.py`) — computes each function's
   control-flow graph and immediate post-dominators, then inserts a `SETRPC`
   immediately before every conditional branch the pass cannot prove
   warp-uniform and a matching `JOIN` at that branch's reconvergence point.
   A conservative per-function taint analysis proves many branches uniform
   ahead of time — a `switch (gpu_warp_id())` compare chain, a loop bound
   derived only from kernel args or from a uniform stack reload — and
   **prunes** them: they get no `SETRPC`/`JOIN` at all, so warp-uniform code
   paths pay zero instrumentation overhead. The analysis follows control
   dependence as well as data: a variable assigned inside a lane-varying
   `if` or loop body counts as lane-varying once that region rejoins, even
   when every assignment is a constant (`if (lane_varying) n = 8;` makes a
   later `for (i < n)` a lane-varying loop), because only the lanes inside
   the region took the write. Pruning is on by default
   (`--prune-uniform`); even a branch the analysis wrongly prunes fails
   loudly at runtime (panic cause `0x6`, "divergent branch with no armed
   SETRPC") rather than silently corrupting a lane's state, so the analysis
   is free to be aggressive.
3. **Assemble and link** against `crt0.S` and the configured linker script,
   exactly as before.

At runtime the hardware tracks a per-warp active-lane mask and a bounded
reconvergence stack (spec §2.6): a divergent branch parks the lanes that
didn't take it, runs the taken lanes to the `JOIN`, then resumes the parked
group. All of this is automatic — you write ordinary C control flow.

What remains a hard contract, each with an explicit enforcement mechanism:

- **(a) Indirect control transfers must be warp-uniform.** A function
  pointer, computed `goto`, or lane-varying `switch` that could lower to a
  jump table must resolve to the *same* target on every active lane.
  `add_gpu_kernel()` forces `-fno-jump-tables` so a lane-varying `switch`
  cannot silently become an indirect jump the instrumentation pass can't see
  through; if a `JALR`'s active lanes ever do compute different targets, the
  functional model panics (cause `0x4`, "non-uniform indirect jump") instead
  of executing garbage.
- **(b) Tensor ops, `BARRIER`, and kernel exit require the full warp.**
  `TMMA`/`TMEMLD`/`TMEMZ`/`TWAIT`/`BARRIER`/`ECALL`/`EBREAK` all require
  `active_mask` = all-ones; executing one under a partial mask panics (cause
  `0x3`). In practice this means a **guard-style early return is fine** — the
  classic CUDA bounds check (`if (row >= rows) return;`) reconverges every
  lane at the function's unified epilogue before `crt0`'s `ECALL` ever runs,
  so it always sees a full mask (see the ragged-row GEMV example below).
  What is *not* fine is returning, `break`ing, or jumping out of a divergent
  region on a path that still has a `BARRIER` or tensor op ahead of it for
  the *other* lanes — that leaves the skipped lanes permanently parked while
  the other lanes block on a full-warp op, which deadlocks (or panics, if the
  op itself somehow runs under a partial mask).
- **(c) Keep callees `always_inline` inside divergent regions.** Per-function
  instrumentation is self-balanced across an out-of-line `call`, but a callee
  invoked from inside a divergent region adds a runtime stack depth the pass
  cannot see statically. The pass **warns** (does not error) on any `call`
  reachable from between a `SETRPC` and its `JOIN`; the working rule is to
  keep helper functions `always_inline` (as every intrinsic and helper in
  this header already is) so they never appear as out-of-line calls in the
  first place.
- **(d) Divergence-stack depth is bounded — 32 by default.** Each live
  divergent region costs exactly one reconvergence-stack entry
  (`divergence_stack_depth`, default 32, `SimConfig`); the pass statically
  rejects at build time any function whose worst-case nesting exceeds the
  configured depth (`--max-depth`), so overflow is normally a build error.
  If it somehow still occurred at runtime, it would panic (cause `0x5`)
  rather than wrapping silently.
- **(e) A `SETRPC`→`JOIN` span is bounded to ±4094 bytes.** `SETRPC` is a
  B-type instruction; its immediate is a signed PC-relative byte offset, so
  the reconvergence point must be reachable from the branch. The pass
  computes an exact byte count between every inserted `SETRPC` and its
  `JOIN` and hard-errors at build time if a region is too large to
  instrument, naming the function and the span (the assembler's own B-type
  fixup-overflow error is the backstop if this estimate is ever an
  under-count). Splitting an oversized divergent region into smaller pieces
  resolves it; so does pruning, whenever the region turns out to be provably
  uniform — this is exactly what makes `--prune-uniform` load-bearing rather
  than optional for `-O1` builds with a large uniform `switch(warp_id)`
  compare chain (`matmul_shared_cc`'s dispatch, at `-O1`, blows the span
  under instrument-all; pruning proves it uniform and emits nothing).

To choose a per-lane *value* without any branch at all — regardless of these
contracts — `gpu_select(cond, a, b)` still exists and lowers to branchless
arithmetic; see "Performance guidance" below for when it beats an actual
divergent branch.

### Worked example: ragged-row GEMV (divergence in practice)

`kernel_cc/examples/gemv_ragged_kernel.c` (bench: `tests/gemv_ragged_cc/`) is
the warp-divergence demonstration kernel: one output row per lane
(`row = blockIdx.x * 32 + threadIdx.x`), computed via a plain `lw`-based dot
product rather than the tensor core (an arbitrary row count doesn't map onto
the tensor core's fixed weight-stationary tiling — see `gemv_kernel.c` for
that port). `rows` need not be a multiple of 32:

```c
const uint32_t row = blockIdx.x * 32u + threadIdx.x;
if (row >= rows) {
    return 0;   /* out-of-range lane: no matrix row to reduce, no store */
}
```

This is the classic CUDA bounds-guard idiom. The guard condition derives
from `threadIdx.x`, so whenever `rows` is not a multiple of 32 the lanes of
the last warp genuinely disagree on whether to take it — a real divergent
branch, not something the taint analysis could prune. Under the old
uniformity contract this pattern was forbidden outright. With hardware
divergence support it just works: the instrumentation pass places a
`SETRPC` before the guard branch and, because `-O2` duplicates this
function's epilogue into more than one `ret` site, unifies them into one so
both the early-return path and the compute path reconverge to a full active
mask at a single `ret` — before `crt0`'s `ECALL` ever executes under a
partial mask (contract item (b) above).

The bench (`tests/gemv_ragged_cc/gemv_ragged_cc_bench.cpp`) runs two
scenarios back to back in one binary to make the point concrete:

- **RAGGED** (`rows=100`, 4 warps = 128 lanes): the last warp splits 4
  active lanes against 28 early-returning lanes — a genuine runtime
  divergence. The bench asserts output correctness for rows 0-99, that
  memory past row 99's output slot is untouched, that the divergence
  counters actually fired, and zero panics.
- **UNIFORM** (`rows=128`): `rows` is an exact multiple of the lane count,
  so the same guard is uniformly not-taken everywhere in the same compiled
  binary — data-dependent divergence, zero hardware divergence at runtime,
  `divergent_branches == 0`.

Same source, same compiled instrumentation, two different runtime
divergence outcomes depending only on the input — divergence is a runtime
property, not a static one.

### Divergence observability

Six `Stats` counters diagnose divergence behavior at runtime (see
`resources/trace_and_perf_counters.md` for the full catalog): `setrpc_issued`,
`divergent_branches`, `join_switches`, `join_merges`, `join_nops`, and
`divergence_stack_peak`. Because the pass instruments every branch it cannot
prove uniform, `setrpc_issued` and `join_nops` can be nonzero even on a run
where no lane ever actually diverges (a branch the pass conservatively kept,
but that happens to resolve uniform on every input, still pays its
`SETRPC`/`JOIN` issue slots). The four fields that are authoritative
evidence of **actual** runtime divergence — guaranteed zero on a fully
uniform run — are `divergent_branches`, `join_switches`, `join_merges`, and
`divergence_stack_peak`. Use these to confirm a kernel you expect to
diverge (like the ragged-row GEMV above) actually does, or to catch an
accidental divergence in a kernel you expect to stay uniform.

### The tensor core

A weight-stationary 16x16 dot-product array computes 16x16x16 INT8xINT8->INT32
tile matmuls directly out of shared memory, accumulating into TMEM (a
dedicated SM-global memory, distinct from the GPRs and from shared memory).
`row` is a compile-time literal 0..4095 in every call below (encoded as a
12-bit immediate), interpreted **relative to the per-warp TMEM base register**:
`effective_row = (base + row) & 0xFFF` — see "TMEM rows are base-relative
literals" further down.

```c
gpu_set_tmem_base(0);                // this warp's TMEM base = 0 (later rows are base-relative)
gpu_tmemz(0);                        // tmem[0][*] = 0            (overwrite, full row)
gpu_tmma_lo(a_smem, b_smem, 0);      // tmem[0+i][0..15]  += A[i][k]*B[k][j]  (enqueue, async)
gpu_tmma_hi(a_smem, b_smem2, 0);     // tmem[0+i][16..31] += A[i][k]*B2[k][j] (enqueue, async)
gpu_twait();                         // READBACK DRAIN — required before the TMEMRD below
uint32_t row0 = gpu_tmemrd(0);       // lane c <- tmem[0][c]
gpu_tmemld(smem_addr, 8);            // tmem[8][*] <- 32-word SMEM burst at smem_addr (overwrite)
```

`a_smem`/`b_smem` are SMEM byte bases (GPRs, read from lane 0 only — every
tensor op is warp-uniform); `gpu_tmma_lo`/`gpu_tmma_hi` read A at `a_smem` and
B at `b_smem`, both 16x16 INT8 tiles staged via `gpu_shst` beforehand **in the
swizzled tile layout below**.

**Tile layout: the intra-tile XOR row swizzle (spec §2.2).** Operand tiles are
NOT plain row-major. Logical tile row `r` (0..15) lives at 16-byte chunk
`(r & 8) | ((r & 7) ^ T)` of the tile, `T = (tile_base >> 8) & 7`; bytes are
linear within the chunk. For the 256-B-aligned tiles every kernel stages this
means: compute the element's plain row-major address, then apply

```c
addr = gpu_tile_swz(addr);      /* addr ^ ((addr >> 4) & 0x70) — self-keying */
```

**Every** SMEM write of a tile element must go through this mapping (and any
`gpu_shld` read-back of tile data must too); `gpu_tmma_*` reads it back
implicitly. Copying a host-packed row-major 256 B tile blob into SMEM stays a
flat 64-word copy with the destination XOR-ed by the hoisted per-tile key
`(dst >> 4) & 0x70` (see `copy_tile256` in `gemv_kernel.c`); host-side packers
(`tests/common/weight_tile_packer.h`) stay plainly row-major. Why it exists:
consecutive 256 B tile slots get distinct `T`, so a cooperative staging pass
writing one matrix row across 8 consecutive tiles lands on 8 distinct bank
quads — staging `SHST`s go from 8-way bank conflict to conflict-free, provided
your layout puts the 8 tiles of one pass in one contiguous 2,048 B group (the
`mm_common.h` A/B region grouping is the worked example). A tile
whose base has `T = 0` (e.g. `warp*2048`) gets the identity permutation, so
purely per-warp-private single tiles need no code change. `gpu_tmemld` bursts
and non-tile SMEM data are unaffected.

**Where you put those tiles is a contract, not a free choice.** The array is fed
through a small operand staging buffer that the streamer fills with aligned
128-byte bank-row reads (the swizzle costs the fill nothing — the tile is still
one contiguous 256 B). That makes bank conflicts on the operand path impossible
by construction, but it imposes one rule in exchange:

> **Align every `gpu_tmma_*` / `gpu_tmemld` SMEM base to 128 bytes.**

Staging tiles at multiples of 256 B — what every kernel here does — satisfies
this with room to spare. A base that is only 16 B aligned would straddle a bank
row and need three fetch reads instead of two, so it is rejected rather than
absorbed: the hardware keeps a fixed-length fill and stays simple. Violating it
is a **fatal fault** (`PANIC_TENSOR_OPERAND_ALIGN`), not a slowdown — the kernel
panics at issue rather than producing wrong results.

You no longer have to reason about *which* banks a tile lands on. The earlier
rules about avoiding particular offsets between the A and B tiles are gone: the
two operands are fetched on separate cycles, so they cannot collide.

**Async: the readback drain and the SMEM restage hazard.** `gpu_tmma_lo`/`hi`/
`gpu_tmemz`/`gpu_tmemld` only enqueue into the tensor orchestrator's FIFO;
completion is asynchronous and a warp may have several outstanding at once.
Nothing in hardware orders a tensor op against anything else — that is
software's job, in two distinct places:

1. **The readback drain.** Before the *first* `gpu_tmemrd` of a same-warp
   readback sequence, call `gpu_twait()` (or a `gpu_twait_group(N)` that
   provably retires the rows being read). A `gpu_tmemrd` of a row targeted by
   one of the issuing warp's own not-yet-retired `TMMA`/`TMEMLD`/`TMEMZ` ops
   returns an **UNPREDICTABLE** value. One drain covers the whole sequence —
   not one per row (see the 32-row epilog in `mm_common.h`, which
   drains once before the first row). Note the shape of the trap: a k-round
   loop closed by `gpu_twait_group(BATCH)` leaves `BATCH` TMMAs in flight when
   it exits, so *the epilog needs its own drain* even though the loop waits
   every round.
2. **The SMEM restage hazard.** Restaging an SMEM tile a still-outstanding TMMA
   might still be streaming from needs an explicit `gpu_twait()` first — the
   standard idiom is: issue the LO/HI pair, then `gpu_twait()` at the *top* of
   the next iteration, immediately before that iteration's restaging
   `gpu_shst`s (see `gemv_kernel.c`'s and `mm_common.h`'s inner
   loops).

Nothing in hardware backs (1) up — `TMEMRD` has no issue gate (spec §4.3), so a
missing drain is silent numerical corruption on RTL. The simulator is what
catches it: it counts every `TMEMRD` issued while the warp's outstanding-tensor
counter is nonzero (`tmemrd_issued_nonzero_count`) and aborts the run on a read
of an actually-pending row (`tmemrd_hazard_violations`, **fatal by default** —
`--tmemrd-hazard-fatal=false` downgrades it to a count). Both must stay zero
across the suite.

`gpu_twait_group(n)` is the **partial-drain** variant: it holds the warp only
while its outstanding-tensor counter is `> n`, so it releases with up to `n` of
this warp's tensor ops still in flight (`gpu_twait_group(0)` is exactly
`gpu_twait()`). The canonical use is double-buffered pipelining: issue the
current round's `BATCH`-op TMMA batch, then `gpu_twait_group(BATCH)` to wait for
all *prior* rounds to finish while the current round's batch keeps running —
overlapping tensor compute with the next round's staging instead of draining to
zero every round. Because it observes only the issuing warp's own counter, it
is not a cross-warp rendezvous; cross-warp handoff still uses the
`gpu_twait()` + `__syncthreads()` idiom.

**TMEM rows are base-relative literals — the set-once dispatch pattern.**
`row` is encoded directly into the instruction's 12-bit immediate field, so it
cannot be computed from `gpu_warp_id()` at runtime. `gpu.h`'s tensor
intrinsics are `always_inline` functions taking `row` through a GCC `"i"`
(immediate) constraint: as long as the call site passes a real constant
expression and the translation unit is optimized (`-O1` or higher — the
default `kernel_cc` `OPT` is `-O2`), the constant folds through the forced
inline and the constraint is satisfied at compile time; a non-constant
argument fails to compile ("impossible constraint"), not a silent runtime bug.

But the literal `row` is **not** an absolute TMEM row: each warp carries a
12-bit **per-warp TMEM base register** (written by `gpu_set_tmem_base(base)`,
itself an immediate), and every TMEM reference resolves to
`effective_row = (base + row) & 0xFFF`. Because per-warp output regions need
distinct TMEM rows, the standard pattern is the **set-once idiom**: branch ONCE
on `warp_id` to set the base, then run a SINGLE shared body of base-relative
literals `0..rows_per_warp-1` — no per-warp code duplication. The set-once
switch is warp-uniform by construction (`gpu_warp_id()` never varies across a
warp's lanes) and `gpu_set_tmem_base` is itself warp-uniform (full active mask
required) and issue-consumed, so keep it outside any divergent region:

```c
switch (gpu_warp_id()) {              // set-once: the only warp branch
    case 0: gpu_set_tmem_base(0);  break;
    case 1: gpu_set_tmem_base(32); break;
    /* ... case w: gpu_set_tmem_base(rows_per_warp*w); ... */
}
/* one shared body, base-relative literals — runs on every warp */
gpu_tmemz(0);
gpu_tmma_lo(a, b, 0);
/* ... */
```

This replaces the older idiom of duplicating the whole body across `num_warps`
`warp_id` arms with a distinct literal row baked into each arm — the set-once
base collapses the arms to one, freeing the instruction memory the duplication
consumed. A multi-row op (`gpu_tmma_lo`'s 16-row accumulate, `gpu_tmemld`)
wraps ONCE on `(base + row)` then sweeps `effective_row + i` with no re-wrap;
rows past the last physical TMEM row silently clamp (write dropped, read zero),
exactly as an oversized literal behaved before.

**No C `for` loop over the row offset.** A loop such as
`for (int r = 0; r < 16; ++r) gpu_tmemz(row + r);` requires the compiler to
*fully unroll the loop* before the `"i"` constraint can be checked, which is
not guaranteed at any optimization level and reliably fails to compile in
practice. Manually unroll instead — a flat sequence of `row+<literal>`
expressions is an ordinary compile-time constant once `row` itself is inlined
to a literal, with no unrolling required (see `MM_TMEMZ_ALL32`/
`MM_EPILOG_ALL32` in `mm_common.h` for the pattern).

**LO/HI super-tile pairing.** Under a **full active mask**, a lone 16x16
tile's `gpu_tmemrd` would leave lanes 16-31 with another tile's data (no
result for those columns). Compute output in 16-row x 32-column super-tiles
instead: two N-adjacent 16x16 B tiles accumulated into the LO and HI halves
of the SAME 16 TMEM rows via `gpu_tmma_lo` then `gpu_tmma_hi`. One
`gpu_tmemrd(row)` per super-tile row then yields a full 32-wide output row —
one coalesced 32-lane store. This is still the right default for
straight-line, full-warp kernels.

**Divergence relaxes this — masked `gpu_tmemrd` is a supported alternative.**
`TMEMRD` is explicitly the one tensor op that is per-lane maskable (spec
§2.6): under a partial active mask (e.g. a divergent region where only lanes
0-15 are active) it simply does not write the inactive lanes, so a single
16x16 tile's `gpu_tmemrd` is architecturally valid there without pairing —
each active lane gets its own tile's correct result, and there's no "other
tile's garbage" to worry about because the inactive lanes write nothing at
all. Reach for this when your kernel's lanes are already split by an
upstream divergent branch and a half-warp readback is the natural shape;
keep the LO/HI pairing for ordinary full-mask code, where it beats two
masked half-stores.

**Recommended matmul SM tile: 64×128, cooperatively staged.**
`matmul_legacy.c` is the worked reference. It tiles an `M_t × N_t =
64 × 128` SM output tile (`K_s = 64` K-strips) chosen to maximize arithmetic
intensity against the 256-row TMEM: `AI_eff = M_t·N_t / (M_t·w_A + N_t·w_B) =
8192/192 = 42.7` MAC/DRAM-byte (DRAM line-waste `w_A = 1` via full-line A
staging, `w_B = 1` at `N_t ≥ 128`). The resident warps form an `n_blocks ×
m_bands` grid (`n_blocks = min(num_warps, 4)`, `m_bands = num_warps / n_blocks`;
a 2×4 grid at 8 warps); warp `w` owns grid cell `(w / n_blocks, w % n_blocks)` —
a 32×32 sub-tile of 1,024 accumulators in TMEM rows `32w…32w+31` (set-once base
`32w`, so `rows_per_warp = 32`). The **SMEM map** (32 KB, **exactly full** at
8 warps) is two independently ping-ponged regions with **decoupled parities**:
an A region `[0,16384)` of 2 parities × 8,192-B **super-strips** (64 M-rows ×
128 K-columns; band `mb` at `mb·4096`, M-row-group `mrg` at `mrg·2048`, k-tile
`kt = h·4 + kt4` at `kt·256` — so each (band, mrg) is one contiguous 2,048-B
8-tile group), and a B region `[16384,32768)` of 2 parities × 8,192 B (k-tile
group `kt` at `kt·2048`, tile `nb·2 + half` at `(nb·2+half)·256`). Both
groupings put the 8 tiles one staging descriptor fills in one contiguous group,
which is what lets the §2.2 intra-tile XOR row swizzle (`gpu_tile_swz`) make
every staged row bank-conflict-free (degree 1, including the ragged
`K % 128 == 64` tail — the SIMT half-line pass that tail used to need reached
only degree 2). **Full-line A
staging (`w_A → 1`):** A is row-major with K-stride, so a `K_s=64` strip is only
the low or high 64 K-bytes of A's 128-B cache line — staging per round refetched
each line twice. Instead A is staged in whole 128-B lines once per **two** rounds
(round `2j` reads the super-strip's low half, `2j+1` the high half; A parity
flips per super-strip, B parity per round — both selectors recomputed from the
round index, no ping-pong state in the loop). The key move for AI is
**cooperative staging** — all warps partition the work rather than each warp
staging its own operands, so every strip is fetched from DRAM once per SM tile.
Since the copy-engine conversion that partition is over **descriptors**, not
per-lane passes: one `gpu_cp_async` TILE descriptor per 16-row destination group
(A `{R=16, L=128, S=K}` per M-row-group, `L=64` for the ragged tail; B
`{R=16, L=N_t, S=N}` per k-tile group), 4 of each per round at 8 warps,
round-robined over the warps. See *The asynchronous copy engine* below for the
three conversion rules this kernel is the worked example of. Each round runs the **wait_group double-buffer pattern**: it issues
its 16-TMMA batch _r_ behind batch _r-1_ already in the orchestrator FIFO, then
`gpu_twait_group(16)` retires batch _r-1_ (the warp's own counter falling to the
per-round batch size) while batch _r_ keeps the array fed, so the FIFO never
drains empty at a round boundary. This needs a per-warp `gpu_cp_wait()` plus **two** collective barriers per
round, because both per-warp counters (`TWAIT`'s and `CPWAIT`'s) observe only the
issuing warp while the A/B parities are staged and read across warps: the
`gpu_cp_wait()` atop the round establishes "my round-_r_ descriptors have landed
in SMEM", the **visibility barrier** immediately after it promotes those
per-warp facts so that every warp's round-_r_ staging is ordered before any
warp's batch-_r_ TMMA reads it,
and a **drain barrier** after `gpu_twait_group(16)` converts the per-warp "my
batch _r-1_ is done" facts into the global "all batch _r-1_ done" that staging
needs before overwriting the parity batch _r-1_ was reading (a super-strip staged
on round `2j` is first read on round `2j+2`, and the drain barrier there covers
all batches ≤ `2j-1`; that write-after-read argument is unaffected by
asynchronous staging, because a descriptor's SMEM writes strictly follow its
enqueue and every staging `gpu_cp_async` is issued after the drain barrier). The
kernel is additionally **cross-tile software
pipelined**: the _last_ round's staging slot (which has no next round to stage
for the current tile) stages the _next_ `(m,n)` tile's round-0 A super-strip 0 +
round-0 B, overlapping the current tile's `mm_epilog` `gpu_tmemrd` readback so the
array does not idle at the SM-tile boundary. That is only safe because the A/B
parity sequence is made **globally continuous across tiles** — a per-tile phase
(A toggled by `S&1`, B by `R&1`, for `S = ceil(K/128)` super-strips and
`R = K/64` rounds) folded into the existing per-tile band/strip offset registers
(so it costs no new round-loop live state) — which guarantees the parities the
next tile's round 0 reads were last read within the current tile at batch
≤ `R-2`, already globally drained by that last round's drain barrier. Without
continuity an odd `S` or `R` (e.g. `K = 384`, `S = 3`) would restart the next
tile on the parity the in-flight final batch is still reading and corrupt it.
Because the cross-tile stage runs before the epilog under the last round's drain
barrier, the per-tile **prologue barrier is gone**: the next tile's round-0
visibility barrier is the first barrier after all cross-tile staging, and each
tile's own `mm_tmemz` needs none (its `TMEMZ`s are ordered after that tile's
epilog `gpu_tmemrd`s by program order and before its batch-0 TMMAs by FIFO
order). Only tile 0 keeps a cold prologue staging step (hoisted ahead of the
walk). `K % 64 == 0` is the contract; when
`K % 128 == 64` the trailing super-strip is a 64-K tail round — the same copy
descriptor with `L = 64` instead of 128, a tail *shape*, not a second staging
path — and `K = 64` (single round) degenerates to strict per-tile
double-buffering across the two parities.
The host bench
(`matmul_shared_cc_bench.cpp`) enforces the matching shape constraints:
`num_warps ∈ {1,2,3,4,8}` (`num_warps % min(num_warps,4) == 0`),
`M % (32·m_bands) == 0`, `N % (32·n_blocks) == 0`, `K % 64 == 0` (at 8 warps:
`M % 64`, `N % 128`).

### Shared memory and barriers

Per-SM scratchpad (32 banks; `bank = (byte_addr>>2)&31`). Base is a GPR, offset
is a **compile-time-constant** immediate (in bytes). These carry a `"memory"`
clobber so they order against each other, against the tensor-core intrinsics
above, and across `__syncthreads()`.

```c
gpu_shst(value, base, 0);        // shmem[(base+0)>>2] = value
__syncthreads();                 // all-warp BARRIER: pre-barrier stores visible to post-barrier loads
uint32_t w = gpu_shld(base, 128);// gpr <- shmem[(base+128)>>2]
```

### The grid barrier (`gpu_grid_sync()`)

`__syncthreads()` joins the warps of **one** SM and orders the scratchpad.
`gpu_grid_sync()` joins every warp of **every** SM in the launch and orders
**global memory**:

```c
if (gpu_sm_id() == 0) { stage_the_shared_table(); }
gpu_grid_sync();                 /* every SM now sees SM 0's stores */
consume_the_shared_table();
```

Three things to hold onto.

**It divides the launch into epochs.** On release, every global store any SM
issued before the sync is visible to every SM after it (the release drains each
SM's memory path and invalidates its L1). The cross-SM sharing rules apply
*within* an epoch, not across one: in a single epoch two SMs must not write
overlapping bytes with differing values, and an SM must not read what another
wrote in that same epoch. Across the sync, both are fine — which is the whole
point, and it is the only way one SM can consume another's output without
ending the kernel.

**It is a full-warp op and a program contract.** Executing it under a partial
active mask is a fatal panic, so it must sit outside every divergent region —
the `__syncthreads()` discipline, unchanged. And every SM must execute the
**same sequence** of grid syncs or terminate; a mismatch (including one warp
sitting at `__syncthreads()` while its siblings park at `gpu_grid_sync()`)
hangs the launch and surfaces as a `--max-cycles` timeout. Structure it the
same way you structure barriers: the same warp-uniform, *SM-uniform* loop nest
in every role body, exactly one grid sync per iteration.

**It costs a full SM drain.** An SM is not ready until every resident warp has
arrived *and* its whole memory path is quiet — write buffer, MSHRs, the
external interface, the copy engine, the tensor pipeline. That makes it far
dearer than `__syncthreads()`, which gates issue and drains nothing, and far
cheaper than the alternative it replaces: ending the kernel and relaunching.
Budget it per phase boundary, not per inner-loop round.

An SM whose warps have all retired drops out of the join, so a grid sync never
waits on a finished SM. At `--num-sms=1` there is no grid to wait for and the
one SM releases itself, so a kernel using `gpu_grid_sync()` runs unchanged on
the single-SM machine.

### The asynchronous copy engine (global -> SMEM staging)

There are **two** ways to get an operand tile from DRAM into the scratchpad.
The SIMT path is the `gpu_load_u32` + `gpu_shst` loop above: fully general, and
the only option for anything computed. The second is the **copy engine**, a
fixed-function 2D-strided mover that does the whole staging pass — the loads,
the address arithmetic, and the stores — as *one instruction*, off the issue
port. It exists because staging dominated the issue mix: on `matmul_shared_cc`
~71% of issued instructions were staging and its address math, in the shadow of
an array that was already the bottleneck.

Three intrinsics:

```c
gpu_cp_shape(stride, GPU_CP_SHAPE_PACK(rows, row_bytes, mode));  // set the shape (once)
gpu_cp_async(gsrc, sdst);                                        // enqueue one descriptor
gpu_cp_wait_group(n);                                            // partial drain
gpu_cp_wait();                                                   // full drain == group(0)
```

A descriptor copies `R` rows of `L` contiguous bytes each, read from global
memory at row stride `S`:

```c
/* Stage a 64x64 INT8 A-tile from DRAM into the swizzled tile layout TMMA reads. */
gpu_cp_shape(/*S=*/lda, GPU_CP_SHAPE_PACK(/*rows=*/64, /*row_bytes=*/64,
                                          GPU_CP_MODE_TILE));
gpu_cp_async(a_dram + row0 * lda + k0, /*sdst=*/A_TILE_SMEM);   /* 256-B aligned */
gpu_cp_wait();            /* my copies have landed in SMEM     */
__syncthreads();          /* ...and are now visible to everyone */
gpu_tmma_lo(A_TILE_SMEM, B_TILE_SMEM, 0);
```

`gpu_cp_shape()` is **set-once-per-configuration**, like `gpu_set_tmem_base()`,
and both its operands are ordinary runtime GPRs (nothing here is an immediate).
Every later `gpu_cp_async()` **snapshots** the shape, so re-shaping between
descriptors is fine and never disturbs one already in flight. Build the packed
word with `GPU_CP_SHAPE_PACK(rows, row_bytes, mode)` — bits `[15:0]` row_bytes,
`[27:16]` rows, `[31:28]` mode — which constant-folds when its arguments are
literals.

**Two destination modes:**

| Mode | Destination of source byte `(r, j)` |
|------|--------------------------------------|
| `GPU_CP_MODE_LINEAR` | `sdst + r*L + j` — rows packed contiguously. For staging that is *not* a TMMA operand tile (raw vectors, TMEMLD rows, plain buffers). |
| `GPU_CP_MODE_TILE` | the spec §2.2 **swizzled grouped tile layout** TMMA reads: 16-B chunk `c = j>>4` of row `r` becomes within-tile row `r&15` of the `c`-th 256-B tile slot of group `r>>4`, with the self-keyed `gpu_tile_swz()` XOR applied. This is byte-for-byte what a cooperative `gpu_shst` staging loop produces — you just stop writing the address math. |

**Descriptor legality is enforced, not degraded.** A violating descriptor raises
a runtime panic (cause `0xB`) at the `gpu_cp_async` and copies nothing:

- `R >= 1`; `L >= 4` and `L % 4 == 0`; `S % 4 == 0`; `gsrc % 4 == 0`
- `GPU_CP_MODE_LINEAR`: `sdst % 4 == 0`
- `GPU_CP_MODE_TILE`: `L % 16 == 0` **and** `sdst % 256 == 0` (tile-slot aligned
  — this is what makes the XOR a per-tile row permutation and every engine SMEM
  write conflict-free)
- **a row must fit the engine's line buffers**: the cache lines covering one row,
  `⌈((gsrc + r·S) mod 128 + L) / 128⌉`, may not exceed `copy_engine_max_inflight`
  (16) for any row `r`. The engine holds *all* of a row's line buffers until the
  row has landed whole and been written, so a longer row could never assemble.
  At the defaults that is **`L ≤ 1924`** for any alignment (`L ≤ 2048` when `gsrc`
  and `S` are line multiples). Stage more than that as **more rows**, not a
  longer one: `R` contiguous 256 B rows at `S = L = 256` copy byte-for-byte what
  one `R·256` row would, and pipeline across rows besides
- the mode field must be `LINEAR` or `TILE`; other values are reserved
- a `gpu_cp_async` **before this warp's first `gpu_cp_shape`** panics: the reset
  shape is `R = 0`, deliberately illegal.

A global source read out of bounds raises the ordinary memory fault (cause
`0x7`); SMEM destination writes are clamp-tolerant like `gpu_shst`.

**Synchronization — the same shape as `gpu_twait`.** A descriptor is
asynchronous and counted: issuing it increments this warp's **outstanding-copy**
counter (a second counter, independent of the tensor one), and
`gpu_cp_wait_group(N)` holds the warp while more than `N` of *its own* copies
are outstanding. A copy counts as complete only when its last SMEM write has
landed, so a released `gpu_cp_wait()` means "the data is in the scratchpad."

- **Same warp reading its own staged tile:** `gpu_cp_wait()` (or a wait_group
  that covers that descriptor) is enough. Nothing is implicit — TMMA will
  happily stream a destination region a copy is still filling.
- **Cross-warp handoff:** the wait observes only the issuing warp's counter, so
  promote it: producer `gpu_cp_wait()` -> `__syncthreads()` -> consumers read.
  Identical to the `gpu_twait()` + `__syncthreads()` idiom, and it slots into
  the existing two-barrier round structure without adding a barrier.
- **Double buffering:** issue round `r+1`'s descriptors, then
  `gpu_cp_wait_group(BATCH)` to wait only for round `r`'s — staging overlaps
  compute instead of draining to zero every round, exactly as
  `gpu_twait_group()` does for the tensor FIFO.

**Converting a cooperative SIMT stager: the three rules.**
`kernel_cc/examples/mm_common.h` is the worked example — its whole
staging layer is descriptors, with the old routines kept behind
`MM_SIMT_STAGE=1` as an A/B oracle. Three things generalize:

1. **One descriptor per destination GROUP, and pick `R` so the group term
   vanishes.** The TILE address function's group term is
   `(r >> 4)·(L/16)·256`, i.e. it assumes destination groups are packed at
   `(L/16)` tile slots apiece. If your layout uses a *fixed* group stride
   regardless of `L` (matmul_shared keeps 8 slots / 2,048 B per group even when
   only `2·n_blocks` slots are used at `num_warps < 4`), issue **`R = 16`**
   descriptors — one per group — and the term is identically zero, leaving the
   group stride entirely to your own destination address. Where the term
   already *equals* your group stride — matmul_shared's 8-slot groups at
   `L = 128` — one tall descriptor writes byte-for-byte what the `R = 16`
   sequence would, and in a fetch-bound loop it is worth taking: the engine
   walks only the head descriptor of its FIFO and starts the next only after
   the head's last row is written (spec §4.6.2), so every descriptor boundary
   drains the line reads in flight. The warp-specialized matmul shapes stage
   each B round as one `{R = 64, L = 128}` descriptor for exactly this reason
   (`mm_stage_b_single`). In an issue-bound loop the merge buys nothing and any
   runtime shape selection it needs costs issue slots — the data-parallel
   `matmul_legacy.c` keeps `R = 16` — so do not contort a layout to fold
   groups.
2. **Round-robin the descriptors over the warps** (`for (i = warp; i < n;
   i += nw)`), the same partition the SIMT passes used. It keeps per-warp
   outstanding counts and command-FIFO occupancy low, and no warp becomes a
   serialization point. Warps that draw no descriptor in a round just fall
   through their wait — correctness rests on the barrier, not on who issued.
   A single-issuer variant concentrates the FIFO-occupancy issue gate on one
   warp for no reduction in engine work.
3. **`gpu_cp_wait()` replaces "stores completed at issue", the barriers do not
   move.** A SIMT stager's writes are complete when its code has run; an
   engine stager's are not. So the wait goes immediately *before* the
   visibility barrier that already existed, and everything downstream is
   unchanged. The **write-after-read** direction needs no new reasoning at all:
   a descriptor's SMEM writes strictly follow its enqueue, so "enqueued after
   the drain barrier" bounds the engine exactly as "issued after the drain
   barrier" bounded the stores. Only the read-after-write direction changes,
   and the wait is what buys it back.

One caveat the conversion surfaced: **keep the descriptor loop's bounds
branchless.** `min`/`max` over `gpu_num_warps()` written as a C ternary becomes a
branch the divergence pass cannot prove uniform, so it gets `SETRPC`/`JOIN`
bracketing in the hot staging path; rewriting the two of them with `gpu_select`
was worth ~340 issued instructions and 7 spill-arena slots on `matmul_shared`.

Measured on `matmul_shared_cc` (default shape, 8 warps), engine build vs the
`MM_SIMT_STAGE=1` oracle: 15,823 → 13,418 cycles (−15%), 11,235 → 8,474 issued
instructions (−25%), ALU 8,067 → 6,090, LDST 1,888 → 1,056, 384 → 0 `SHST`s,
`mshr_stall_cycles` 2,731 → 2,059, `.text` 4,856 → 2,776 B, spill-arena ops
38 → 31. The array is now unambiguously the binding constraint — warps stall on
a full tensor FIFO rather than on staging work (`tensor_fifo_full_stall_cycles`
2,044 → 6,755, `tensor_tile_cycles` unchanged at ~9,000 out of 13,418) — which
is the intended structural shift, not a regression.

**Relaxed global coherence (read this before pointing a descriptor at kernel
output).** Engine reads bypass L1. They are coherent only with data written
*before* the launch (host/DMA, or a previous launch). Reading a region that a
SIMT global store wrote *in this launch* is **undefined** — there is no fence.
Note that the functional model applies every effect in program order at issue,
so a kernel that breaks this rule can still pass in simulation while being wrong
in hardware; the rule is the contract, not the model's behavior.

**When to use which path.** Two questions decide it, and a staging site must
pass **both** to be worth converting.

*1. Is it a computed operand?* If the destination index is a function of the
data, or of any non-affine index expression, keep it on the SIMT `gpu_shst`
path — the descriptor format is deliberately one 2D-strided shape (no
transpose, no im2col, no gather, no constant fill), so it simply cannot express
these. The canonical examples, all permanently SIMT by design:

| Kernel | Site | Why it cannot be a descriptor |
|---|---|---|
| `attention_head` | Kᵀ transpose staging (`attn_stage_k_transpose`), P copyback from `gpu_tmemrd` | A transpose and a TMEM readback. Cheap anyway — the Kᵀ repack measured ~2% of the full kernel |
| `attention_decode` | per-lane score writes, P writes, the reduction tree | Values computed in registers; there is no global source to describe |
| `softmax_causal` | row-max / row-sum reduction trees, P writes | Same |
| `mlp_forward` | Phase-A embedding gather | Source address indexed through `token_ids` — a data-dependent gather |
| `mlp_forward` | requant-pack scatter/repack | Cross-lane transpose of TMEM readback; there is no global source at all |
| `gemv`, `fused_linear_activation` | the mostly-zero A tile | A 16 B broadcast into row 0 of an otherwise **zero** tile; the engine copies bytes, it cannot write constants |

*2. Is the source shaped so the engine is efficient?* This is the part that is
easy to get wrong, because an inefficient descriptor is still perfectly
**correct**. The engine's cost is driven almost entirely by **`L`, the row
width**, on two independent axes (spec §4.6.2):

- **Reads.** The row walker issues covering line reads **per row, with no reuse
  across rows**. If consecutive rows share a cache line — which is exactly what
  `S == L` with small `L` means — that line is re-fetched once per row. At
  `L = 16, S = 16` that is **8× the DRAM traffic** of the equivalent SIMT loop.
- **Writes.** A row costs `⌈L / (4·banks)⌉` port-owned scratchpad cycles **plus
  a fixed two-cycle re-prime before its first group** (spec §4.6.2 *Write
  cadence*) — so the fixed cost is per *row*, not per byte, and narrow rows pay
  it over and over. At the default 16 banks a bank row is 64 B: `L = 64` fills
  every bank in one group (3 cycles a row), `L = 128` is two full groups
  (4 cycles), and `L = 16` fills four banks of sixteen and still costs 3.

So: **aim for `L` at a whole number of bank rows (≥ 64 B, and 128 B is the
common one) and `S > L`.** `matmul_shared` stages a plain row-major matrix and
naturally lands on `{R = 16, L = 128, S = lda}` — two full bank-row writes per
row, one line read per row, no line shared between rows. That is the shape
the format is built for.

The anti-pattern is a source that is **already pre-tiled into 256 B TMMA
tiles** (anything packed by `tests/common/weight_tile_packer.h`). There the only
descriptor that reproduces the bytes is `{R = 32·tiles, L = 16, S = 16}` — with
`L = 16` the address function's chunk term vanishes, so source chunk `c` lands
at within-tile row `c & 15` of tile slot `c >> 4`, and no other `(R, L)`
reproduces that mapping. It is correct, and it is the worst case on both axes at
once. `gemv`, `fused_linear_activation` and `mlp_forward` were converted,
measured (+61% / +54% / −1.4% cycles, 7.8× / 7.7× / 3.1× DRAM reads) and
**reverted** for exactly this reason; see the Phase-5 result in
`project-plans/swiftly-ferrying-osprey.md` for the full derivation and the
options that would change the verdict. If your operand blob is pre-tiled,
either stage it SIMT or re-pack it row-major first — do not reach for a
descriptor just because the copy is "flat".

**The corollary rule: if you own the layout, store it tile-major.** The
anti-pattern above is only forced when the blob's layout is fixed by something
else. When the producer and the consumer are both yours — a cache, a scratch
buffer, anything a host harness fills and a kernel later stages — choose the
layout so the descriptor is flat. Concretely, store a matrix that will be a TMMA
operand as a dense run of 256 B tiles, `[…][row_tile][col_tile][16 r][16 c]`
int8, with the spec §2.2 intra-tile XOR row swizzle (`gpu_tile_swz`) already
applied to the *offset within the tile run*. Then any whole number of tiles is
one `GPU_CP_MODE_LINEAR` descriptor of **256 B rows at `S = 256`** — one row per
tile, because a row may not span more than `copy_engine_max_inflight` cache
lines and the rows are contiguous anyway: no amplification, no per-row line
re-fetch, and the bytes land in SMEM ready for `gpu_tmma_lo`/`gpu_tmma_hi` with
no address math at all.

The worked example is the decode **KV cache**
(`tests/gpt2_decode_cc/gpt2_decode_layout.h`): it holds K and V as
`[head][t_tile][d_tile][16 t][16 d]`, so a head's `16×64` K block is four
contiguous 256 B tiles. Stored row-major (`[head][t][d]`, 64 B rows) the same
stage would be `{L = 16, S = 64}` — the 8× amplification case. The cost falls on the
*producer* and on any *scalar* consumer: appending one position writes four
16 B chunks at stride 256 instead of one 64 B row, and per-element reads become
tile-indexed (`t_tile·d_tiles + d_tile` for the tile, `(t & 15) ^ (tile & 7)`
for the row). That is not free — it is shifts and XORs on power-of-two tile
counts, but a swizzled row index is *not affinely related* to `t`, so a flat
per-element loop must recompute it every iteration instead of bumping a
pointer. Measured on `attention_decode`'s scalar arm: +11% cycles on the unit
bench, +14% on the real B=16 attention class. **Hoist it out of the inner
loop**: walk the *tile* in the outer loop (compute the tile base and the row key
once), leave only `(key ^ dt ^ r) << 4` inside, and clip the last tile's row
count with a branchless `gpu_select` min rather than padding the walk. That
turned a 30-instruction inner loop back into 21 against an 18-instruction
row-major original. Two further properties make the layout cheap to adopt: the
offset map
is a **bijection** onto the block (assert it — that is the layout's unit test),
and the same `[r][c]` tile shape serves an operand used as A *and* as B, so one
layout covers both.

One honest caveat on the table above: `attention_head`'s *Q* and *V* staging
(`attn_stage_q`, `attn_stage_b_flat`) are plain strided copies, not computed
operands — they fail only test 2, not test 1. Their source rows are
`ATTN_HD = 64 B` apart and a tile row is 16 B, so a descriptor there would be
`{L = 16, S = 64}`: 2× read amplification and the same 16 B write rows. They
stay SIMT for the width reason, and because the whole staging layer is a small
share of that kernel.

### Chaining layers: SMEM-resident activations and the requant-pack epilog

`kernel_cc/examples/mlp_forward_kernel.c` (bench: `tests/mlp_forward_cc/`) is
the first kernel to chain multiple layers — embedding gather -> linear+SiLU ->
linear -> RMSNorm -> logits — across warps in **one launch**, rather than one
kernel per layer. Its header comment is the authoritative reference for the
exact SMEM map and addressing math; this section names the four idioms it
establishes.

1. **SMEM-resident, A-tile-major inter-layer activations.** Activations never
   round-trip through global memory between layers: each layer's epilog writes
   its INT8 output directly into an SMEM region laid out as a sequence of
   row-major 16x16 A-tiles, i.e. already in the layout `gpu_tmma_lo`/`_hi`
   stream — the next layer passes `a_region_base + kt*256` straight to TMMA
   with **no staging copy for A** (only B/weights are staged per k-tile, as
   usual). This also keeps cross-layer handoff inside BARRIER's contracted
   guarantee (shared-memory store->load visibility across warps, spec §2.5);
   global memory has no analogous stated guarantee.
2. **The requant-pack epilog.** `gpu_tmemrd(row)` hands lane `c` one TMEM
   *column* per call, but a packed A-tile word holds 4 columns of one token
   row, and SMEM stores are word-granular (no byte stores) — packing needs one
   cross-lane bounce through a private per-warp scratch region: (a) **scatter**
   each lane's requantized, **saturating**-clamped (`sat8`, explicit
   `[-128,127]` clamp — new relative to `fused_linear_activation`'s epilog,
   which relies on data range instead and is not safe once layers chain) INT8
   byte into `scratch[row][lane]`; (b) **repack**, after the layer boundary's
   `__syncthreads()`, where each lane reads 4 scratch words, `gpu_pack_i8x4`s
   them, and stores one packed word into the destination A-tile position (an
   affine band -> tile-column map). Write it once as a shared helper
   parameterized by (scratch base, dest base, shift constants, activation
   on/off) and reuse it across layers, as `mlp_epilog_row`/`mlp_repack_word` do
   for L1 and L2.
3. **Cross-warp layer chaining with boundary-only barriers.** `__syncthreads()`
   appears **only** at layer boundaries — never inside a band loop, a k-tile
   loop, or an epilog. This is safe because each warp's epilog opens with its
   readback-drain `gpu_twait()` (gpu.h hardware-truth 3a): by the time every
   warp reaches the next boundary barrier, every TMMA reading the previous
   activation region has already retired, so no *additional* `gpu_twait()` is
   needed at the boundary itself (the other one, at the top of each k-tile
   iteration, is the ordinary SMEM-restage hazard from "The tensor core"
   above). Because there is no barrier inside a
   band loop, per-warp band counts may be **unequal** when the band count
   isn't a multiple of `num_warps` — legal only because nothing there
   barriers; the shared per-layer body keeps every layer's barrier count
   uniform across all resident warps regardless.
4. **Multi-layer TMEM reuse via the set-once base idiom.** One
   `switch (gpu_warp_id())` at kernel top sets each warp's TMEM base once (the
   usual set-once pattern — see "The tensor core" above); every layer's bands
   then reuse the **same** 16 base-relative rows in turn (`gpu_tmemz` before
   each band's first TMMA pair), rather than allocating a fresh TMEM region per
   layer.

### Attention: computed-operand transpose staging + the RECIP_NORM epilog

`kernel_cc/examples/attention_head_kernel.c` (bench `tests/attention_head_cc/`)
adds two idioms the earlier benches don't need.

**Computed-operand Kᵀ transpose staging.** The scores matmul needs `B = Kᵀ` in
B-tile layout, but K arrives row-major `[key][dim]`. Unlike a weight blob
(pre-tiled host-side by `pack_weight_tiles`), K is a runtime operand, so the
kernel transposes it while staging: each destination B-tile word gathers 4 keys
(`tile[k_local][j0..j0+3] = K[key0..key0+3][kt*16+k_local]`) that are stride-`HD`
apart in DRAM — **4 byte-loads** (`gpu_load_u32(addr & ~3)` + `gpu_unpack_i8`) +
a `gpu_pack_i8x4`, vs the single contiguous word-load a non-transposed copy (V,
or the `ATTN_NO_TRANSPOSE` ablation) does. The B-tile *destination* layout is
identical either way (so both have the same 2-way write bank conflict from the
16-byte `k_local` row stride); the transpose premium is **entirely read-side**.
Measured at T=64/head_dim=64 it is ~2% of the full-kernel cycles (bench prints
full / staging-only / staging-only-no-transpose) — the "computed-operand
transpose" hardware pause point (plan #1) is **not** triggered at this shape.

**The RECIP_NORM unpack epilog.** The softmax stores *un-normalized* max-scaled
int8 P and an int32 denominator `den = Σ(stored P)`; normalization folds into the
P·V epilog. `gpu_recip_norm(den)` (SFU fid 11) returns a **packed word**
`(eexp << 16) | mant` — a Q0.16 mantissa of `1/den` plus a CLZ exponent, giving
full relative precision at any `den` magnitude (unlike `gpu_recip`'s fixed Q0.31
point, which loses bits for a wide-range sum). Unpack and apply as a
rounding right shift by a **runtime** amount:

```c
uint32_t packed = gpu_recip_norm(den);
uint32_t mant = packed & 0xFFFF, eexp = packed >> 16;   // eexp can be 0 (den==1)
int32_t raw = rshift_round_rt((int64_t)ctx_num * mant, eexp);   // k>=0; k==0 -> v
```

`rshift_round_rt` must mirror numpy `rshift_round` exactly, **including
`rshift_round(v, 0) == v`** — `den == 1` yields `eexp == 0` (reachable per the
reference contract, though real dens are ≫ 1). The per-column requant that
follows (`sat8(sra_round(raw * cx_m[col], cx_s))`, per-column `cx_m` from DRAM)
is the same MUL/MULH + rounding-shift + branchless-`sat8` pattern as the other
requant epilogs.

**Note on runtime shift amounts and false divergence.** A 64-bit variable shift
by a *loaded* amount (`score_s`/`cx_s` read from a DRAM params block) lowers to
gcc's branchy shift helper, and the divergence pass taints every load — so those
internal branches get instrumented and, if the enclosing function is large enough
to spill, can blow the SETRPC→JOIN span. Two fixes, both used here: (1) split the
kernel into per-phase `GPU_NOINLINE` helpers so uniform CSRs (`warp`/`num_warps`)
stay un-spilled and the ownership guards prune; (2) pass the loaded shift amounts
as **function arguments** — `a0`–`a5` are seeded warp-uniform at each function's
entry, so the shift-lowering branches prune (the values *are* uniform in fact).
A shift by a genuinely per-row runtime value (`eexp` from a `den` load) still
instruments, but is uniform across a warp's lanes, so it never splits at runtime
(0 measured divergence).

### Other intrinsics

`gpu_tlookup(base, imm)` (nonlinear-function table read), `gpu_select`,
`gpu_pack_i8x4`/`gpu_unpack_i8`, `gpu_load_u32`/`gpu_store_u32` (global memory,
emitted as real `lw`/`sw` through the cache/timing path), `kernel_exit()`
(ECALL), `gpu_panic()` (EBREAK).

### The special function unit (SFU)

`gpu_sfu(fid, x)` and its named wrappers evaluate one of 16 host-loaded
piecewise-linear function descriptors in a single instruction (spec 2.3). It
shares `gpu_tlookup`'s opcode and unit (`ExecUnit::SFU`) but a different
`funct3`, and critically a different immediate meaning: **the immediate is a
function ID, 0..15, not a table offset** — `gpu_tlookup`'s base-offset idiom
(`tlookup(base, base+1), ...` for manual interpolation) does not apply here.
`fid` must be a compile-time literal, same constraint as the tensor-core `row`
arguments above.

| Intrinsic | Input | Output |
|-----------|-------|--------|
| `gpu_exp2neg(x)` | u16 U5.11 magnitude, `[0,32)` | Q0.16, `2^-u` |
| `gpu_recip(x)` | u32 >= 1 | Q0.31, `1/x` |
| `gpu_rsqrt(x)` | u32 >= 1 | Q0.31, `1/sqrt(x)` |
| `gpu_silu(x)` | signed Q4.11 | signed Q4.11 |
| `gpu_gelu(x)` | signed Q4.11 | signed Q4.11 |
| `gpu_sigmoid(x)` | signed Q4.11 | Q0.15 |
| `gpu_tanh(x)` | signed Q4.11 | signed Q1.14 |
| `gpu_log2(x)` | u32 >= 1 | unsigned Q5.16 |
| `gpu_sin(x)` | Q0.16 turns | signed Q1.14 |
| `gpu_cos(x)` | Q0.16 turns | signed Q1.14 |
| `gpu_recip_norm(x)` | u32 >= 1 | `(e<<16)\|mantissa`, Q0.16 mantissa |

`gpu_recip` vs `gpu_recip_norm`: `gpu_recip` packs its reciprocal into a fixed
Q0.31 output point, so it only has `31 - e` significant bits at large input
magnitudes — a row-wide scale error if you sum several `gpu_recip` outputs of
very different magnitude (e.g. a softmax denominator). `gpu_recip_norm` is the
standard softmax epilog: it bypasses that fixed-point shift and returns
`(exponent << 16) | mantissa`, preserving full ~16-bit relative precision at
any input magnitude, at the cost of the caller doing exponent-aware math
instead of consuming a plain fixed-point value. Reach for `gpu_recip_norm`
whenever the reciprocal feeds a reduction across widely-varying magnitudes;
plain `gpu_recip` is fine for a single, bounded-range division.

**Signed × unsigned Q0.31 products (the MULHSU requant idiom).** `gpu_recip` /
`gpu_rsqrt` return an **unsigned** Q0.31 word whose top bit is a value bit — a
scale up to `2^31 - 2^15`, not a sign. When you multiply a *signed* scalar (a
mean-centered activation, a residual) by that unsigned reciprocal and need the
**full 64-bit** product before the requant shift, write it so the two operands
keep their true signedness:

```c
const uint32_t r  = gpu_rsqrt(ssq);            /* Q0.31, UNSIGNED */
const int64_t  cr = (int64_t)c * (uint32_t)r;  /* signed(c) x unsigned(r) */
const int32_t  t  = (int32_t)((cr + (1LL << (Q-1))) >> Q);  /* round + arith shr */
```

gcc lowers `(int64_t)c * (uint32_t)r` to `MUL` + **`MULHSU`** (signed rs1 ×
unsigned rs2 → high word) — exactly the RV32IM instruction for this mixed-sign
64-bit multiply. Two traps: casting `r` to `(int32_t)` misreads a large Q0.31
value as negative (its top bit is data), and taking only the low 32 bits (a
plain `int32_t` product) silently drops the high word whenever `|c*r|` exceeds
`2^31` — which it routinely does at Q0.31. `layernorm_full_kernel.c` uses this
for `c·r` (mean-centered activation × `RSQRT`) before the per-channel γ fold,
whose ordinary signed×signed `M` product lowers to `MUL`/`MULH` instead.

**Host loading.** Function descriptors are read-only state loaded via DMA
before kernel launch, generated together with the segment tables by
`python3 tools/sfu_tablegen.py emit` (one combined 1040-word image; see spec
2.3.3). A table-only image leaves every descriptor zero, and an all-zero
descriptor decodes as function ID 0 (`RAW`) — so loading just the table
region without descriptors keeps legacy `gpu_tlookup` behavior working
unchanged; you only need the full `emit` image once a kernel actually calls
`gpu_sfu`/one of its wrappers.

### Intrinsic reference

| Intrinsic | Semantics | `row`/`imm`/`fid` literal? |
|-----------|-----------|----------------------|
| `gpu_set_tmem_base(base)` | set this warp's TMEM base register; later `row`s resolve to `(base+row)&0xFFF`; issue-consumed, warp-uniform | yes |
| `gpu_tmma_lo(a_smem, b_smem, row)` | `tmem[eff_row+i][0..15] += A[i][k]*B[k][j]` (`eff_row=(base+row)&0xFFF`); enqueue, async | yes |
| `gpu_tmma_hi(a_smem, b_smem, row)` | same, columns 16..31 | yes |
| `gpu_tmemrd(row)` | `lane c <- tmem[row][c]`; ordinary GPRF writeback. **Drain first** — `row` must not be targeted by any unretired tensor op of this warp, or the value is UNPREDICTABLE | yes |
| `gpu_tmemz(row)` | `tmem[row][*] <- 0`; enqueue, async | yes |
| `gpu_tmemld(addr, row)` | `tmem[row][c] <- smem_word(addr+4c)`; enqueue, async | yes |
| `gpu_twait()` | stall until this warp's outstanding-tensor counter is 0 (a full drain) | — |
| `gpu_twait_group(n)` | stall while this warp's outstanding-tensor counter is `> n`, releasing with up to `n` of its own tensor ops still in flight; `gpu_twait_group(0)` == `gpu_twait()` | `n` yes |
| `gpu_shld(base, imm)` / `gpu_shst(val, base, imm)` | shared-memory load/store | `imm` yes |
| `gpu_cp_shape(stride, packed)` | set this warp's copy shape `{S, R, L, mode}`; snapshotted by every later `gpu_cp_async`; warp-uniform, issue-consumed | no (both GPRs) |
| `gpu_cp_async(gsrc, sdst)` | enqueue one 2D global->SMEM copy descriptor; async, increments the outstanding-copy counter | no |
| `gpu_cp_wait_group(n)` | stall while this warp's outstanding-**copy** counter is `> n` | `n` yes |
| `gpu_cp_wait()` | full drain of this warp's copies == `gpu_cp_wait_group(0)` | — |
| `GPU_CP_SHAPE_PACK(rows, row_bytes, mode)` | pack the `gpu_cp_shape` word; `mode` is `GPU_CP_MODE_LINEAR` / `GPU_CP_MODE_TILE` | constant-folds |
| `__syncthreads()` / `gpu_barrier()` | all-resident-warp barrier | — |
| `gpu_grid_sync()` | grid-wide barrier across every SM of the launch; full-warp, orders global memory, costs a full SM drain | — |
| `gpu_tlookup(base, imm)` | nonlinear-function table read | `imm` yes |
| `gpu_sfu(fid, x)` / named wrappers (`gpu_exp2neg`, `gpu_recip`, `gpu_rsqrt`, `gpu_silu`, `gpu_gelu`, `gpu_sigmoid`, `gpu_tanh`, `gpu_log2`, `gpu_sin`, `gpu_cos`, `gpu_recip_norm`) | one-instruction PWL special function; see table above | `fid` yes |
| `gpu_load_u32(addr)` / `gpu_store_u32(addr, v)` | global memory (real `lw`/`sw`) | no |
| `gpu_select(cond, a, b)` | branchless `cond ? a : b` | no |
| `gpu_pack_i8x4` / `gpu_unpack_i8` | INT8 pack/unpack helpers | no |
| `kernel_exit()` / `gpu_panic()` | ECALL / EBREAK | — |

## Memory model and ABI

The simulator is Harvard — instruction fetch and `lw`/`sw` hit separate stores.
The linker script enforces the split:

```
IMEM [0, GPU_INSTR_MEM_BYTES)  .text ONLY                (instruction BRAM)
DMEM [0x00002000, low MBs)     bench data buffers        (written by the bench, not the loader)
DMEM [0x03D00000, 0x03E00000)  .rodata/.data/.bss        (kernel constants + globals, 1 MB)
DMEM [0x03E00000, 0x04000000)  per-gwarp stacks          (64 gwarps * 32 lanes * 1 KB = 2 MB)
```

The runtime region's numbers live in one place, `kernel_cc/runtime/gpu_memory_map.h`
(`GPU_KERNEL_RUNTIME_BASE`, `GPU_STACK_TOP`, `GPU_STACK_GWARP_BLOCKS`, …): CMake
substitutes them into the linker script, and host benches include the header to
keep their data below the region. The whole map sits inside the first 512 MB
pseudo-channel slice, which the multi-SM placement maps identically on every SM
(spec §6.8).

- **`.text` only in IMEM.** Any `.rodata` the compiler emits is read by `lw`, so
  it must live in data memory — the linker places it high in DMEM, never in the
  low instruction window (a low `.rodata` would be unreadable by loads).
- **`.text` budget.** Only code occupies the 32 KB instruction BRAM (8192
  instructions); every kernel in the tree is far under it — a matmul is 4–6 KB —
  so a layer's kernel set fits one image together. The cap is a single
  build-time value, `GPU_INSTR_MEM_BYTES` (CMake cache var → both the linker
  `@IMEM_BYTES@` and `SimConfig::instruction_mem_size_bytes`); raise it only if a
  kernel overflows (the linker errors rather than silently overrunning), and note
  it costs target-FPGA BRAM and is an architectural change (update the spec).
- **Per-lane stack.** Global memory is shared across all 32 lanes, so `crt0`
  gives each (warp,lane) its own 1 KB stack slice (`sp = __stack_top −
  flat_lane*1024`). This is why spills are *correct* — but also why they are
  *expensive* (see below).
- **TMEM and shared memory are not cleared at launch** (spec §6.6, §5.7, §7.1).
  TMEM is zeroed only by `CTRL.RESET`; every launch — including a host chain's
  relaunch of the next kernel — sees the rows exactly as the previous kernel
  left them. A kernel therefore initializes every TMEM row it accumulates into
  (`gpu_tmemz`, or `gpu_tmemld` of a bias) before its first `gpu_tmma_*`, and
  never reads a row it has not written in this launch. The scratchpad's
  contents at launch are **undefined**: read only SMEM bytes this launch wrote
  (`gpu_shst` or a copy-engine row). The per-warp TMEM base (`gpu_set_tmem_base`)
  and the copy shape *are* cleared on every launch. The simulator enforces the
  contract by construction rather than by a checker: its scratchpad starts as
  the poison word `0xDEADBEEF`, and its TMEM carries the previous launch's sums
  into the next launch of a chain, so a kernel that leans on zero-initialized
  on-chip state fails its bit-exact check in simulation instead of on hardware.
- **Two lanes of one store may not write one byte with different values**
  (spec §5.2). When several active lanes of a single `gpu_store_u32` (or a
  sub-word store) name the same **byte**, the value stored there is
  **undefined** — it need not equal what any lane wrote — unless every
  colliding lane writes the **same** value for that byte, which is defined and
  stores that value. Lanes writing *different* bytes never collide, so the
  ordinary coalesced pattern (one word per lane) and byte-packing patterns
  (four lanes filling four bytes of one word) are unaffected. There is no
  highest-lane-wins rule here: do not write a scatter that resolves duplicate
  destinations by lane index, and never use one as a reduction. The enforcement
  is a **fatal simulator fault** — a differing-value same-byte collision aborts
  the run naming the PC, warp, byte address, and the colliding lanes and values
  — so this is not a contract a kernel can violate quietly in simulation and
  then discover in hardware. The shared-memory scatter (`gpu_shst`, §5.7) is a
  separate path and keeps its own highest-lane rule.

## Performance guidance

These levers determine whether a C kernel matches hand-written assembly.

### 1. `gpu_select` vs a divergent branch — a performance choice, not a correctness one

Both compile and run correctly today (see "The residual uniformity contract"
above), so this is purely about cost. A conditional branch the instrumentation
pass could not prune costs:

- **One `SETRPC` per dynamic execution of the branch, plus one `JOIN` per
  region exit** — paid even when the branch turns out uniform at runtime. For
  a straight-line `if` that is ~2 extra instructions total, but for a kept
  *loop* branch the `SETRPC` re-arms **every iteration** (a 16-iteration loop
  costs 16 SETRPCs + 1 JOIN, ~18 dynamic instructions per warp), and a
  multi-return function adds one unification jump per return path. Measured
  on `gemv_cc` (8 kept regions, all uniform loop bounds): **+5.0% issued
  instructions but only +0.22% cycles at 8 warps** — latency hiding absorbs
  nearly all of the extra issue slots. A `JOIN` against an empty stack is a
  cheap no-op, not a stall.
- **Full serialization when the branch actually diverges at runtime.** Both
  sides of the branch run, one after the other, on disjoint lane subsets —
  never both at once. The clean-room timing reference trace F1 (a simple
  forward `if`/`else`, `resources/timing_reference_traces.md`) works this out
  exactly: a genuinely diverged path costs **8 cycles** more than the same
  binary taken uniformly (5 cycles for the `JOIN_SWITCH` refill, plus the
  serialized second body and its own `JOIN` resolve). That cost is per
  divergence *event*, not a fixed kernel-wide tax — a warp whose branch
  resolves uniform on the current input pays only the two cheap issue slots;
  loose round-robin scheduling can also hide much of the serialization
  latency behind other resident warps' work.

`gpu_select(cond, a, b)` sidesteps this for a lane-varying *value* — it
lowers to branchless arithmetic (`(a & mask) | (b & ~mask)`), so there is no
`SETRPC`/`JOIN`, no reconvergence-stack entry, and no risk of runtime
serialization regardless of how the condition varies across lanes. Prefer it
over a branch when you only need to pick between two cheap-to-compute
values; reach for an actual divergent `if` when the two sides do
meaningfully different, expensive work (different memory access patterns,
different loop trip counts) where computing both unconditionally would cost
more than the divergence itself.

**Watch the zero-arm select.** `gpu_select(cond, v, 0)` — a mask with a
constant-0 arm — collapses to `v & (0-cond)`, and gcc's cost model happily
"optimizes" *that* back into a real conditional branch (skip the combine when
`cond` is false). If `cond` is lane-varying (e.g. a causal `col <= row` mask)
the pass then keeps that branch and it **splits the active mask at runtime** —
the exact divergence `gpu_select` was meant to avoid. `softmax_causal_kernel.c`
hit this masking attention P to zero; the fix is to apply the predicate as an
explicit arithmetic AND built from a **sign shift**, not a boolean:
`int32_t vmask = ~(((int32_t)row - (int32_t)col) >> 31); p &= vmask;` (all-ones
when valid, zero when masked). gcc treats the shift-derived word as data and
keeps the AND branchless — verified by `divergent_branches == 0` in the bench.
A select whose false arm is a *non-zero* value (e.g. seeding an invalid max
lane with `INT32_MIN`) does not trip this and stays branchless as written.

### 2. Keep the tensor core fed: restage ahead, TWAIT only where required

`gpu_tmma_lo`/`gpu_tmma_hi` are async and multi-outstanding, so the SM does not
stall on them the way it stalls on a dependent load — the risk is instead
**over-synchronizing**: calling `gpu_twait()` more often than the two
obligations require serializes the tensor core behind its own drain and gives
up the back-to-back-tile throughput the array is built for. Follow the pattern
in "The tensor core" above exactly: `gpu_twait()` once at the top of each
k-tile iteration, immediately before that iteration's restaging `gpu_shst`s,
and once more at the head of the epilog (the readback drain) — never more than
once per iteration, and never once per `gpu_tmemrd` row.

Note that with the default simple-dual-port scratchpad banks
(`shared_mem_dual_port`, spec §5.7), restaging `gpu_shst`s drain on the banks'
write ports even while a tensor stream is actively reading — stores no longer
wait out tensor streams (their own warp's or another's); only `gpu_shld`
still does. The `gpu_twait()` discipline above is therefore not about port
contention at all: it is the **data hazard** — the hardware gives no ordering
guarantee between a store and a stream that reads the same words, so the wait
is what keeps you from overwriting a tile a still-outstanding TMMA is
streaming.

### 2b. Two accumulator parities: running an epilog in the array's shadow

TMEM is 512 rows (spec §7.1) — twice the accumulator area the recommended
64×128 matmul tile needs — so a warp can own **two** output regions and
alternate them per output tile: read tile *N*'s results out of parity `p` while
the array is already accumulating tile *N+1* into `p^1`. `matmul_legacy.c`
implements this behind `MM_SHADOW_EPILOG=1`; the three mechanics generalize.

**Address the second parity with a negative row literal, not a second code
body.** TMEM rows are compile-time literals, so a two-region kernel naively
needs two copies of every TMEM-touching block — instruction memory the rest of
a layer's kernel set, sharing the one image, should not have to give up.
Instead, keep the base register pointed at the parity you are *accumulating*
(which is also the one the next epilog *reads*, so the round loop, the `TMEMZ`
zeroing and the entire epilog keep literals `0..N-1` unchanged), and give only
the *other* parity an explicit offset: `+N` from a low-half base, `−N` from a
high-half base. A negative literal is exact — `imm12` is the raw 12-bit field
and the row resolves as `(base + imm12) & 0xFFF` (spec §2.2) — provided
`base − N >= 0`. Re-point the base once per tile with a
`gpu_set_tmem_base` switch indexed by `2*warp + parity`. A *single* relative
literal cannot serve both parities (it would have to be `−N` from one and `+N`
from the other), which is why the base moves and the epilog does not.

**Order the readback with a wait-group, not a full drain.** Enqueue the next
tile's `TMEMZ`s and its first TMMA batch (call the total `G`) *before* the
epilog, then open the epilog with `gpu_twait_group(G)` instead of
`gpu_twait()`. Because the orchestrator retires a warp's TMEM writes in issue
order, `outstanding <= G` can only hold once every op older than that group has
retired — so the rows you are about to read are committed, while the array
keeps streaming. The in-flight group writes only the other parity, so the
§7.1 `UNPREDICTABLE` same-row case never arises. The `TMEMZ`s ride ahead of the
TMMAs in the same FIFO, so the zeroing needs no wait or barrier of its own.
Keep the wait *after* the epilog's own per-column bias/scale loads so those DRAM
loads issue in the wait's shadow. On the final tile there is nothing to enqueue:
fall back to `gpu_twait()`.

**Watch the SETRPC reach when the kernel grows.** The divergence pass's `SETRPC`
is a B-type branch, so a reconvergence target more than ±4 KiB from its arming
site is unencodable, and a big `kernel_main` with a whole-walk uniform region
(common once the spill-interleave arena makes loop bounds look lane-varying to
the taint analysis) can cross that. `tools/divergence_pass.py` fails the build
with an explicit span error; the fix is to out-line straight-line blocks
(`GPU_NOINLINE`, and keep them branch-free so a callee reached with an RPC
already armed cannot consume it) or to make the arming branch provably uniform.

**Measured (2026-07-26): this is currently a small LOSS, and the toggle ships
OFF.** On real GPT-2 prefill the shadowed form cuts `twait_stall_cycles` 17%
(12.83M → 10.64M) but total cycles rise 0.7% (48.12M → 48.45M), all of it in
the matmul stages; on the standalone production shapes (`64×2304×768`,
`64×3072×768`) `twait` falls 45–47% while totals rise 1.3–1.8%. The cause is
measurable: keeping a second tile resident deepens orchestrator-FIFO occupancy,
which interleaves the warps' TMMA issue more finely and lengthens
`tensor_tile_cycles` on a path that is already ~97% array-bound. Use the idiom
when the epilog is long *and* the array has slack; do not assume it is free.
(These numbers predate the removal of the streamer's activation-refetch skip;
the A/B is due a re-measure.)

### 2c. Warp specialization: one steering warp, an epilog fleet

The idiom above is bounded by a warp's own program order — a `gpu_tmemrd` can
never be reordered ahead of the warp's own pending writes, so the overlap only
ever hides *its* epilog behind *its* next batch. The way past that is to stop
writing one program for all warps and split them by **role**.
`matmul_gemm.c` implements this (spec §9.1):
warp 0 owns the entire SM tile — all `gpu_cp_async` descriptors, all
`gpu_tmemz`/`gpu_tmma_*`, all `gpu_cp_wait`/`gpu_twait` — and warps 1..7 issue
no tensor op at all, draining the *other* TMEM parity's writeback while the
array runs. `matmul_narrow.c` is the same split at a narrow-M 16×128 SM tile:
warp 0 steers, warps 1..3 drain 4 sub-tiles of 16×32. Four things generalize to
any warp-specialized kernel.

`matmul_narrow.c` also shows how a shape **buys staging depth inside the fixed
scratchpad**: its 16-row A super-strip occupies only 2,048 B, so its A parities
are 2 KB rather than the 64-row shapes' 8 KB, and the slack pays for a **third**
8,192-B B parity (ring 4,096 / 12,288 / 20,480) — a 28 KB map inside the
default 32 KB. The third parity is what buys the round loop its full overlap:
with two parities the staging enqueued while round *r* runs targets the parity
round *r* is *reading*, so the enqueue cannot precede round *r*'s retirement
while engine continuity needs it to — a contradiction that forces a full array
drain every round. A third parity moves that write onto the parity round *r−1*
read, and "round *r−1* has retired" is provable by a threshold `gpu_twait_group`
placed **after** round *r*'s batch is issued, so the staging build and the
32-`TMMA` issue window run inside the previous batch's drain. **A kernel's
staging map must fit the default scratchpad** (`SimConfig::shared_mem_size_words`,
spec §5.7): the scratchpad is a *machine* parameter — the RTL elaborates it as a
package constant, and the functional model allocates it once at construction —
so no launch-time knob can enlarge it. A map that reaches above the top is
dropped by the simulator's clamp-tolerant path and *aliased* onto the low region
by the hardware's narrow address fields, a silent wrong answer either way; both
RTL launch paths refuse a config that names any other geometry.

**Make the barrier count identical in both role bodies, and say so in a
comment.** `__syncthreads()` releases only when every *resident* warp arrives
(spec §4.9), so a role body that executes one more or one fewer barrier than
its partner deadlocks — silently, as a `--max-cycles` timeout. The cheap
structural guarantee is to give both roles the *same* warp-uniform loop nest
and put exactly one barrier in each iteration of each, with none anywhere else
(no prologue barrier, no tail barrier, none inside a helper). Where in the body
the barrier sits is then free to differ, and that is what builds the pipeline:
put the producer's at the **bottom** of its iteration and the consumer's at the
**top** of its own, and barrier *k* automatically separates "producer finished
item *k*" from "consumer drains item *k*". Register a CTest with an odd item
count — a mismatch shows up there first.

**Both hazard directions are the barrier's job, but only one has a wait.**
Producer→consumer (RAW) is the standard `gpu_twait()` + `__syncthreads()`
handoff. Consumer→producer (WAR — the fleet's `gpu_tmemrd`s of a parity versus
the steering warp's next writes to it) has *no* counterpart instruction, and
does not need one: `BARRIER` gates issue, so every read has issued before the
release and a post-release TMEM write is still tens of cycles from committing
(spec §7.1's cross-warp WAR obligation). Note which threshold the producer's
drain can legitimately use: a wait-group only proves "everything older than the
last `N` ops retired", so it works only if the producer has *already enqueued*
`N` newer ops. In this shape it has not — the next tile's parity is the one the
consumer is still reading — so the drain is a full `gpu_twait()`. That is
cheaper than it looks: a full drain idles the *warp*, not the array, which
keeps draining the backlog, and the warp has nothing else to do.

**Deleting a barrier can be the point.** A per-round `__syncthreads()` in a
cooperative kernel usually exists to promote a *per-warp* fact (`gpu_cp_wait`:
"my copies landed"; `gpu_twait_group`: "my batch retired") into a *global* one,
because staging and consumption are split across warps. Concentrate both on one
warp and the per-warp fact is already the global fact — the two per-round
barriers vanish and the kernel synchronizes once per output tile instead of
twice per K-round. That is also what makes the single issuer affordable: its
`CPWAIT` and barrier stalls ride the orchestrator-FIFO backlog it has already
built, and the scheduler's FIFO occupancy gate paces its issue for free.

**The single issuer owns the issue ORDER, which is a resource.** With eight
warps interleaving in the shared orchestrator FIFO, no warp can control what
lands adjacent to its own ops. One issuer can: this kernel reorders its `TMMA`
stream **A-tile-major** — for each activation tile, all four N-blocks back to
back. The hardware gives no fill-length reward for it (every staging fill
fetches both operand tiles, spec §4.6.1), so treat it as a regularity choice
for the issuer's own address and staging stream, not a cache-hit lever. Watch
`Stats::tensor_outstanding_peak` when you do this — one warp carrying a whole
tile's ops sits at the `tensor_fifo_depth` cap continuously.

**Measured (2026-07-26), classic `int32` epilog, `MM_FUSE=0`.** Structurally
everything moves the right way (`twait_stall_cycles` −90%, issued instructions
−49%, `tensor_fifo_full_stall_cycles` −83%), but total
cycles rise **2.2–7.6%** at the default 17-cycle memory latency: an unfused
epilog is so short that the data-parallel form already runs ~97% array-bound,
so there is no epilog window to recover and the new per-tile serialization
(one warp ramping 256 `gpu_tmemz` while the fleet's store burst competes for
issue slots) is a net cost. At a 64-cycle external latency the same kernel is
**1.6% faster** than the data-parallel form — the deep single-issuer backlog
absorbs `CPWAIT` stalls that eight shallow per-warp backlogs cannot. The lesson
is the general one: warp specialization pays for the *work you move into the
window*, so measure the epilog's size before adopting it.

**Measured (2026-07-26), FUSED epilogs, `MM_FUSE=1/2/3` — the payoff case.**
Give the fleet a *real* epilog (per-column requant, the GELU chain, the int16
residual carry) and the same restructure wins on every GPT-2 projection shape
at `M=64`: qkv `2304×768` 585,804 → 547,338; proj `768×768` 274,647 → 223,594;
fc1 `3072×768` 1,064,378 → 844,774; fc2 `768×3072` 719,424 → 666,708 cycles —
**31 / 43 / 49 / 44%** of the epilog's added wall time recovered (44.5%
aggregated over one layer). The kernel change is almost nothing: the fleet
calls the *unmodified* fused epilog helper, and the only edit is that its
`gpu_twait()` drain compiles out (a warp that issues no tensor op has nothing
outstanding, and the per-tile barrier already orders it against the steering
warp). Three practical notes fall out of the measurement:

- **The window, not the fleet, is the constraint.** The gain is bounded by how
  much array time the tile has. At `K=768` (12 rounds ≈ 24.6k array cycles per
  tile) a 32-row fused epilog fits; at `K=128` (2 rounds ≈ 4.1k) it does not,
  and the warp-specialized build is **+4%**. Compute the ratio before adopting.
- **Do not micro-optimize the fleet's latency.** Prefetching the epilog's
  per-column `bias`/`M` lines one barrier early — the classic "hide the miss
  under the barrier wait" move, and a real win in the data-parallel form where
  those loads ride the `TWAIT` — measured −0.04%/−0.09% on two shapes and
  +0.35%/+0.10% on the other two. The fleet has slack; the extra issued
  instructions do not.
- **Do not blend the roles.** Handing the steering warp an eighth epilog share
  so the fleet's critical warp drains one sub-tile instead of two costs
  **+3.5…+15.3%**. `twait_stall_cycles` names the mechanism: it collapses to
  ~1.7k, i.e. the steering warp now spends the array-drain window running an
  epilog, so the drain stops overlapping anything and the epilog lands on the
  tile boundary serially. A specialized warp's idleness at the boundary is
  *load-bearing*; filling it is not free.

### 3. Minimize register pressure — spills coalesce, but only if they qualify

A compiler spill writes `sw reg, off(sp)`. Each lane has its own 1 KB-apart
stack slice, so *naively* one **uniform** spill scatters across **32 distinct
cache lines** — a spill would cost roughly **32× a recompute**.

**The spill-interleave pass removes that penalty for the common case.**
`add_gpu_kernel()` runs an automatic assembly pass
(`tools/spill_interleave_pass.py`) *before* the divergence pass that
reinterprets each warp's 32 KB stack block as an **interleaved arena**: virtual
stack word *k* of lane *l* (SM-global warp *w* = `sm_id*num_warps + warp_id`)
lives at `T_w − w*1024 − (k+1)*128 + l*4` (with `T_w = __stack_top − w*32768`), so all 32
lanes' copies of one slot form a single 128-byte line. Every `off(sp)`
spill/reload is rewritten to be relative to a reserved cursor register (`tp`, the
physical address of the word at virtual `sp`; `gp` is scratch), leaving `sp` as a
dead virtual pointer. A **uniform** spill then coalesces to **one** cache line
instead of 32. `crt0` initialises `tp` and the linker aligns `__stack_top` to
128 B; the ABI is otherwise unchanged.

The `− w*1024` term is a **per-warp set-skew**. The warp stack stride 32768 is
congruent to 0 modulo the direct-mapped L1's set span, so without the skew every
warp's copy of spill slot *k* aliases to the *same* cache set — round-robin
warp execution then thrashes that set at ~100% miss regardless of L1 capacity.
Skewing each warp's arena base down by `w*1024` (≥ the 8-line hot-frame span;
monotone in the global index, so arenas never overlap across SM boundaries)
lands the warps' frames in disjoint sets, converting those cross-warp
conflict misses into hits. The skew is a pure `tp`-init change in `crt0`; the
rewrite rules stay `tp`-relative and unchanged.

**When the pass bails, the 32× cost returns.** The rewrite is
**all-or-nothing per translation unit** and only sound when no frame slot's
*address is taken*. If any function in a file does something that could alias an
interleaved frame through a raw pointer, the pass leaves the **entire file
byte-identical** (scattered contiguous stack, old cost) and warns. It bails when
`sp` appears as anything other than a memory-access base `off(sp)` (in
`{lw,sw,lh,lhu,lb,lbu,sh,sb}`) or the frame adjust `addi sp,sp,imm` — i.e. on
`addi rd,sp,imm` (address taken / `&local`), `mv rd,sp`, a dynamic/`sub sp,sp,rN`
frame, `sp` as an ALU source, or a frame-pointer spill/reload. **Residual
contract:** *don't take the address of a stack local (or pass `&local` to a
non-inlined callee) in a kernel that relies on interleaved spills* — it forces
the whole file back to scattered spills. There is also a static **hard error**
(not a bail): if the worst-case call-chain frame sum exceeds the 1 KB per-lane
budget, the build fails rather than silently corrupting neighbouring lanes.

Two `add_gpu_kernel()` options control the stage:
- `REQUIRE_SPILL_INTERLEAVE` — pass `--require` so a source change that trips a
  bail *fails the build loudly* instead of silently regressing to scattered
  spills. `matmul_shared_cc_kernel` sets this (its register discipline is
  fragile; a bail would be a silent perf cliff).
- `NO_SPILL_INTERLEAVE` — skip the stage entirely (compile straight to the
  divergence pass).

Register pressure still matters even with coalescing (each spill is a real
extra load/store, and a *lane-varying* spill still touches multiple lines up to
the active-lane count), so the consequences below stand:

- **Recompute, don't carry.** Unlike a normal CPU port, prefer recomputing an
  address with a `mul` inside a loop over carrying a running pointer across a
  long loop, when carrying would push the live set into spills. (Carrying running
  pointers to "save multiplies" is a classic pessimization here.) One nuance:
  the multiply unit is narrow (`num_multiply_lanes`, default 4 — spec §4.4), so
  a `mul` has a 12-cycle issue→writeback latency and consecutive `mul`s issue at
  most one per 8 cycles. Recompute with shifts/adds when the stride is a
  power of two; a real `mul` recompute is still far cheaper than a spill, but
  no longer nearly free, so don't gratuitously multiply in the innermost loop
  when an add-carried index costs no extra live register.
- **Keep the hot loop's live set small.** TMEM accumulation state lives off the
  GPRs entirely (in TMEM, not GPR-resident); keep the SMEM tile addresses and
  loop indices that *are* GPR-resident minimal.
- **`-O1` can beat `-O2` for register-bound kernels.** `-O2`'s loop-invariant
  motion hoists address bases into long-lived registers that then spill; `-O1`
  hoists less. Pass `OPT -O1` to `add_gpu_kernel`. The matmul_shared port is
  register-bound (many baked per-warp TMEM/SMEM bases plus tile-staging
  scratch) and uses `-O1`. Compute-bound kernels (e.g. gemv) keep the default
  `-O2`.
- **At the pressure ceiling, take allocation out of the allocator's hands.**
  The cooperative-K-strip matmul port sits at the register-file limit, and the
  techniques that got it from ~15x to ~1.4x of the hand-written assembly
  (DRAMSim3, 128x768x768) are all about *removing allocator discretion*:
  1. **Keep the hot path call-free.** A call clobbers every caller-saved
     register, so anything live across it needs a callee-saved home — and once
     those run out, the allocator parks loop state in stack slots it then
     load-modify-stores *per iteration*. The port bakes the whole K-strip round
     loop into the per-warp `switch` arms (macro `MM_KB_LOOP`) so the round
     path contains no calls; only the cold per-super-tile blocks (TMEMZ batch,
     epilog readback) remain out-of-line.
  2. **Pin the outer live set with local register variables**
     (`register uint32_t m asm("s4") = ...`): the handful of values live across
     the whole (m, n) walk get explicit callee-saved homes the allocator cannot
     spill. Pin only what is genuinely live across calls; over-pinning starves
     the arms.
  3. **Rematerialize instead of carrying.** `gpu_warp_id()`/`gpu_lane_id()`/
     `gpu_num_warps()` are one `csrr` each — re-read them at each use site
     rather than holding them live (the intrinsics are volatile asm, so the
     compiler cannot CSE them away, but beware: it may still compute once and
     *spill* the result if the value is held in a long-lived variable).
  4. **Tie staging cursors to single registers** with an empty asm
     (`__asm__("" : "+r"(g), "+r"(d))` at the end of each unrolled pass):
     without it, GCC reassociates an 8-pass address chain into several
     parallel base+offset cursors, and the extra live registers evict real
     loop state into spills.
  Expect **fragility**: allocation at this pressure is a knife's edge, and a
  structurally innocent change (hoisting one staging call out of the arms)
  re-introduced per-round spills and a large traffic regression before being
  reverted. The spill-interleave pass now *coalesces* those uniform per-round
  spills to one line each, but the discipline still matters (fewer spills is
  still fewer instructions). Re-check `grep -c '(sp)' <kernel>.s` (the raw
  pre-pass assembly, to gauge spill count) and the `unique_lines_histogram`
  32-line bucket (which should stay **0** — a non-zero bucket means a spill
  the pass could not coalesce, i.e. a bail, or a genuinely lane-varying
  access) after any edit to a register-bound kernel.

### 4. 64-bit fixed-point math: force `mulh`, specialize runtime shifts

Two codegen traps cost real cycles in requant-style epilogs (found while
fusing the GPT-2 epilogs into `matmul_shared` —
`project-plans/keenly-fusing-swift.md`):

- **The widening-multiply pitfall.** At `-O1` riscv-gcc lowers
  `(int64_t)i32 * (int64_t)i32` as a FULL 64x64 DImode multiply — **4**
  MUL-unit ops instead of the widening `mul`+`mulh` pair. On the single-slot
  4-lane multiply unit (8-cycle occupancy per warp op) that doubles the MUL
  pressure of every fixed-point rescale. When a 64-bit product matters, get
  the high word explicitly (inline-asm `mulh`, as `mmf_mulh32` in
  `mm_common.h`, or a signed*unsigned form the compiler folds, as
  `layernorm_full_kernel.c`'s `(int64_t)c * (uint32_t)r`) and check the `.s`.
- **Runtime-shift lowering.** A 64-bit `>> k` with runtime `k` emits `k>=32`
  branches; inside a NOINLINE helper the divergence pass cannot prove them
  uniform (callee args are not taint-tracked) and instruments them. If the
  shift's side of 32 is a static contract (it is for every GPT-2 requant
  stage), specialize: `k in [33,63]` needs only the high word
  (`mulh` + add + `sra`, ~4 ops — the low word can neither carry into nor
  contribute a kept bit); `k in [1,31]` is a branch-free two-word funnel
  (~9 ops). See `mmf_mul_sra_round_hi/_lo` and the host-asserted per-mode
  ranges in `tests/matmul_shared_cc/matmul_fused_params.h`.

### 5. Flatten nested work spaces into ONE wave loop

When a kernel already sweeps one index over warps in uniform waves
(`num_waves = ceil(n_item / num_warps)`; warp `w` in wave `v` owns
`item = v*num_warps + w`, guarded `active = item < n_item`) and a second,
outer index appears — a batch, a stream, a head group — the obvious move is to
wrap the existing wave loop in an outer `for`. **Do not.** That preserves the
inner loop's tail-wave waste once per outer iteration. Instead FLATTEN: make the
unit of work the *pair*, sweep `n_inner * n_outer` units over the same wave rule,
and decompose

```c
const uint32_t unit  = wave * nw + warp;      /* warp-uniform            */
const int      active = unit < n_inner * n_outer;
const uint32_t outer = unit / N_INNER;        /* N_INNER compile-time    */
const uint32_t inner = unit - outer * N_INNER;
```

`attention_decode_kernel.c`'s `AD_BATCHED` build is the worked example: 12 heads
over 8 warps is 2 waves at 75% occupancy, so a nested stream loop at B=16 runs 32
waves, 16 of them three-quarters idle; flattening the same work into 192 units
runs **24 fully packed waves**. The packing win compounds with whatever the outer
index was going to buy (there, the removal of B−1 launch serializations).

Three properties to preserve, all of which the flattened form keeps for free:

- **Barrier discipline.** `num_waves` stays warp-uniform, so every warp still
  executes the same barrier count; inactive units still store the reduction
  seeds and cross every barrier. This is the deadlock-safety property — do not
  let the flattening tempt you into skipping a wave for idle warps.
- **Uniformity.** `unit` is `warp_id` plus a uniform bound, so `outer`/`inner`
  and the guard stay warp-uniform and the divergence pass prunes the guard.
  Beware the one taint edge: if `n_outer` arrives as a params-block **load**
  (the usual way to keep one ELF serving every batch size), the pass taints the
  loop bound — loads are unconditionally lane-varying taint sources regardless
  of how uniform the address looks — and instruments the wave loop's zero-trip
  guard and back-edge. That cost is exactly 2 SETRPC/JOIN spans in the driver
  function and **zero** runtime divergence; check the `.div.s` and the
  `divergent_branches` counter rather than assuming either way.
- **Out-of-range decompositions are fine.** An inactive unit can decompose to an
  `outer` beyond `n_outer`; its derived base addresses are meaningless but never
  dereferenced, because every load and store already sits inside the `active`
  guard. Say so in a comment — it is the first thing a reader will question.

Codegen note: gcc does **not** necessarily strength-reduce `unit / N_INNER` to a
multiply-high even with a compile-time divisor — on RV32IM it happily emits a
`divu`/`remu` pair. That is once per wave on the warp-uniform path, negligible
against a wave that spends thousands of cycles in its phase helpers, but it is
worth reading out of the `.s` rather than assuming.

### 6. Runtime row counts: pack the loop bound into a spare arg

A kernel whose only shape variation is a **row/token count** should take that
count at LAUNCH, not from a `DEFINES` rebuild. Baking it in multiplies ELFs
without changing a single instruction's shape: the GPT-2 elementwise stages once
shipped 26 variant ELFs whose sole difference was `LN_TOKENS` / `RQ_ROWS` /
`RA_ROWS` (prefill 64, decode 1, batched decode B in {2,4,8,16}, times two
widths, times PLAIN/GELU).

The idiom (`project-plans/firmly-braiding-finch.md` Phase 1, following
`matmul_shared`'s `MM_FUSE` arg3 precedent):

- If the kernel has a **spare argument**, pass the count there —
  `requant_epilog` takes `rows` in `arg5`.
- If all six are spoken for, **pack it into the high half of a shift word**.
  Requant/rescale shifts are `<= 63`, so the upper 16 bits are free:
  `layernorm_full` sends `s | (rows << LN_ROWS_LSB)` in `arg4`,
  `resid_add16` sends `s16 | (rows << RA_ROWS_LSB)` in `arg5`. The packing
  constants live in the kernel's shared params header (which the host includes
  too) and the host-side pack + range check lives once in
  `tests/common/elementwise_row_args.h`.

Two properties make this free rather than a divergence hazard:

- **`a0`-`a5` are seeded warp-uniform** (crt0), so both unpacked fields are
  uniform. The fixed-wave guard `row < rows` still derives from `warp_id` plus a
  uniform bound, so the divergence pass prunes it — no new SETRPC/JOIN span, and
  the `divergent_branches` counter stays 0. This is the crucial difference from
  loading the count out of a params block, which is an unconditional taint source
  (see the note in lever 5).
- **The barrier count stays uniform.** `num_waves = ceil(rows / num_warps)` is
  warp-uniform whether `rows` is a literal or an argument, so a reduction kernel
  keeps its deadlock-safety property at every row count.

Do NOT make a count runtime when it changes the *shape* of the code — a
compile-time mode (`REQUANT_EPILOG_GELU`, `MM_FUSE`) or a per-lane chunk count
that must unroll is a legitimate `DEFINES` variant. Only counts that appear
solely as a loop bound and a guard qualify.

### 7. When SMEM is the dimension's ceiling, evict the per-warp row to DRAM

A per-warp scratch row sized by a problem dimension turns the 32 KB scratchpad
into a hard cap on that dimension. `attention_decode` had two such rows — the
int32 score row and the int32 P row, `T_MAX` words each per warp — and they, not
any ISA limit, were the reason decode was pinned to 96 cached positions.

The fix (`project-plans/firmly-braiding-finch.md` P5) is to move exactly those
rows to a DRAM scratch region addressed by params words (`base + warp_id *
row_stride`, with a companion `p_base`), keep in SMEM only what SMEM is *for* —
the **cross-lane** reduction row, 32 words per warp, whose size is
dimension-independent — and let the host size and place the region
(`gpt2_ad_scratch_base` / `gpt2_ad_row_stride`, 64 KB even at T = 1024). Two
conditions make it cheap and safe:

- **Per-warp, not cross-warp.** Every read of an evicted row is by the warp that
  wrote it, so the ordering is program order inside one warp and the eviction
  needs **no new barrier**. If a row were read across warps you would be adding a
  barrier plus L1 coherence reasoning, and the trade would likely stop paying.
- **The row is small and hot.** `4 * t_cur` bytes per warp, walked twice, lands in
  L1: measured +0.78% cycles on the unit bench at the old ceiling and +0.06% on
  the real batch-1 decode step — against a 10.7x lift in the reachable dimension.

Pair it with runtime STRIDES for the same reason: any address term that depends
on the lifted dimension (here a head's tile run inside the KV block) becomes a
params word too. Params words are a taint source for the divergence pass, so keep
them in ADDRESS arithmetic only — derive loop bounds from `a0`-`a5` instead
(`chunks = ceil(t_cur/32)` from `arg5`), and the span count does not move.

### 8. Put the WIDE dimension on the output's column axis, and mirror the operand if you must

This is the idiom behind `attention_decode`'s `AD_TENSOR` arm
(`project-plans/firmly-braiding-finch.md` § "P6 revision"), and it is the one
that decides whether tensorizing a **GEMV-shaped** kernel wins or loses.

`TMMA` computes `C[i][j] += A[i][k] * B[k][j]`, and `TMEMRD(row)` delivers
**column `c` to lane `c`**. Those two facts together mean the output's COLUMN
axis is also its readback-parallelism axis. When you tensorize an operation
whose natural M is 1 — a single query row against a cached matrix — you get to
choose which logical axis lands in `j`, and the choice is worth ~8x:

| form | output | useful lanes per `TMEMRD` | softmax cost/unit |
|---|---|---|---|
| `Sᵀ = K·qᵀ` | `C[t][0]` | **1** (lane 0) | ~4,000 instr |
| `S  = q·Kᵀ` | `C[0][t]` | **32** | ~505 instr |

Both do the same 24 `TMMA`. The first serializes the whole softmax onto lane 0
and is a **net loss** against the scalar arm; the second keeps exactly the
scalar arm's strided-chunk shape (lane `L` owns `t = 32g + L`), reduction trees
and all, and wins ~6x on instructions. Pick the form whose output columns carry
the dimension you have 32 of.

The catch is that the winning form usually wants the **transposed** operand
(`B = Kᵀ[d][t]`), `TMMA` has no transpose mode, and an on-device per-unit
transpose costs more than the win (contrast the `attention_head` Kᵀ staging
above: that one is ~2% because it transposes ONE 64x64 block for a whole
64-row tile, not one block per output row). When the operand comes from a
long-lived structure you control — a KV cache, a persistent activation buffer —
**mirror it at write time instead**: store both orientations, pay the space,
and let the writer (which is usually already scattering bytes) absorb it. Be
honest about where that cost lands: in this harness both cache writers are
host-side, so the mirror is free *in simulation* and is NOT free in hardware.

Two rules make a mirror cheap to consume:

- **Keep the tile ORDERING identical to the original** and transpose only the
  intra-tile element mapping. `[t_tile][d_tile][16d][16t]` keeps a t-tile range
  a contiguous run of 256-B tiles — one `CPASYNC` of `{L = 256, S = 256}` rows,
  no line amplification — while `[d_tile][t_tile][...]` would have forced a
  strided descriptor and, worse, broken the swizzle-key match below. (One row
  per tile rather than one flat row over the run: a row may not span more than
  `copy_engine_max_inflight` cache lines, and the two forms copy identical
  bytes.)
- **Match the §2.2 tile key.** A copy-engine `LINEAR` copy of an
  already-swizzled cache lands bytes verbatim, and `TMMA` re-derives each tile's
  key from its SMEM address — so destination tile slot `i` must carry the same
  key as source tile slot `i`. Staging whole EVEN-`t_tile` pairs makes the source
  key `((2g+j)*d_tiles + dt) & 7 == (j*d_tiles + dt) & 7`, which the destination
  matches iff the slot is **2048-B aligned**. Get this wrong and you get silent
  garbage, not a fault.

Finally, budget the M-padding in **SMEM and TMEM, not just the array**. A
16-row A-tile with one live row wastes 15/16 of an operand tile too. The fix that
made the arm fit 8 warps was structural: ONE reusable 16-row TMEM accumulator
per warp re-zeroed per column group (flat 48 rows/warp at any depth), and TWO
passes over the reduced dimension with the intermediate parked in the §7 DRAM
scratch, so only the live group's operand tiles are resident (flat 3,712 B/warp,
independent of `t_cur`). The naive "all groups resident" form does not fit 8
warps at any useful depth.

### Current measurements (DRAMSim3 DDR3-800, 8 warps)

Measured after the cooperative-K-strip redesign of both matmul kernels, the
register-discipline pass on the C port described above, and the
spill-interleave pass (which coalesces the residual per-super-tile spills):

| Shape | Cycles (asm) | Cycles (C) | Delta | C MACs/cyc |
|-------|--------------|------------|-------|------------|
| 128x128x128 (default) | 20314 | 26585 | +31% | 78.9 |
| 128x768x768 (prefill-shaped) | 554482 | 567900 | **+2.4%** | 132.9 |

(Before the spill-interleave pass these were 124291 / +512% and 792475 / +43%
respectively; the pass closes nearly the entire residual gap.) matmul_shared
was the register-pressure ceiling: the assembly spills nothing by hand, and the
C port's residual gap was a handful of per-super-tile stack accesses around the
two cold helper calls, each formerly a 32-line scattered access. With the
spill-interleave pass those uniform spills coalesce to a single 128-byte line
(`unique_lines_histogram[31]` drops from ~332 to 0 at the default shape), so the
prefill shape now sits within ~2.4% of the hand-written assembly. Also note
IMEM: the eight
per-warp switch arms put the C port at ~6.7 KB of the 32 KB instruction
memory — inlining the remaining cold helpers into the arms would fit the image
now, but with spills coalesced this is no longer the dominant residual cost. Both ports
are correct on every shape and warp count tested (`--num-warps` 1..8,
including non-power-
of-two).

## Build integration

`add_gpu_kernel(<target> SOURCES <files…> [CXX] [OPT <-O1|-O2|…>] [OUTPUT <path>])`

- Default language **C** (`-std=gnu11`); `CXX` selects header-only C++17
  (`-std=gnu++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics`; no stdlib,
  heap, RTTI, exceptions, or global constructors).
- Default `OPT` is `-O2`; pass `-O1` for register-bound kernels (above).
- `INCLUDES <dirs…>` adds extra `-I` directories to the kernel compile, one
  per listed directory — for a per-bench shared-constants header that must
  resolve identically for the kernel and its C++ harness (`tests/mlp_forward_cc/CMakeLists.txt`
  passes its own directory so `mlp_forward_kernel.c` and `mlp_forward_cc_bench.cpp`
  both `#include "mlp_forward_params.h"` unmodified).
- `DEFINES <macro=value…>` adds `-D` flags, for variant ELFs that need a
  different code SHAPE from one source (`REQUANT_EPILOG_GELU`, the `MM_*`
  matmul execution shapes, the synthetic-width `LN_DMODEL`/`RA_COLS` dims).
  Do NOT use it for a plain row/loop COUNT — pass that at launch instead (see
  "Runtime row counts" above).
- The compile step scans the kernel's `#include`s (`IMPLICIT_DEPENDS`), so a
  change to a shared params header — or to a body a thin wrapper source
  `#include`s, e.g. `requant_epilog_gelu_kernel.c` — re-triggers the build.
  Without that, a header-only edit leaves a STALE ELF and the bench silently
  runs the previous kernel.
- All kernels build with `-march=rv32im_zicsr -mabi=ilp32 -ffreestanding
  -nostdlib -nostartfiles -fno-builtin -ffunction-sections -Wl,--gc-sections
  -fno-jump-tables -fno-optimize-sibling-calls`. `-fno-jump-tables` backs
  contract item (a). `-fno-optimize-sibling-calls` keeps every function's
  control-flow graph self-contained by forbidding tail-call-optimized
  cross-function edges, which the pass's per-function CFG/IPDOM analysis
  cannot see through — the same underlying concern as item (c)'s call-nesting
  caveat, one level up (a tail call vs. an ordinary out-of-line call).
- Every source file passes through the divergence instrumentation pass
  (compile to `.s`, `tools/divergence_pass.py`, then assemble/link) between
  compilation and assembly, so a `python3` interpreter is as much a build
  prerequisite as the RISC-V cross-compiler; `add_gpu_kernel()` skips
  gracefully (no-op) if either is missing, exactly like the assembly kernels.

The default compiler is `riscv64-unknown-elf-gcc` (already a project dependency).
clang can target the same ISA (`--target=riscv32-unknown-elf -march=rv32im_zicsr
-mabi=ilp32`) but is not required.

## Limitations / out of scope

- Intra-warp divergence works for ordinary control flow, but the residual
  contract above still applies: indirect jumps/function pointers/computed
  `goto` must be warp-uniform, `TMMA`/`TMEMLD`/`TMEMZ`/`TMEMBASE`/`TWAIT`/`BARRIER`/exit
  require the full warp, out-of-line calls inside divergent regions should
  stay `always_inline`, and both stack-nesting depth (32 default) and
  per-region span (±4094 B) have build-time limits enforced by
  `tools/divergence_pass.py`.
- TMEM rows and shared-memory offsets must be compile-time constants (a
  12-bit-immediate-field constraint of the ISA encoding); no C `for` loop over
  a TMEM row offset (manually unroll instead — see "The tensor core" above).
- Register-heavy kernels spill, and spills are costly (per-lane stacks); the
  frontend does not change the C ABI.
- C++ is header-only and freestanding (no stdlib, heap, exceptions, RTTI, or
  global constructors).
