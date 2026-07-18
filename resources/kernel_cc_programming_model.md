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
> 1. **No intra-warp divergence.** All 32 lanes of a warp execute the *same*
>    instruction every cycle. `lane_id` may feed addresses and data freely, but
>    **control flow (if/for/while conditions) must be warp-uniform.** A
>    lane-varying branch is undefined behavior. Use `gpu_select()` for a
>    lane-varying *value* without diverging. Exception: branching once on
>    `gpu_warp_id()` is allowed (inter-warp divergence) — see the TMEM-row
>    pattern below.
> 2. **Weight-stationary tensor core, not a per-lane accumulator file.** A 16x16
>    systolic array computes 16x16x16 INT8xINT8->INT32 tile matmuls directly out
>    of the shared-memory scratchpad, accumulating into a dedicated SM-global
>    Tensor Memory (TMEM) — not the GPRs, not per-lane. `gpu_tmma_lo`/
>    `gpu_tmma_hi` enqueue one tile-matmul each; `gpu_tmemrd` reads a full TMEM
>    row out to all 32 GPRF lanes; `gpu_tmemz` zeros a row.
> 3. **TMMA is async and multi-outstanding; TMEM rows are compile-time
>    literals.** Issuing a TMMA only enqueues it — completion is asynchronous.
>    `gpu_tmemrd` auto-interlocks on its own warp's outstanding-tensor counter
>    (no explicit wait needed before reading back your own writes), but
>    **restaging** an SMEM tile a still-outstanding TMMA might be reading needs
>    an explicit `gpu_twait()`. The TMEM `row` argument is encoded as a 12-bit
>    immediate — it must be a real compile-time constant, not a runtime
>    variable, and per-warp output rows are selected by branching once on
>    `gpu_warp_id()` into literal-baked cases, not by computing the row. See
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
| `kernel_cc/include/gpu.h` | Intrinsics header (identity CSRs, CUDA aliases, tensor-core/shared-mem/TLOOKUP/barrier intrinsics, `gpu_select`, INT8 pack/unpack, global load/store). |
| `kernel_cc/runtime/crt0.S` | The real `_start`: captures ARG0..ARG5 from x1..x6, sets a per-lane stack, zeroes `.bss`, calls `kernel_main`, ECALLs. |
| `kernel_cc/runtime/gpu_kernel.ld.in` | Linker-script template; `@IMEM_BYTES@` is substituted by CMake from `GPU_INSTR_MEM_BYTES`. |
| `kernel_cc/cmake/AddGpuKernel.cmake` | `add_gpu_kernel()` — compiles C/C++ → ELF with the runtime and the configured linker script. |
| `kernel_cc/examples/gemv_kernel.c` | Worked port of `tests/gemv/gemv_kernel.S` (tensor-core GEMV; N=1 against the 16-row tile, an accepted v1 inefficiency). |
| `kernel_cc/examples/matmul_shared_kernel.c` | Worked port of `tests/matmul_shared/matmul_shared_kernel.S` (tensor-core matmul, register-bound example). |

## Programming model

### SIMT identity

Read-only CSRs, with CUDA-flavored aliases (the `.y`/`.z` components are 0/1 and
optimize away). `blockDim.x` is the fixed 32-lane warp width; `gridDim.x` is the
resident-warp count.

| Native | CUDA alias | Meaning |
|--------|-----------|---------|
| `gpu_lane_id()` | `threadIdx.x` | lane index in warp, 0..31 |
| `gpu_warp_id()` | `blockIdx.x` | warp index in SM |
| `gpu_num_warps()` | `gridDim.x` | resident warp count |
| — | `blockDim.x` | 32 (constant) |
| `gpu_global_thread_id()` | — | `warp_id*32 + lane_id` |

### The uniformity contract (no divergence)

Every `if`/`for`/`while` condition must evaluate identically for all 32 lanes of
a warp. Safe: bounds derived from kernel args, `warp_id`, `num_warps`. Unsafe: a
branch whose condition depends on `lane_id` (or on per-lane loaded data) such
that lanes disagree — that is undefined behavior on this hardware (there is no
per-lane mask or PC). `lane_id` belongs in **address and data** computation only.
To choose a per-lane *value* without branching, use the branchless
`gpu_select(cond, a, b)`, which lowers to arithmetic.

### The tensor core

A weight-stationary 16x16 systolic array computes 16x16x16 INT8xINT8->INT32
tile matmuls directly out of shared memory, accumulating into TMEM (a
dedicated SM-global memory, distinct from the GPRs and from shared memory).
`row` is a compile-time literal 0..4095 in every call below (encoded as a
12-bit immediate — see "TMEM rows are compile-time literals" further down).

```c
gpu_tmemz(0);                        // tmem[0][*] = 0            (overwrite, full row)
gpu_tmma_lo(a_smem, b_smem, 0);      // tmem[0+i][0..15]  += A[i][k]*B[k][j]  (enqueue, async)
gpu_tmma_hi(a_smem, b_smem2, 0);     // tmem[0+i][16..31] += A[i][k]*B2[k][j] (enqueue, async)
gpu_twait();                         // stall until this warp's outstanding TMMAs are all done
uint32_t row0 = gpu_tmemrd(0);       // lane c <- tmem[0][c]; auto-interlocked, no twait needed
gpu_tmemld(smem_addr, 8);            // tmem[8][*] <- 32-word SMEM burst at smem_addr (overwrite)
```

`a_smem`/`b_smem` are SMEM byte bases (GPRs, read from lane 0 only — every
tensor op is warp-uniform); `gpu_tmma_lo`/`gpu_tmma_hi` read A row-major at
`a_smem` and B row-major at `b_smem`, both 16x16 INT8 tiles staged via
`gpu_shst` beforehand.

**Async, and the SMEM restage hazard.** `gpu_tmma_lo`/`hi`/`gpu_tmemz`/
`gpu_tmemld` only enqueue into the tensor orchestrator's FIFO; completion is
asynchronous and a warp may have several outstanding at once. `gpu_tmemrd`
auto-interlocks on its own warp's outstanding-tensor counter, so no explicit
wait is needed before reading back your own writes. But **restaging** an SMEM
tile a still-outstanding TMMA might still be streaming from needs an explicit
`gpu_twait()` first — the standard idiom is: issue the LO/HI pair, then
`gpu_twait()` at the *top* of the next iteration, immediately before that
iteration's restaging `gpu_shst`s (see `gemv_kernel.c`'s and
`matmul_shared_kernel.c`'s inner loops).

**TMEM rows are compile-time literals — the per-warp dispatch pattern.**
`row` is encoded directly into the instruction's 12-bit immediate field, so it
cannot be computed from `gpu_warp_id()` at runtime. `gpu.h`'s tensor
intrinsics are `always_inline` functions taking `row` through a GCC `"i"`
(immediate) constraint: as long as the call site passes a real constant
expression and the translation unit is optimized (`-O1` or higher — the
default `kernel_cc` `OPT` is `-O2`), the constant folds through the forced
inline and the constraint is satisfied at compile time; a non-constant
argument fails to compile ("impossible constraint"), not a silent runtime bug.
Because per-warp output regions need distinct TMEM rows, the standard pattern
branches ONCE on `warp_id` into `num_warps` otherwise-identical code blocks,
each invoking an `always_inline` helper with a literal `row` baked per case
(inter-warp divergence — different warps taking different `switch` cases — is
allowed; only intra-warp control flow must stay uniform):

```c
GPU_INLINE void kernel_body(uint32_t a, uint32_t b, int row) {
    gpu_tmemz(row);
    gpu_tmma_lo(a, b, row);
    /* ... */
}
switch (gpu_warp_id()) {
    case 0: kernel_body(a, b, 0);  break;
    case 1: kernel_body(a, b, 16); break;
    /* ... */
}
```

**No C `for` loop over the row offset.** A loop such as
`for (int r = 0; r < 16; ++r) gpu_tmemz(row + r);` requires the compiler to
*fully unroll the loop* before the `"i"` constraint can be checked, which is
not guaranteed at any optimization level and reliably fails to compile in
practice. Manually unroll instead — a flat sequence of `row+<literal>`
expressions is an ordinary compile-time constant once `row` itself is inlined
to a literal, with no unrolling required (see `MM_TMEMZ_ALL16`/
`MM_EPILOG_ALL16` in `matmul_shared_kernel.c` for the pattern).

**LO/HI super-tile pairing.** A lone 16x16 tile's `gpu_tmemrd` would leave
lanes 16-31 with another tile's data (no lane masking, no divergence). Compute
output in 16-row x 32-column super-tiles instead: two N-adjacent 16x16 B tiles
accumulated into the LO and HI halves of the SAME 16 TMEM rows via
`gpu_tmma_lo` then `gpu_tmma_hi`. One `gpu_tmemrd(row)` per super-tile row
then yields a full 32-wide output row — one coalesced 32-lane store.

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

### Other intrinsics

`gpu_tlookup(base, imm)` (nonlinear-function table read), `gpu_select`,
`gpu_pack_i8x4`/`gpu_unpack_i8`, `gpu_load_u32`/`gpu_store_u32` (global memory,
emitted as real `lw`/`sw` through the cache/timing path), `kernel_exit()`
(ECALL), `gpu_panic()` (EBREAK).

### Intrinsic reference

| Intrinsic | Semantics | `row`/`imm` literal? |
|-----------|-----------|----------------------|
| `gpu_tmma_lo(a_smem, b_smem, row)` | `tmem[row+i][0..15] += A[i][k]*B[k][j]`; enqueue, async | yes |
| `gpu_tmma_hi(a_smem, b_smem, row)` | same, columns 16..31 | yes |
| `gpu_tmemrd(row)` | `lane c <- tmem[row][c]`; auto-interlocked, ordinary GPRF writeback | yes |
| `gpu_tmemz(row)` | `tmem[row][*] <- 0`; enqueue, async | yes |
| `gpu_tmemld(addr, row)` | `tmem[row][c] <- smem_word(addr+4c)`; enqueue, async | yes |
| `gpu_twait()` | stall until this warp's outstanding-tensor counter is 0 | — |
| `gpu_shld(base, imm)` / `gpu_shst(val, base, imm)` | shared-memory load/store | `imm` yes |
| `__syncthreads()` / `gpu_barrier()` | all-resident-warp barrier | — |
| `gpu_tlookup(base, imm)` | nonlinear-function table read | `imm` yes |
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
DMEM [0x03F00000, 0x03FC0000)  .rodata/.data/.bss        (kernel constants + globals, 768 KB)
DMEM [0x03FC0000, 0x04000000)  per-lane stacks           (8 warps * 32 lanes * 1 KB = 256 KB)
```

- **`.text` only in IMEM.** Any `.rodata` the compiler emits is read by `lw`, so
  it must live in data memory — the linker places it high in DMEM, never in the
  low instruction window (a low `.rodata` would be unreadable by loads).
- **`.text` budget.** Only code occupies the 8 KB instruction BRAM; both example
  kernels are far under the 2048-instruction limit. The cap is a single
  build-time value, `GPU_INSTR_MEM_BYTES` (CMake cache var → both the linker
  `@IMEM_BYTES@` and `SimConfig::instruction_mem_size_bytes`); raise it only if a
  kernel overflows (the linker errors rather than silently overrunning), and note
  it costs target-FPGA BRAM and is an architectural change (update the spec).
- **Per-lane stack.** Global memory is shared across all 32 lanes, so `crt0`
  gives each (warp,lane) its own 1 KB stack slice (`sp = __stack_top −
  flat_lane*1024`). This is why spills are *correct* — but also why they are
  *expensive* (see below).

## Performance guidance

These two levers determine whether a C kernel matches hand-written assembly.

### 1. Keep the tensor core fed: restage ahead, TWAIT only where required

`gpu_tmma_lo`/`gpu_tmma_hi` are async and multi-outstanding, so the SM does not
stall on them the way it stalls on a dependent load — the risk is instead
**over-synchronizing**: calling `gpu_twait()` more often than the SMEM restage
hazard requires serializes the tensor core behind its own drain and gives up
the back-to-back-tile throughput the array is built for. Follow the pattern in
"The tensor core" above exactly: `gpu_twait()` once, at the top of each k-tile
iteration, immediately before that iteration's restaging `gpu_shst`s — never
inside the epilog (`gpu_tmemrd` auto-interlocks on its own) and never more than
once per iteration.

### 2. Minimize register pressure — spills are 32× costly

A compiler spill writes `sw reg, off(sp)`. Because each lane has its own stack
1 KB away, one *uniform* spill scatters across **32 distinct cache lines**, so a
spill costs roughly **32× a recompute**. Consequences:

- **Recompute, don't carry.** Unlike a normal CPU port, prefer recomputing an
  address with a `mul` inside a loop over carrying a running pointer across a
  long loop, when carrying would push the live set into spills. (Carrying running
  pointers to "save multiplies" is a classic pessimization here.)
- **Keep the hot loop's live set small.** TMEM accumulation state lives off the
  GPRs entirely (in TMEM, not GPR-resident); keep the SMEM tile addresses and
  loop indices that *are* GPR-resident minimal.
- **`-O1` can beat `-O2` for register-bound kernels.** `-O2`'s loop-invariant
  motion hoists address bases into long-lived registers that then spill; `-O1`
  hoists less. Pass `OPT -O1` to `add_gpu_kernel`. The matmul_shared port is
  register-bound (many baked per-warp TMEM/SMEM bases plus tile-staging
  scratch) and uses `-O1`. Compute-bound kernels (e.g. gemv) keep the default
  `-O2`.

### Current measurements (fixed-latency backend, default shape, 8 warps)

The tensor-core pivot changed both kernels' designs substantially (per-warp
TMEM/SMEM ownership, LO/HI super-tiles, TWAIT-gated restaging), so the parity
numbers from the pre-pivot VDOT8-based ports no longer apply and have not yet
been re-measured with the same fixed-vs-DRAM-backend rigor. Rough figures from
`--json` on the fixed backend (`--num-warps=8`, default shape):

| Kernel | OPT | Cycles (asm) | Cycles (C) | Delta |
|--------|-----|--------------|------------|-------|
| gemv | `-O2` | 8507 | 8693 | +2.2% |
| matmul_shared | `-O1` | 37865 | 154715 | +308.6% |

matmul_shared is the register-pressure ceiling: eight baked per-warp TMEM/SMEM
literal cases plus per-tile staging scratch, hand-tuned in assembly to spill
nothing, which the C ABI's per-lane-stack spill cost (above) cannot fully
match. Both ports are correct on every shape tested (`--num-warps` 1..8); a
deeper re-tuning pass (splitting the 8-way `switch` into a smaller live set per
case, revisiting `-O1` vs `-O2`) is future work, not blocking correctness.

## Build integration

`add_gpu_kernel(<target> SOURCES <files…> [CXX] [OPT <-O1|-O2|…>] [OUTPUT <path>])`

- Default language **C** (`-std=gnu11`); `CXX` selects header-only C++17
  (`-std=gnu++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics`; no stdlib,
  heap, RTTI, exceptions, or global constructors).
- Default `OPT` is `-O2`; pass `-O1` for register-bound kernels (above).
- All kernels build with `-march=rv32im_zicsr -mabi=ilp32 -ffreestanding
  -nostdlib -nostartfiles -fno-builtin -ffunction-sections -Wl,--gc-sections`.
- Skips gracefully (no-op) if no RISC-V cross-compiler is found, exactly like the
  assembly kernels.

The default compiler is `riscv64-unknown-elf-gcc` (already a project dependency).
clang can target the same ISA (`--target=riscv32-unknown-elf -march=rv32im_zicsr
-mabi=ilp32`) but is not required.

## Limitations / out of scope

- No intra-warp divergence analysis or predication (document and use
  `gpu_select`; this is the programmer's responsibility).
- TMEM rows and shared-memory offsets must be compile-time constants (a
  12-bit-immediate-field constraint of the ISA encoding); no C `for` loop over
  a TMEM row offset (manually unroll instead — see "The tensor core" above).
- Register-heavy kernels spill, and spills are costly (per-lane stacks); the
  frontend does not change the C ABI.
- C++ is header-only and freestanding (no stdlib, heap, exceptions, RTTI, or
  global constructors).
