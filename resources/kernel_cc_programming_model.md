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
the custom instructions (VDOT8, shared-memory load/store, BARRIER, …). For a
typical kernel this matches hand-written assembly (the gemv port is at parity —
slightly *faster* than the assembly on the realistic DRAM backend).

> **Two hardware truths that differ from real CUDA — read these first.**
> 1. **No intra-warp divergence.** All 32 lanes of a warp execute the *same*
>    instruction every cycle. `lane_id` may feed addresses and data freely, but
>    **control flow (if/for/while conditions) must be warp-uniform.** A
>    lane-varying branch is undefined behavior. Use `gpu_select()` for a
>    lane-varying *value* without diverging.
> 2. **Separate accumulator file.** `VDOT8`/`MOV_*`/`SHLDA`/`SHSTA` target a
>    per-lane file of 16 INT32 accumulators (`acc0..acc15`), distinct from the
>    GPRs and reachable only through the intrinsics. The accumulator index is a
>    **compile-time literal** 0..15 (it is encoded as a register token).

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
| `kernel_cc/include/gpu.h` | Intrinsics header (identity CSRs, CUDA aliases, accumulator/shared-mem/TLOOKUP/barrier intrinsics, `gpu_select`, INT8 pack/unpack, global load/store). |
| `kernel_cc/runtime/crt0.S` | The real `_start`: captures ARG0..ARG5 from x1..x6, sets a per-lane stack, zeroes `.bss`, calls `kernel_main`, ECALLs. |
| `kernel_cc/runtime/gpu_kernel.ld.in` | Linker-script template; `@IMEM_BYTES@` is substituted by CMake from `GPU_INSTR_MEM_BYTES`. |
| `kernel_cc/cmake/AddGpuKernel.cmake` | `add_gpu_kernel()` — compiles C/C++ → ELF with the runtime and the configured linker script. |
| `kernel_cc/examples/gemv_kernel.c` | Worked port of `tests/gemv/gemv_kernel.S` (clean-parity example). |
| `kernel_cc/examples/matmul_shared_kernel.c` | Worked port of `tests/matmul_shared/matmul_shared_kernel.S` (register-bound example). |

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

### Accumulator file

The index is a compile-time literal (or a macro/`enum` expanding to one):

```c
gpu_acc_zero(0);                 // acc[0] = 0
vdot8(0, a, b);                  // acc[0] += dot8(a,b)  (4 signed INT8 MACs)
gpu_g2a(3, x);                   // acc[3] = x
uint32_t s = gpu_a2g(0);         // read acc[0] into a GPR
```

**Ordering.** Each accumulator op is `volatile` so the compiler keeps these
statements in program order relative to one another — program order *is*
accumulate order — but they carry **no `"memory"` clobber** (the accumulator
file is neither global nor shared memory, and a clobber would needlessly block
load scheduling in hot loops). Independent accumulators (`acc0` vs `acc1`) stay
in source order while the hardware scoreboard overlaps their execution to hide
the 3-cycle accumulate latency. This decision was validated correct under
`-O1`/`-O2` by the 8-accumulator matmul_shared port.

### Shared memory and barriers

Per-SM scratchpad (32 banks; `bank = (byte_addr>>2)&31`). Base is a GPR, offset
is a **compile-time-constant** immediate (in bytes). These carry a `"memory"`
clobber so they order against each other and across `__syncthreads()`.

```c
gpu_shst(value, base, 0);        // shmem[(base+0)>>2] = value
__syncthreads();                 // all-warp BARRIER: pre-barrier stores visible to post-barrier loads
uint32_t w = gpu_shld(base, 128);// gpr <- shmem[(base+128)>>2]
gpu_shlda(2, base, 0);           // acc[2] <- shmem[...]   (accumulator variant)
gpu_shsta(2, base, 0);           // shmem[...] <- acc[2]
```

### Other intrinsics

`gpu_tlookup(base, imm)` (nonlinear-function table read), `gpu_select`,
`gpu_pack_i8x4`/`gpu_unpack_i8`, `gpu_load_u32`/`gpu_store_u32` (global memory,
emitted as real `lw`/`sw` through the cache/timing path), `kernel_exit()`
(ECALL), `gpu_panic()` (EBREAK).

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

### 1. Hide latency: loads ahead, independent accumulators

The SM issues in program order per warp, so a `VDOT8` that reads a just-issued
load stalls the warp until the load completes, blocking the next iteration's
loads behind it. Two idioms fix this (both shown in `gemv_kernel.c`):

- **Issue loads ahead of their consumers** — software-pipeline, or unroll and
  issue all the iteration's loads before the compute that reads them.
- **Use multiple independent accumulators** — `acc0`, `acc1`, … form independent
  VDOT8 chains, so the scoreboard overlaps them and neither stalls on the
  other's 3-cycle latency.

The gemv port uses two accumulators unrolled by 2 and lands at parity (fixed
backend +4.6% at 8 warps; **DRAM backend −0.5%, i.e. slightly faster than the
hand-written assembly**).

### 2. Minimize register pressure — spills are 32× costly

A compiler spill writes `sw reg, off(sp)`. Because each lane has its own stack
1 KB away, one *uniform* spill scatters across **32 distinct cache lines**, so a
spill costs roughly **32× a recompute**. Consequences:

- **Recompute, don't carry.** Unlike a normal CPU port, prefer recomputing an
  address with a `mul` inside a loop over carrying a running pointer across a
  long loop, when carrying would push the live set into spills. (Carrying running
  pointers to "save multiplies" is a classic pessimization here.)
- **Keep the hot loop's live set small.** Accumulators live in the accumulator
  file (free of GPR pressure); keep GPR-resident state minimal.
- **`-O1` can beat `-O2` for register-bound kernels.** `-O2`'s loop-invariant
  motion hoists address bases into long-lived registers that then spill; `-O1`
  hoists less. Pass `OPT -O1` to `add_gpu_kernel`. The matmul_shared port is
  register-bound (8 accumulator tiles + many staging bases) and uses `-O1`:
  **+41.7% on the fixed backend, +10.8% on the realistic DRAM backend** vs the
  assembly — versus +112% at `-O2`. Compute-bound kernels (e.g. gemv) keep the
  default `-O2`.

### Parity results (256-wide, 8 warps)

| Kernel | OPT | Fixed-latency vs asm | DRAM (DDR3-800) vs asm | Correct |
|--------|-----|----------------------|------------------------|---------|
| gemv | `-O2` | +4.6% | **−0.5%** (faster) | ✓ |
| matmul_shared | `-O1` | +41.7% | +10.8% | ✓ |

matmul_shared is the register-pressure ceiling: a kernel hand-tuned to use all 32
RV32 registers with zero spills, which the C ABI cannot fully match. It still
validates the accumulator-ordering and shared-memory/barrier semantics and is
correct on every shape tested.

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
- Accumulator indices and shared-memory offsets must be compile-time constants
  (a register-token / immediate-field constraint of the ISA encoding).
- Register-heavy kernels spill, and spills are costly (per-lane stacks); the
  frontend does not change the C ABI.
- C++ is header-only and freestanding (no stdlib, heap, exceptions, RTTI, or
  global constructors).
