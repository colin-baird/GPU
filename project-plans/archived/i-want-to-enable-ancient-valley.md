# Plan: CUDA-style C/C++ Kernel Authoring Frontend

## Context

Every compute kernel in this project is hand-written RISC-V assembly (`tests/*/{*_kernel.S}`),
with custom instructions emitted through GNU `.insn` macros. Hand-assembling register-tiled GEMM
inner loops, managing the 16-entry accumulator file by hand, and scheduling around the no-forwarding
scoreboard is slow and error-prone — and it caps how efficiently an agent can author new test kernels.

The goal is to let kernels be written in **basic CUDA-flavored C/C++** so that the **existing
RISC-V compiler** does register allocation, loop scheduling, and instruction selection for the
scalar RV32IM glue, while the author places a handful of intrinsics for the custom instructions
(VDOT8, SHLD/SHST, BARRIER, …). The intended outcome: kernels that read like CUDA, compile to ELF
through the toolchain that already exists, drop into the **unchanged** bench/runner/loader flow,
and run at parity (cycle count within a few %) with the hand-written assembly.

This is a **header + crt0 + linker-script + CMake layer over the existing `riscv64-unknown-elf-gcc`** —
**no compiler/backend modification**. "Looks like CUDA" is a macro/header façade over ordinary C/C++
compiled for RISC-V; it does *not* use clang's CUDA frontend.

### Decisions locked with the user
- **Language:** default **C11**; **optional header-only C++17** (templated tile sizes / `constexpr`
  config; no stdlib, exceptions, RTTI, heap, or global ctors) via an opt-in CMake flag.
- **API style:** **CUDA aliases + honest native names.** Ship `threadIdx.x` / `blockIdx.x` /
  `blockDim.x` (=32) / `gridDim.x` / `__syncthreads()` *and* native `gpu_lane_id()` /
  `gpu_warp_id()` / `vdot8()` …, with the two hardware truths (no intra-warp divergence; separate
  accumulator file) documented loudly.
- **Verification scope:** port **gemv** (simple, single-accumulator gate) **and** **matmul_shared**
  (multi-accumulator tiling + SHLD/SHST + two BARRIERs — the adversarial test of the
  accumulator-ordering and shared-memory clobber decisions under `-O2`).
- **Compiler:** primary = existing `riscv64-unknown-elf-gcc/g++ 13.2.0` (no new dependency;
  `.insn` works via GNU as). clang (`--target=riscv32-unknown-elf -march=rv32im_zicsr -mabi=ilp32`)
  documented as an optional alternative driver, not required.

## Confirmed ground-truth constraints (load-bearing)

- **Separate (Harvard) instruction + data stores.** The ELF loader writes each program segment to
  *either* `model.instruction_memory()` (if `vaddr < instr_mem_end`) *or* `model.memory()` (else), never
  both (`sim/src/elf_loader.cpp:133-152`). Instruction fetch reads the former; `lw`/`sw` read the latter.
  **⇒ only `.text` belongs in instruction BRAM; any `.rodata` the compiler emits is read by load
  instructions, so it MUST live in data memory** (a low-vaddr `.rodata` in instruction BRAM is unreadable
  by `lw` — a correctness trap). The current flat `link.ld` (everything at `. = 0x0`) is unsafe for C.
- **Instruction BRAM = 8 KB is a SOFT, bump-able parameter** — `SimConfig::instruction_mem_size_bytes =
  8192` (`sim/include/gpu_sim/config.h:15`); the user confirmed there is headroom to raise it. It is *not*
  coupled to data placement (see next point), so it can grow without colliding with anything. `.text` for
  gemv (~30 instr) and matmul_shared (~180 instr in asm) is far under even the current 2048-instruction cap.
- **Data memory = 64 MB.** Bench buffers start at `0x00002000` and grow upward
  (`tests/gemv/gemv_bench.cpp:24`, `tests/matmul/matmul_bench.cpp:24`), but are written to `model.memory()`
  **directly, bypassing the loader threshold** — so they do not constrain the instruction/data boundary.
  The kernel's own `.rodata`/`.data`/`.bss`/stack are therefore placed HIGH (top of the 64 MB), fully
  decoupled from both bench buffers and the (movable) IMEM size.
- **Args preload to x1..x6** (`sim/include/gpu_sim/functional/register_file.h:30-41`); x0, x7..x31 = 0.
  The C ABI passes args in `a0..a5 (x10..x15)` and uses `x1=ra`, `x2=sp` → **ABI mismatch crt0 must bridge.**
- **Identity CSRs** `0xC00` warp_id / `0xC01` lane_id / `0xC02` num_warps, read via `csrr` only.
- **Accumulator index is a literal `xN` token** in `.insn` (the number = acc index 0..15), *not* a
  GPR and *not* an `"i"` immediate operand (`tests/gemv/gemv_kernel.S:9-26`).
- **No intra-warp divergence:** all 32 lanes run the same instruction; `lane_id` may feed
  address/data but must not drive lane-varying control flow.

## Recommended architecture

A thin, header-only **SIMT-C runtime** that turns `riscv-gcc` into a kernel compiler via three pieces
glued by one CMake helper:

1. **`crt0.S`** — the real `_start`. Captures the hardware-preloaded args from `x1..x6` *before* any
   C-ABI code clobbers them, derives a **per-(warp,lane) stack pointer** from the identity CSRs (so the
   shared global memory isn't clobbered by 32 lanes sharing one `sp`), zeroes `.bss`, calls
   `kernel_main(arg0..arg5)`, and `ecall`s on return.
2. **`gpu.h`** — `static inline __attribute__((always_inline))` inline-asm wrappers for every custom
   instruction, the identity CSRs with CUDA aliases, INT8 pack/unpack, `__syncthreads()`, branchless
   `gpu_select`, `kernel_exit`/`panic`. The accumulator file is modeled as 16 literal-token pseudo-regs.
3. **`gpu_kernel.ld`** — keeps `.text` in the instruction-BRAM window (with a `MEMORY` length-check so
   code overflow is a **link error**, not a silent miscompile) and relocates `.rodata`/`.data`/`.bss` +
   a reserved top-anchored per-lane stack into a high data-memory region, decoupled from bench buffers.
   The IMEM length is kept in lockstep with `instruction_mem_size_bytes` (see linker section).

A CMake function `add_gpu_kernel()` mirrors the existing `.S → .elf` custom-command pattern (adding
`crt0.S` + C/C++ flags), so a compiled C kernel ELF is consumed by the existing benches/runner
**unchanged**. Correctness never depends on the optimizer eliminating spills — the per-lane stack
guarantees it.

## File / directory layout — new top-level `/kernel_cc/`

A *peer* of `/sim/` and `/runner/`: it is RISC-V *target* code + CMake glue, never linked into
`gpu_sim_lib`, so nesting under `/sim/` would wrongly imply it's part of the host C++17 library.
Per-kernel *artifacts* still live in `/tests/<name>/` next to their bench; only the shared runtime is here.

```
/kernel_cc/
  include/gpu.h                 # intrinsics + identity + CUDA aliases + helpers
  runtime/crt0.S                # real _start: arg capture, per-lane stack, bss zero, call, ecall
  runtime/gpu_kernel.ld.in      # template: .text in IMEM; .rodata/.data/.bss/stack high in DMEM
                                #   (IMEM length substituted from instruction_mem_size_bytes via configure_file)
  cmake/AddGpuKernel.cmake      # add_gpu_kernel() helper
  examples/gemv_kernel.c        # reference C port of tests/gemv/gemv_kernel.S
  examples/matmul_shared_kernel.c  # reference C port (stretch / adversarial)
  README.md                     # short pointer to the /resources reference doc
```

## Phased implementation plan

**Phase 0 — Spike (de-risk; throwaway).** Hand-write a minimal `crt0.S` + `.ld` + a trivial
`kernel_main` (`out[lane_id] = arg3`). Confirm with `riscv64-unknown-elf-gcc -march=rv32im_zicsr
-mabi=ilp32 -nostdlib -nostartfiles -O2 -ffreestanding`: (1) it links; (2) `objdump -h` reports the
`.text` size — and after the gemv/matmul_shared ports, re-check whether the largest stays under the 8 KB
IMEM (decide then whether to bump `instruction_mem_size_bytes`); (3) the runner runs it correctly;
(4) `objdump -d | grep -i call` pulls **no libgcc helper** for the integer ops used; (5) a load from a
`.rodata` constant returns the right value (confirms `.rodata`-in-DMEM placement). Output: go/no-go +
final flag set + measured `.text` size.

**Phase 1 — Runtime core.** Create `kernel_cc/runtime/crt0.S`, `kernel_cc/runtime/gpu_kernel.ld`,
`kernel_cc/include/gpu.h` (details below). Done when a hand-written C kernel using CSR accessors +
one custom intrinsic compiles/links with `.text < 0x2000` and runs.

**Phase 2 — CMake helper.** Create `kernel_cc/cmake/AddGpuKernel.cmake`; `include()` it once from
`/workspace/CMakeLists.txt` after `project()` (there is no `/tests/CMakeLists.txt`). Done when a toy
`add_gpu_kernel()` yields an ELF equivalent to the `.S` outputs.

**Phase 3 — Intrinsics completeness.** Flesh out `gpu.h`: all custom-instruction intrinsics, INT8
pack/unpack, `gpu_select`, CUDA aliases (struct-returning macro form), `kernel_exit`/`panic`. Lock the
accumulator-ordering decision.

**Phase 4 — Verification.** Port `tests/gemv/gemv_kernel.S → kernel_cc/examples/gemv_kernel.c` plus a
`tests/gemv_cc/` bench (near-copy of `gemv_bench.cpp`, ELF macro repointed). Then port `matmul_shared`.
Parity gate below.

**Phase 5 — Documentation.** Create the reference doc and update the registry docs (below).

## crt0 + linker-script design

**Per-lane stack.** Global memory is shared across all 32 lanes, so a single uniform `sp` makes every
lane corrupt the same spill slots. Give each `(warp,lane)` its own slice, sized for `MAX_WARPS` so one
ELF is valid at any `--num-warps`, **top-anchored** at the top of the 64 MB DMEM so it can never collide
with bench buffers growing up from `0x2000`:

```
STACK_TOP      = 0x04000000           # top of 64 MB
STACK_PER_LANE = 0x400                # 1 KB/lane (generous; -O2 + always_inline rarely spills)
region         = [0x03FC0000, 0x04000000)   # 8 warps * 32 lanes * 1 KB = 256 KB
flat_lane      = warp_id*32 + lane_id        # 0..255
sp             = (STACK_TOP - flat_lane*STACK_PER_LANE) & ~15
```

**`crt0.S` (real `_start`):**
```asm
    .option norvc
    .section .text._start, "ax"
    .globl _start
_start:
    mv s2,x1; mv s3,x2; mv s4,x3; mv s5,x4; mv s6,x5; mv s7,x6   # capture args before clobber
    csrr t0,0xC00; csrr t1,0xC01                                  # warp_id, lane_id
    slli t0,t0,5; add t0,t0,t1                                    # flat_lane
    li   t2,0x400; mul t0,t0,t2
    la   sp,__stack_top; sub sp,sp,t0; andi sp,sp,-16            # per-lane sp
    la   t0,__bss_start; la t1,__bss_end                         # zero .bss (warp-uniform addrs)
1:  bgeu t0,t1,2f; sw x0,0(t0); addi t0,t0,4; j 1b
2:  mv a0,s2; mv a1,s3; mv a2,s4; mv a3,s5; mv a4,s6; mv a5,s7   # marshal to C ABI
    call kernel_main
    ecall                                                        # exit (warp inactive)
```
Every branch is warp-uniform; the only per-lane value is `sp` (data, not control flow). `.bss` is zeroed
redundantly by all lanes (idempotent, uniform — cheaper than a 1-lane gate + BARRIER for tiny `.bss`).

**Memory map (decoupled):**
```
IMEM  [0x00000000, @IMEM_BYTES@)       : .text only                 (instruction BRAM)
DMEM  [0x00002000, low MBs)            : bench data buffers          (written directly by benches)
DMEM  [0x03F00000, 0x03FC0000)         : .rodata/.data/.bss   768 KB (kernel constants + globals)
DMEM  [0x03FC0000, 0x04000000)         : per-lane stacks      256 KB (8 warps * 32 lanes * 1 KB)
```
`.rodata`/`.data`/`.bss` and the stack sit far above any bench buffer and far above the (movable) IMEM
threshold, so they always route to data memory and never collide — and IMEM can grow without touching them.

**`gpu_kernel.ld.in` (IMEM length substituted at configure time — single source of truth):**
```ld
ENTRY(_start)
MEMORY {
  IMEM (rx) : ORIGIN = 0x00000000, LENGTH = @IMEM_BYTES@      /* == instruction_mem_size_bytes */
  DMEM (rw) : ORIGIN = 0x03F00000, LENGTH = 0x000C0000        /* 768 KB rodata/data/bss; stack is above */
}
SECTIONS {
  .text 0x0 : { KEEP(*(.text._start)) *(.text .text.*) } > IMEM    /* code only -> instruction BRAM */
  . = 0x03F00000;
  .rodata : { *(.rodata .rodata.*) } > DMEM                        /* read by lw -> MUST be data memory */
  .data   : { *(.data .data.*) } > DMEM
  .bss    : { __bss_start = .; *(.bss .bss.* COMMON); __bss_end = .; } > DMEM
  __stack_top = 0x04000000;
}
```
The `LENGTH = @IMEM_BYTES@` IMEM region makes the linker **error** if `.text` ever exceeds the configured
instruction memory, instead of silently overrunning. `@IMEM_BYTES@` is filled by CMake `configure_file`
from one value that also feeds `SimConfig::instruction_mem_size_bytes`, so the linker and the simulator can
never drift. **To raise the cap, change that one value** (and the spec) — `.text`/`.data`/`.bss` placement
is unaffected because data lives in the high region. Bumping it costs target-FPGA BRAM, so do it
deliberately (Phase 0 measures actual `.text` size first); the simulator side is free.

## Intrinsics header design (`gpu.h`)

All wrappers `static inline __attribute__((always_inline))` so they never emit a call under `-nostdlib`.
`#pragma once`; C and C++ compatible.

**Identity + CUDA aliases (faithful dotted form via struct-returning macro — works in C and C++):**
```c
typedef struct { uint32_t x, y, z; } gpu_dim3;
static inline __attribute__((always_inline)) uint32_t gpu_lane_id(void){
    uint32_t v; __asm__ volatile("csrr %0,0xC01":"=r"(v)); return v; }
static inline __attribute__((always_inline)) uint32_t gpu_warp_id(void){
    uint32_t v; __asm__ volatile("csrr %0,0xC00":"=r"(v)); return v; }
static inline __attribute__((always_inline)) uint32_t gpu_num_warps(void){
    uint32_t v; __asm__ volatile("csrr %0,0xC02":"=r"(v)); return v; }
static inline __attribute__((always_inline)) gpu_dim3 gpu_threadIdx(void){ gpu_dim3 d={gpu_lane_id(),0,0}; return d; }
static inline __attribute__((always_inline)) gpu_dim3 gpu_blockIdx (void){ gpu_dim3 d={gpu_warp_id(),0,0}; return d; }
static inline __attribute__((always_inline)) gpu_dim3 gpu_blockDim (void){ gpu_dim3 d={32,1,1}; return d; }
static inline __attribute__((always_inline)) gpu_dim3 gpu_gridDim  (void){ gpu_dim3 d={gpu_num_warps(),1,1}; return d; }
#define threadIdx gpu_threadIdx()   /* threadIdx.x -> lane_id; unused .y/.z optimized away */
#define blockIdx  gpu_blockIdx()
#define blockDim  gpu_blockDim()
#define gridDim   gpu_gridDim()
```

**Kernel entry** — args arrive as parameters (crt0 marshals x1..x6 → a0..a5):
```c
int kernel_main(uint32_t arg0, uint32_t arg1, uint32_t arg2,
                uint32_t arg3, uint32_t arg4, uint32_t arg5);
```

**Accumulator file (the literal-token problem).** `.insn` needs the index as a literal `xN` token at
assemble time — not a runtime value, not an `"i"` operand. Model the 16 accumulators with per-index
`always_inline` wrappers generated by token pasting, the index baked into the asm template:
```c
#define GPU_DEFINE_VDOT8(N)                                                  \
  static inline __attribute__((always_inline))                              \
  void gpu_vdot8_acc##N(uint32_t a, uint32_t b){                            \
    __asm__ volatile(".insn r 0x0b,0x0,0x00, x" #N ", %0, %1" :: "r"(a),"r"(b)); }
GPU_DEFINE_VDOT8(0) /* ...through... */ GPU_DEFINE_VDOT8(15)
#define vdot8(ACC,A,B)  gpu_vdot8_acc##ACC(A,B)    /* ACC must be a literal 0..15 */
```
Same generator for `gpu_acc_zero(N)`=MOV_G2A accN,x0, `gpu_g2a(N,v)`, `gpu_a2g(N)`=MOV_A2G, `gpu_shlda`,
`gpu_shsta`. `ACC` being a literal is the *same* constraint the `.S` macros already impose — no loss of
expressiveness. `-ffunction-sections -Wl,--gc-sections` drops the unused instantiations from IMEM.

**Accumulator-ordering decision (design crux).** The accumulator file is hidden machine state touched
*only* by these volatile-asm statements. Decision: **`__asm__ volatile` on every accumulator op, with NO
`"memory"` clobber.** The C standard keeps volatile-asm statements in program order relative to one
another, so program order == accumulate order == running-sum semantics; the `MOV_A2G` readout cannot move
before a preceding `VDOT8`. No `"memory"` clobber because these touch neither global nor shared memory,
and one would needlessly block load scheduling in the hot loop — the efficiency we're chasing.
Independent accumulators (acc0 vs acc1) stay in source order (correct) while the hardware scoreboard
overlaps their execution to hide the 3-cycle latency. **matmul_shared is the adversarial test of this.**

**Shared memory / barriers — `volatile` + `"memory"` clobber** (they touch the scratchpad and must order
across BARRIER). Immediate offset must be a macro:
```c
#define gpu_shld(RS1,IMM) ({ uint32_t __rd;                                  \
   __asm__ volatile(".insn i 0x5b,0x2, %0, %1, " #IMM : "=r"(__rd) : "r"(RS1) : "memory"); __rd; })
#define gpu_shst(RS2,RS1,IMM) \
   __asm__ volatile(".insn s 0x7b,0x2, %0, " #IMM "(%1)" :: "r"(RS2),"r"(RS1) : "memory")
static inline __attribute__((always_inline)) void __syncthreads(void){
   __asm__ volatile(".insn i 0x5b,0x0, x0, x0, 0" ::: "memory"); }
```

**Remaining helpers:** `gpu_tlookup(RS1,IMM)` (LUT read-only → no memory clobber), `kernel_exit()`=ECALL
and `panic()`=EBREAK (both `__attribute__((noreturn))`, `volatile`+`"memory"`), `gpu_pack_i8x4` /
`gpu_unpack_i8` (pure C), and branchless **`gpu_select(cond,a,b) = (a & m) | (b & ~m)` with
`m = 0u - (cond!=0)`** — lowers to arithmetic, divergence-safe; the documented way to express a
lane-varying conditional without diverging.

**Global memory** is plain C through `volatile uint32_t*` (forces real `lw`/`sw` down the cache/timing
path; `volatile` prevents the optimizer from caching across the SIMT-shared address space).

## CMake helper (`AddGpuKernel.cmake`)

Mirrors the existing `.S → .elf` custom command, adding crt0 + C/C++ flags, emitting the same ELF
artifact the benches already consume — **bench files change zero lines**.
```cmake
function(add_gpu_kernel ELF_TARGET)
  cmake_parse_arguments(K "CXX" "OUTPUT" "SOURCES" ${ARGN})
  if(NOT RISCV_CC)
    find_program(RISCV_CC NAMES riscv64-unknown-elf-gcc riscv32-unknown-elf-gcc riscv64-elf-gcc)
  endif()
  if(NOT RISCV_CC)
    message(STATUS "Skipping ${ELF_TARGET}: RISC-V cross-compiler not found"); return()
  endif()
  set(KCC ${CMAKE_SOURCE_DIR}/kernel_cc)
  set(FLAGS -march=rv32im_zicsr -mabi=ilp32 -O2 -ffreestanding -nostdlib -nostartfiles
            -fno-builtin -I${KCC}/include -ffunction-sections -fdata-sections -Wl,--gc-sections)
  if(K_CXX) list(APPEND FLAGS -std=c++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics)
  else()    list(APPEND FLAGS -std=c11) endif()
  if(K_OUTPUT) set(ELF ${K_OUTPUT}) else() set(ELF ${CMAKE_CURRENT_BINARY_DIR}/${ELF_TARGET}.elf) endif()
  add_custom_command(OUTPUT ${ELF}
    COMMAND ${RISCV_CC} ${FLAGS} -T ${GPU_KERNEL_LD} -o ${ELF}
            ${KCC}/runtime/crt0.S ${K_SOURCES}
    DEPENDS ${KCC}/runtime/crt0.S ${GPU_KERNEL_LD} ${K_SOURCES} ${KCC}/include/gpu.h VERBATIM)
  add_custom_target(${ELF_TARGET} DEPENDS ${ELF})
  set(${ELF_TARGET}_ELF ${ELF} CACHE INTERNAL "ELF path for ${ELF_TARGET}")
endfunction()
```
`${GPU_KERNEL_LD}` is the build-tree linker script produced once in `/workspace/CMakeLists.txt` by
`configure_file(kernel_cc/runtime/gpu_kernel.ld.in ${CMAKE_BINARY_DIR}/gpu_kernel.ld @ONLY)`, substituting
`@IMEM_BYTES@` from the **same** CMake value (e.g. a `GPU_INSTR_MEM_BYTES` cache var, default 8192) that is
passed to the C++ build as a compile definition feeding `SimConfig::instruction_mem_size_bytes`. One value,
two consumers — the linker and the simulator cannot disagree about where instruction memory ends.
Usage mirrors gemv exactly: `add_gpu_kernel(gemv_cc_kernel SOURCES gemv_kernel.c)` then
`target_compile_definitions(gemv_cc_bench PRIVATE GEMV_KERNEL_ELF="${gemv_cc_kernel_ELF}")`.
Flags: `-O2` (not `-O3` — unrolling risks the 8 KB budget); `-ffreestanding -nostdlib -nostartfiles`
(crt0 is the only startup); `--gc-sections` drops the 16-way accumulator generator. **C++ is viable
header-only** with `-fno-exceptions -fno-rtti -fno-threadsafe-statics` (no `new`/`delete`/RTTI/exceptions/
`std::`/global ctors). Default C11; `CXX` opts into C++17.

## Verification

**gemv (parity gate).** Port `tests/gemv/gemv_kernel.S:70-78` 1:1:
```c
#include "gpu.h"
#define PACKED_COLS 64
int kernel_main(uint32_t mat_base, uint32_t vec_base, uint32_t out_base,
                uint32_t rows, uint32_t a4, uint32_t a5){
    uint32_t row = blockIdx.x*32 + threadIdx.x;
    if (row >= rows) return 0;                          /* WARP-UNIFORM: bench sets rows=num_warps*32 */
    uint32_t mptr = mat_base + blockIdx.x*(PACKED_COLS*32*4) + threadIdx.x*4;
    uint32_t vptr = vec_base, optr = out_base + row*4;
    gpu_acc_zero(0);
    for (int c=0; c<PACKED_COLS; ++c){
        uint32_t a = *(volatile uint32_t*)mptr, b = *(volatile uint32_t*)vptr;
        vdot8(0,a,b); mptr += 32*4; vptr += 4;
    }
    *(volatile uint32_t*)optr = gpu_a2g(0);
    return 0;
}
```
- **Functional parity:** a `tests/gemv_cc/` bench is a near-copy of `gemv_bench.cpp` with the ELF macro
  repointed; its existing `verify_output` (`gemv_bench.cpp:241-267`) checks against the C++ reference —
  the entire harness is reused unchanged.
- **Cycle parity:** compare `cycles` / `issued_instructions` at equal `--num-warps`. Acceptance bar:
  inner-loop issued-instruction count equal (`objdump -d` shows the same `lw;lw;VDOT8;addi;addi;addi;bnez`
  shape) and total cycles within ~5–10% (delta is the crt0 prologue).
- **A/B:** `bash tests/run_workload_benchmarks.sh --build-dir build --bench gemv --bench gemv_cc` and
  compare the two `RESULT` lines; or `python3 tools/bench_compare.py --baseline <asm-ref> --bench gemv`
  (clear `tools/.bench_history.db` first — see memory note on dirty-cache collisions).

**matmul_shared (adversarial).** Port `tests/matmul_shared/matmul_shared_kernel.S` — exercises acc0..acc7
multi-accumulator tiling, SHLD/SHST cooperative staging, and two BARRIERs. This is the real test that the
no-`"memory"`-clobber accumulator-ordering decision and the shared-memory `"memory"` clobbers survive
`-O2`, and that independent-accumulator interleaving still hides the 3-cycle latency. Same parity gate.

## Documentation updates (per CLAUDE.md Documentation Sync)

| Doc | Action |
|-----|--------|
| `resources/kernel_cc_programming_model.md` | **CREATE** — SIMT-C model, no-divergence/uniformity contract, full `gpu.h` catalog + accumulator-literal rule, crt0/arg/stack ABI, 8 KB code budget + stack-region contract, `add_gpu_kernel` usage, worked gemv example, GCC-primary/clang-optional note. |
| `.claude/CLAUDE.md` — Key References | **MODIFY** — register the new reference doc. |
| `.claude/CLAUDE.md` — Project Structure | **MODIFY** — add the `/kernel_cc/` top-level entry. |
| `resources/onboarding.md` | **MODIFY** — "Writing kernels in C/C++" section (assembly still supported; C preferred for new kernels). |
| `README.md` | **MODIFY** — one paragraph + a minimal C-kernel snippet in build/run. |
| `resources/gpu_architectural_spec.md` | **MODIFY (conditional)** — only if Phase 0 shows `.text` needs more than 8 KB and `GPU_INSTR_MEM_BYTES` is raised: update the instruction-memory size. |
| `resources/perf_sim_arch.md` | No change (frontend is not a `gpu_sim_lib` source). |
| `UNTESTED.md` | **MODIFY (conditional)** — entry only if a phase lands without its parity test. |

Run the `doc-alignment-audit` skill (after-update mode) before the final commit. Bundle code + docs +
the gemv_cc/matmul_shared_cc benches in one atomic commit per the orchestrator commit rules.

## Risks / open questions

1. **Instruction-BRAM budget (LOW, was HIGH).** Only `.text` lives in IMEM now (`.rodata` is in DMEM), and
   both reference kernels are ~30/~180 instructions — far under 2048. The `MEMORY` length-check turns any
   overflow into a link error, not a silent miscompile. And the cap is soft: raising it is one
   `GPU_INSTR_MEM_BYTES` CMake value (feeds both the linker `@IMEM_BYTES@` and the sim's
   `instruction_mem_size_bytes`), with no effect on data placement. *If raised, it is an architectural
   parameter change → update `gpu_architectural_spec.md` (instruction-memory size) in the same commit, and
   weigh the target-FPGA BRAM cost (model the BRAM that actually gets synthesized, not a free simulator
   array).* Phase 0 measures the real `.text` size to decide whether any bump is needed.
2. **libgcc helpers (MEDIUM).** Runtime non-constant `/`/`%`, 64-bit ops, or synthesized `memcpy`/`memset`
   could pull libgcc. RV32IM has hw mul/div so integer code is usually clean. Mitigation: Phase-0
   `objdump | grep call`; append `-lgcc` (freestanding-safe) if needed; document forbidden ops.
3. **Accumulator ordering under `-O2` (HIGH, design-critical).** The volatile-asm ordering guarantee is
   the linchpin. matmul_shared is the adversarial test; provable fallback is a `"memory"` clobber on
   accumulator ops (loses some scheduling freedom). *Open: does `-O2` preserve independent-accumulator
   interleaving that hides the 3-cycle latency?*
4. **Lane-divergent control flow (MEDIUM, inherent).** The frontend can't prevent a lane-varying `if`
   (UB on this hardware). In scope: document the uniformity contract loudly + provide `gpu_select`.
   Out of scope: any compiler-level divergence analysis/predication.
5. **Stack-region collision (LOW).** Top-anchored `[0x03FC0000,0x04000000)` sits far above current bench
   buffers; documented `STACK_TOP − 256 KB` ceiling contract.
6. **C++ global ctors (LOW).** Forbidden by default (would need `.init_array` handling in crt0);
   templates/`constexpr` are fine.

## Critical files

- **Read/respect:** `sim/src/elf_loader.cpp` (segment routing), `sim/include/gpu_sim/config.h` (8 KB IMEM /
  64 MB DMEM), `sim/include/gpu_sim/functional/register_file.h` (x1..x6 preload), `tests/gemv/gemv_kernel.S`
  + `tests/gemv/gemv_bench.cpp` + `tests/gemv/CMakeLists.txt` (port source + harness + CMake pattern to mirror),
  `tests/matmul_shared/matmul_shared_kernel.S`.
- **Modify:** `/workspace/CMakeLists.txt` (`configure_file` the linker script from `GPU_INSTR_MEM_BYTES`;
  `include()` the helper; add `tests/gemv_cc`, `tests/matmul_shared_cc`). If `GPU_INSTR_MEM_BYTES` is raised
  above 8192, also wire it as a compile definition into the `sim` build so `SimConfig` matches.
- **Create:** `kernel_cc/runtime/crt0.S`, `kernel_cc/runtime/gpu_kernel.ld.in`, `kernel_cc/include/gpu.h`,
  `kernel_cc/cmake/AddGpuKernel.cmake`, `kernel_cc/examples/gemv_kernel.c`,
  `kernel_cc/examples/matmul_shared_kernel.c`, `tests/gemv_cc/*`, `tests/matmul_shared_cc/*`,
  `resources/kernel_cc_programming_model.md`.
