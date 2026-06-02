/* ============================================================================
 * gpu.h — CUDA-flavored intrinsics for writing GPU kernels in C/C++.
 *
 * This header lets you author kernels for the FPGA GPU simulator in ordinary
 * C/C++ compiled by riscv-gcc, instead of hand-written RISC-V assembly. It is a
 * thin inline-asm layer over the ISA's custom instructions plus the SIMT
 * identity CSRs; the compiler does register allocation and scheduling, you place
 * the intrinsics. See resources/kernel_cc_programming_model.md for the full
 * programming model, the no-divergence/uniformity contract, and worked examples.
 *
 * TWO HARDWARE TRUTHS that differ from real CUDA — read these:
 *   1. NO intra-warp divergence. All 32 lanes of a warp execute the SAME
 *      instruction every cycle. `lane_id` may feed addresses and data freely,
 *      but control flow (if/for/while conditions) MUST be warp-uniform. A
 *      lane-varying branch is undefined behavior. Use gpu_select() for a
 *      lane-varying *value* without diverging.
 *   2. Separate ACCUMULATOR FILE. VDOT8, MOV_G2A, MOV_A2G, SHLDA, SHSTA target a per-lane file
 *      of 16 int32 accumulators (acc0..acc15), distinct from the GPRs and
 *      reachable only through the intrinsics below. The accumulator index is a
 *      COMPILE-TIME literal 0..15 (it is encoded as a register token).
 *
 * Entry point: define
 *     int kernel_main(uint32_t arg0, uint32_t arg1, uint32_t arg2,
 *                     uint32_t arg3, uint32_t arg4, uint32_t arg5);
 * The hardware preloads ARG0..ARG5; crt0.S marshals them into these parameters.
 * Returning from kernel_main (or calling kernel_exit()) ends the warp.
 * ============================================================================ */
#ifndef GPU_KERNEL_GPU_H
#define GPU_KERNEL_GPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPU_INLINE static inline __attribute__((always_inline))

/* Token/stringize helpers that expand their argument first, so accumulator
 * indices and immediates may be literals OR macros that expand to literals. */
#define GPU_STR2(x) #x
#define GPU_STR(x)  GPU_STR2(x)
#define GPU_CAT2(a, b) a##b
#define GPU_CAT(a, b)  GPU_CAT2(a, b)

/* ---------------------------------------------------------------------------
 * SIMT identity — read-only CSRs (0xC00 warp_id, 0xC01 lane_id, 0xC02 num_warps).
 * Non-volatile: the values are invariant for the kernel's lifetime, so the
 * compiler may hoist/CSE the reads (matches the hand-written "read once at top").
 * ------------------------------------------------------------------------- */
GPU_INLINE uint32_t gpu_lane_id(void)   { uint32_t v; __asm__("csrr %0, 0xC01" : "=r"(v)); return v; }
GPU_INLINE uint32_t gpu_warp_id(void)   { uint32_t v; __asm__("csrr %0, 0xC00" : "=r"(v)); return v; }
GPU_INLINE uint32_t gpu_num_warps(void) { uint32_t v; __asm__("csrr %0, 0xC02" : "=r"(v)); return v; }

/* Global thread id within the SM = warp_id * 32 + lane_id. */
GPU_INLINE uint32_t gpu_global_thread_id(void) { return (gpu_warp_id() << 5) | gpu_lane_id(); }

/* CUDA-flavored aliases. blockDim.x is fixed at the 32-lane warp width; gridDim.x
 * is the resident-warp count. The .y/.z components are 0/1 and optimize away. */
typedef struct { uint32_t x, y, z; } gpu_dim3;
GPU_INLINE gpu_dim3 gpu_threadIdx(void) { gpu_dim3 d; d.x = gpu_lane_id();   d.y = 0; d.z = 0; return d; }
GPU_INLINE gpu_dim3 gpu_blockIdx(void)  { gpu_dim3 d; d.x = gpu_warp_id();   d.y = 0; d.z = 0; return d; }
GPU_INLINE gpu_dim3 gpu_blockDim(void)  { gpu_dim3 d; d.x = 32;              d.y = 1; d.z = 1; return d; }
GPU_INLINE gpu_dim3 gpu_gridDim(void)   { gpu_dim3 d; d.x = gpu_num_warps(); d.y = 1; d.z = 1; return d; }
#define threadIdx gpu_threadIdx()
#define blockIdx  gpu_blockIdx()
#define blockDim  gpu_blockDim()
#define gridDim   gpu_gridDim()

/* ---------------------------------------------------------------------------
 * Accumulator file (acc0..acc15). The index is a compile-time literal.
 *
 * ORDERING: every accumulator op is `volatile` so the compiler keeps these
 * statements in program order relative to one another — program order is
 * accumulate order, which is the running-sum semantics. They carry NO "memory"
 * clobber: the accumulator file is neither global nor shared memory, and a
 * memory clobber would needlessly block load scheduling in hot loops.
 * Independent accumulators (acc0 vs acc1) stay in source order while the
 * hardware scoreboard overlaps their execution to hide the 3-cycle latency, so
 * interleaving independent accumulators still hides latency.
 * ------------------------------------------------------------------------- */
#define GPU_DEFINE_ACC_OPS(N)                                                        \
  /* acc[N] += dot8(a, b): four signed INT8xINT8 products of a and b. */             \
  GPU_INLINE void GPU_CAT(gpu_vdot8_acc, N)(uint32_t a, uint32_t b) {                \
    __asm__ volatile(".insn r 0x0b, 0x0, 0x00, x" #N ", %0, %1" :: "r"(a), "r"(b)); }\
  /* acc[N] <- gpr value. */                                                         \
  GPU_INLINE void GPU_CAT(gpu_g2a_acc, N)(uint32_t v) {                              \
    __asm__ volatile(".insn r 0x0b, 0x0, 0x01, x" #N ", %0, x0" :: "r"(v)); }        \
  /* acc[N] <- 0. */                                                                 \
  GPU_INLINE void GPU_CAT(gpu_acc_zero_acc, N)(void) {                               \
    __asm__ volatile(".insn r 0x0b, 0x0, 0x01, x" #N ", x0, x0" ::: ); }             \
  /* return acc[N] into a gpr. */                                                    \
  GPU_INLINE uint32_t GPU_CAT(gpu_a2g_acc, N)(void) {                                \
    uint32_t v; __asm__ volatile(".insn r 0x0b, 0x0, 0x02, %0, x" #N ", x0" : "=r"(v)); return v; }
GPU_DEFINE_ACC_OPS(0)  GPU_DEFINE_ACC_OPS(1)  GPU_DEFINE_ACC_OPS(2)  GPU_DEFINE_ACC_OPS(3)
GPU_DEFINE_ACC_OPS(4)  GPU_DEFINE_ACC_OPS(5)  GPU_DEFINE_ACC_OPS(6)  GPU_DEFINE_ACC_OPS(7)
GPU_DEFINE_ACC_OPS(8)  GPU_DEFINE_ACC_OPS(9)  GPU_DEFINE_ACC_OPS(10) GPU_DEFINE_ACC_OPS(11)
GPU_DEFINE_ACC_OPS(12) GPU_DEFINE_ACC_OPS(13) GPU_DEFINE_ACC_OPS(14) GPU_DEFINE_ACC_OPS(15)
#undef GPU_DEFINE_ACC_OPS

/* Public accumulator API — ACC must be a literal 0..15 (or a macro expanding to one). */
#define vdot8(ACC, A, B)  GPU_CAT(gpu_vdot8_acc, ACC)((A), (B))   /* acc[ACC] += dot8(A,B) */
#define gpu_g2a(ACC, V)   GPU_CAT(gpu_g2a_acc, ACC)((V))          /* acc[ACC] <- V          */
#define gpu_acc_zero(ACC) GPU_CAT(gpu_acc_zero_acc, ACC)()        /* acc[ACC] <- 0          */
#define gpu_a2g(ACC)      GPU_CAT(gpu_a2g_acc, ACC)()             /* returns acc[ACC]       */

/* ---------------------------------------------------------------------------
 * Shared-memory scratchpad (32 banks; bank = (byte_addr>>2)&31). Addresses are
 * a GPR base + a literal immediate offset. These carry a "memory" clobber so
 * they are ordered against each other and across __syncthreads().
 * ------------------------------------------------------------------------- */
/* gpr <- shmem[(base+IMM)>>2] */
#define gpu_shld(BASE, IMM) ({ uint32_t gpu__rd;                                              \
    __asm__ volatile(".insn i 0x5b, 0x2, %0, %1, " GPU_STR(IMM)                               \
                     : "=r"(gpu__rd) : "r"((uint32_t)(BASE)) : "memory"); gpu__rd; })
/* shmem[(base+IMM)>>2] <- val */
#define gpu_shst(VAL, BASE, IMM)                                                              \
    __asm__ volatile(".insn s 0x7b, 0x2, %0, " GPU_STR(IMM) "(%1)"                            \
                     :: "r"((uint32_t)(VAL)), "r"((uint32_t)(BASE)) : "memory")
/* acc[ACC] <- shmem[(base+IMM)>>2] (ACC literal). */
#define gpu_shlda(ACC, BASE, IMM)                                                             \
    __asm__ volatile(".insn i 0x5b, 0x3, x" GPU_STR(ACC) ", %0, " GPU_STR(IMM)               \
                     :: "r"((uint32_t)(BASE)) : "memory")
/* shmem[(base+IMM)>>2] <- acc[ACC] (ACC literal). */
#define gpu_shsta(ACC, BASE, IMM)                                                             \
    __asm__ volatile(".insn s 0x7b, 0x3, x" GPU_STR(ACC) ", " GPU_STR(IMM) "(%0)"            \
                     :: "r"((uint32_t)(BASE)) : "memory")

/* All-warp barrier: every pre-barrier shared store is visible to every
 * post-barrier shared load across all resident warps. */
GPU_INLINE void __syncthreads(void) { __asm__ volatile(".insn i 0x5b, 0x0, x0, x0, 0" ::: "memory"); }
GPU_INLINE void gpu_barrier(void)   { __syncthreads(); }

/* ---------------------------------------------------------------------------
 * TLOOKUP — nonlinear-function table read. rd <- lookup_table[BASE + IMM].
 * The table BRAM is separate from data memory, so no "memory" clobber. IMM is a
 * literal 12-bit signed sub-table offset.
 * ------------------------------------------------------------------------- */
#define gpu_tlookup(BASE, IMM) ({ uint32_t gpu__rd;                                           \
    __asm__ volatile(".insn i 0x2b, 0x0, %0, %1, " GPU_STR(IMM)                               \
                     : "=r"(gpu__rd) : "r"((uint32_t)(BASE))); gpu__rd; })

/* ---------------------------------------------------------------------------
 * Kernel termination.
 * ------------------------------------------------------------------------- */
GPU_INLINE __attribute__((noreturn)) void kernel_exit(void) {
    __asm__ volatile("ecall" ::: "memory"); __builtin_unreachable(); }
GPU_INLINE __attribute__((noreturn)) void gpu_panic(void) {
    __asm__ volatile("ebreak" ::: "memory"); __builtin_unreachable(); }

/* ---------------------------------------------------------------------------
 * Branchless select and INT8 packing helpers (pure C; no custom instructions).
 * gpu_select returns (cond ? a : b) using arithmetic — the way to express a
 * lane-varying choice WITHOUT diverging control flow.
 * ------------------------------------------------------------------------- */
GPU_INLINE uint32_t gpu_select(uint32_t cond, uint32_t a, uint32_t b) {
    uint32_t m = 0u - (uint32_t)(cond != 0u);
    return (a & m) | (b & ~m);
}
GPU_INLINE uint32_t gpu_pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (uint32_t)(uint8_t)a | ((uint32_t)(uint8_t)b << 8) |
           ((uint32_t)(uint8_t)c << 16) | ((uint32_t)(uint8_t)d << 24);
}
GPU_INLINE int32_t gpu_unpack_i8(uint32_t packed, unsigned idx) {
    return (int32_t)(int8_t)(uint8_t)(packed >> (idx * 8u));
}

/* Typed global-memory access. `volatile` forces real lw/sw through the cache/
 * timing path and prevents the optimizer from caching across the SIMT-shared
 * address space (each lane reads/writes its own address). */
GPU_INLINE uint32_t gpu_load_u32(uint32_t addr)            { return *(volatile uint32_t*)(uintptr_t)addr; }
GPU_INLINE void     gpu_store_u32(uint32_t addr, uint32_t v) { *(volatile uint32_t*)(uintptr_t)addr = v; }

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* GPU_KERNEL_GPU_H */
