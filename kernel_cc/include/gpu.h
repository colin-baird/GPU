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
 * HARDWARE TRUTHS that differ from real CUDA — read these:
 *   1. Intra-warp divergence IS supported (spec 2.6): lane-varying
 *      if/for/while just works — the build pipeline auto-inserts
 *      SETRPC/JOIN reconvergence points and the hardware serializes the
 *      two sides under an active mask. The residual contract: indirect
 *      jumps/function pointers, tensor ops, BARRIER, and kernel exit must
 *      still be executed by the full warp (runtime panics enforce this),
 *      and out-of-line calls in divergent regions should stay
 *      always_inline. gpu_select() remains available as the BRANCHLESS
 *      alternative when a divergent region's serialization cost matters
 *      (see kernel_cc_programming_model.md, Performance guidance).
 *   2. Weight-stationary TENSOR CORE, not a per-lane accumulator file. A 16x16
 *      systolic array computes 16x16x16 INT8x INT8->INT32 tile matmuls directly
 *      out of the shared-memory scratchpad, accumulating into a dedicated
 *      SM-global Tensor Memory (TMEM, spec sec 2.2/7.1) — NOT the GPRs and NOT
 *      per-lane. `gpu_tmma_lo`/`gpu_tmma_hi` enqueue one tile-matmul each
 *      (columns 0-15 / 16-31); `gpu_tmemrd` reads one full TMEM row out to all
 *      32 GPRF lanes (lane c <- column c); `gpu_tmemz` zeros a row;
 *      `gpu_tmemld` overwrites a row from a raw 32-word SMEM burst.
 *   3. TMMA is ASYNC and MULTI-OUTSTANDING. Issuing a TMMA/TMEMLD/TMEMZ merely
 *      enqueues it into the tensor orchestrator's FIFO and increments the
 *      issuing warp's outstanding-tensor counter; completion is asynchronous
 *      and decrements the counter via a backward wire (spec sec 4.6.1). A warp
 *      may keep several tensor ops in flight at once. ORDERING A TENSOR OP
 *      AGAINST ANYTHING ELSE IS SOFTWARE'S OBLIGATION, via `gpu_twait()` /
 *      `gpu_twait_group(N)`. Two distinct obligations, both yours:
 *        (a) READBACK DRAIN. Call `gpu_twait()` (or a `gpu_twait_group(N)`
 *            that provably retires the rows in question) BEFORE the first
 *            `gpu_tmemrd` of a same-warp readback sequence. Reading a TMEM row
 *            targeted by one of the issuing warp's own not-yet-retired
 *            TMMA/TMEMLD/TMEMZ ops yields an UNPREDICTABLE value. One drain
 *            covers the whole readback sequence, not one per row.
 *            HARDWARE DOES NOT INTERLOCK THIS: `TMEMRD` issues like any ALU
 *            op at any outstanding count (spec sec 4.3), exactly as
 *            engine-written SMEM is readable before its `gpu_cpwait()`. The
 *            simulator's checker aborts the run on a pending-row read
 *            (`tmemrd_hazard_violations`, fatal by default) and counts every
 *            TMEMRD issued at a nonzero count.
 *        (b) SMEM WAR. Call `gpu_twait()` before overwriting a staging tile a
 *            still-outstanding TMMA may be reading from, i.e. before
 *            restaging a buffer you are about to re-issue a TMMA against (see
 *            the LO/HI + TWAIT idiom below).
 *      `TWAIT` only observes the issuing warp's own counter — cross-warp
 *      handoff is the `gpu_twait()` + `__syncthreads()` idiom (spec sec 2.5,
 *      sec 9.1).
 *   4. TMEM rows are BASE-RELATIVE LITERALS. `row` in every gpu_tmem-family/
 *      gpu_tmma_lo/gpu_tmma_hi call below must still be a COMPILE-TIME LITERAL
 *      (-2048..2047 — the assembler bounds .insn i immediates to the signed
 *      I-type range; thresholds >= the FIFO depth never stall anyway) — it
 *      is encoded directly into the instruction's 12-bit
 *      immediate field, so it cannot be computed at runtime from a variable.
 *      Each function is `always_inline` and takes `row` through a GCC "i"
 *      (immediate) asm constraint: as long as the call site passes a real
 *      constant expression AND the translation unit is compiled with
 *      optimization enabled (-O1 or higher — the default kernel_cc OPT is -O2,
 *      see AddGpuKernel.cmake), the constant folds through the forced inline and
 *      the constraint is satisfied at compile time; a non-constant argument
 *      fails to compile ("impossible constraint"), not a silent runtime bug.
 *      What the LITERAL row names is a row RELATIVE to the issuing warp's
 *      per-warp TMEM base register: every TMEM reference resolves to
 *          effective_row = (tmem_base[warp] + row_literal) & 0xFFF
 *      (spec sec 2.2). `gpu_set_tmem_base(base)` writes that register; it too
 *      takes an immediate. A multi-row op (TMMA's 16-row accumulate, TMEMLD)
 *      wraps ONCE on (base + row) and then sweeps effective_row + i with no
 *      re-wrap — rows past the last silently clamp (out-of-range write dropped,
 *      read zero), exactly as an oversized literal behaved before.
 *      A NEGATIVE literal is legal and exact: the encoded imm12 is the raw
 *      12-bit field, so `row = -k` resolves to `(base - k) & 0xFFF`. That is
 *      how a kernel names a SECOND per-warp region below its base without
 *      duplicating the body for both regions (matmul_legacy.c's
 *      MM_SHADOW_EPILOG parity idiom). Keep `base - k >= 0` or the wrap lands
 *      near row 4095 and the clamp drops the access.
 *
 *      Because per-warp output regions need distinct TMEM rows but the row can't
 *      be computed from `gpu_warp_id()`, use the SET-ONCE idiom: set the base
 *      ONCE from warp_id, then write a SINGLE shared body using base-relative
 *      literals 0..31 (no per-warp code duplication):
 *          switch (gpu_warp_id()) {          // set-once: the only warp branch
 *            case 0: gpu_set_tmem_base(0);   break;
 *            case 1: gpu_set_tmem_base(32);  break;
 *            ...
 *          }
 *          ... gpu_tmemz(0); gpu_tmma_lo(0, a, b); gpu_tmemrd(0); ...  // one body
 *      The single set-once switch is inter-warp divergence (allowed — different
 *      warps take different cases); the shared body that follows stays intra-warp
 *      uniform. `gpu_set_tmem_base` is itself warp-uniform (full active mask
 *      required) and issue-consumed, so it must sit outside any divergent region.
 *   5. LO/HI super-tile pairing. A lone 16x16 tile's TMEMRD would leave lanes
 *      16-31 with another tile's data (no lane masking, no divergence), so
 *      kernels compute output in 16-row x 32-column super-tiles: two
 *      N-adjacent 16x16 tiles accumulated into the LO and HI halves of the SAME
 *      16 TMEM rows via `gpu_tmma_lo` then `gpu_tmma_hi`. One `gpu_tmemrd(row)`
 *      per super-tile row then yields a full 32-wide output row.
 *   6. All tensor-op GPR operands (`a_base`, `b_base`) are read from lane 0
 *      only — every TMMA/TMEMLD is warp-uniform (the same uniformity contract
 *      as control flow), even though the values it reads/writes (SMEM tiles,
 *      TMEM rows) are shared, not per-lane.
 *   7. Operand staging has a SECOND path: the asynchronous COPY ENGINE, a
 *      fixed-function global->SMEM mover driven by 2D-strided descriptors
 *      (`gpu_cp_shape` / `gpu_cp_async` / `gpu_cp_wait_group`, below). One
 *      `gpu_cp_async` replaces a whole cooperative load+`gpu_shst` staging
 *      loop and its address arithmetic, freeing issue slots in the shadow of a
 *      TMMA run. Its contract, in four parts:
 *        (a) ASYNC + COUNTED, exactly like TMMA. Issuing a descriptor
 *            increments the issuing warp's OUTSTANDING-COPY counter (a second
 *            counter, independent of the tensor one); `gpu_cp_wait_group(N)`
 *            releases when at most N of this warp's copies remain, and a copy
 *            counts as complete only when its last SMEM write has landed.
 *        (b) The wait observes ONLY the issuing warp's own counter. Cross-warp
 *            handoff is the standard promotion: producer `gpu_cp_wait()` then
 *            `__syncthreads()`, then consumers read — the same idiom as
 *            `gpu_twait()` + `__syncthreads()`. There is NO hardware ordering
 *            between engine writes and tensor streams: wait (and barrier, if
 *            another warp staged it) before a TMMA reads the destination.
 *        (c) RELAXED GLOBAL COHERENCE. Engine reads bypass L1. They are
 *            coherent only with data written before the launch (host/DMA or a
 *            previous launch). Reading a region a SIMT global store wrote in
 *            THIS launch is undefined — no fence is provided. (The functional
 *            model applies effects in program order, so such a kernel may pass
 *            in simulation while being wrong in hardware. The rule is the
 *            contract, not the model's behavior.)
 *        (d) DESCRIPTOR LEGALITY IS ENFORCED. Illegal shapes/bases panic with
 *            cause 0xB rather than degrading — see the rules at gpu_cp_shape.
 *      Use the engine for straight 2D-strided tiles out of DRAM; keep COMPUTED
 *      operands (transposes, repacks, gathers — e.g. attention's K^T and P) on
 *      the SIMT `gpu_shst` path, which the engine does not replace.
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

#include "gpu_slot.h"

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
 * SIMT identity — read-only CSRs (0xC00 warp_id, 0xC01 lane_id, 0xC02
 * num_warps, 0xC03 sm_id, 0xC04 num_sms).
 * Non-volatile: the values are invariant for the kernel's lifetime, so the
 * compiler may hoist/CSE the reads (matches the hand-written "read once at top").
 * ------------------------------------------------------------------------- */
GPU_INLINE uint32_t gpu_lane_id(void)   { uint32_t v; __asm__("csrr %0, 0xC01" : "=r"(v)); return v; }
GPU_INLINE uint32_t gpu_warp_id(void)   { uint32_t v; __asm__("csrr %0, 0xC00" : "=r"(v)); return v; }
GPU_INLINE uint32_t gpu_num_warps(void) { uint32_t v; __asm__("csrr %0, 0xC02" : "=r"(v)); return v; }
GPU_INLINE uint32_t gpu_sm_id(void)     { uint32_t v; __asm__("csrr %0, 0xC03" : "=r"(v)); return v; }
GPU_INLINE uint32_t gpu_num_sms(void)   { uint32_t v; __asm__("csrr %0, 0xC04" : "=r"(v)); return v; }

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
 * Multi-SM work sharing (spec 6.8). Every SM of a launch runs the same program
 * on the same six arguments; the only thing that tells the SMs apart is the
 * sm_id strap. The SM-GLOBAL WARP GRID divides a warp-dealt loop over the
 * whole machine: a loop that deals units as unit = wave*num_warps + warp runs
 * over every SM unchanged by swapping in gpu_grid_warp_id() and
 * gpu_grid_num_warps(). The grid order is SM-INTERLEAVED (warp*num_sms +
 * sm_id), so a wave smaller than the grid -- 12 heads, 4 batch rows -- spreads
 * over every SM rather than filling SM 0 first. It is a dealing order, not a
 * storage key: per-warp DRAM regions are keyed sm_id*num_warps + warp_id
 * (crt0's stack blocks). SM-local resources (SMEM regions, TMEM bases,
 * barriers) stay keyed on gpu_warp_id(). Both values are warp-uniform (the
 * divergence pass treats the identity CSRs as uniform taint sources), and at
 * one SM they are warp_id and num_warps. The matmuls split their output by
 * contiguous blocks of SM tiles instead (mm_common.h's SM share), so each SM
 * reads one block of weight columns.
 * ------------------------------------------------------------------------- */
GPU_INLINE uint32_t gpu_grid_warp_id(void)   { return gpu_warp_id() * gpu_num_sms() + gpu_sm_id(); }
GPU_INLINE uint32_t gpu_grid_num_warps(void) { return gpu_num_sms() * gpu_num_warps(); }

/* SLOT ROUNDS (gpu_slot.h holds the word's layout, shared with the host). The
 * other multi-SM idiom: a launch in which SM s runs the whole problem on its
 * OWN buffer set, slot s of n, every buffer base advanced by s << sh -- one
 * attention head per SM, say, where the work inside a head is too small to
 * split. The round rides in the high half of a kernel's 16-bit count
 * argument; SMs s >= n have no slot and exit at entry, before any barrier.
 * Every field is an argument bit, so all of it is warp-uniform. */
GPU_INLINE uint32_t gpu_slot_count(uint32_t word) { return word & GPU_SLOT_COUNT_MASK; }
GPU_INLINE uint32_t gpu_slot_n(uint32_t word)     { return word >> GPU_SLOT_N_LSB; }
/* Byte offset of this SM's slot: 0 for an ordinary launch. */
GPU_INLINE uint32_t gpu_slot_offset(uint32_t word) {
    return gpu_slot_n(word) == 0u ? 0u
                                  : gpu_sm_id() << ((word >> GPU_SLOT_SH_LSB) & GPU_SLOT_SH_MASK);
}
/* Nonzero when this SM has no slot in the round (it exits at entry). */
GPU_INLINE uint32_t gpu_slot_idle(uint32_t word) {
    return gpu_slot_n(word) != 0u && gpu_sm_id() >= gpu_slot_n(word);
}
/* The warp grid a row-dealt kernel sweeps under `word`: the SM-global grid
 * for an ordinary launch, the SM's own warps in a slot round (the SM owns
 * its slot's whole problem). */
GPU_INLINE uint32_t gpu_slot_grid_warp_id(uint32_t word) {
    return gpu_slot_n(word) != 0u ? gpu_warp_id() : gpu_grid_warp_id();
}
GPU_INLINE uint32_t gpu_slot_grid_num_warps(uint32_t word) {
    return gpu_slot_n(word) != 0u ? gpu_num_warps() : gpu_grid_num_warps();
}

/* ---------------------------------------------------------------------------
 * Shared-memory scratchpad (16 banks by default; bank = (byte_addr>>2) &
 * (shared_mem_banks-1), so a warp's 32 lanes are served in 2 bank phases).
 * The bank row -- shared_mem_banks*4 bytes, 64 B at the default -- is the
 * alignment quantum every TMMA/TMEMLD operand base must satisfy; a violation
 * is a fatal panic (cause 0xA). Addresses are a GPR base + a literal immediate
 * offset. These carry a "memory" clobber so they are ordered against each
 * other and across __syncthreads().
 * ------------------------------------------------------------------------- */
/* gpr <- shmem[(base+IMM)>>2] */
#define gpu_shld(BASE, IMM) ({ uint32_t gpu__rd;                                              \
    __asm__ volatile(".insn i 0x5b, 0x2, %0, %1, " GPU_STR(IMM)                               \
                     : "=r"(gpu__rd) : "r"((uint32_t)(BASE)) : "memory"); gpu__rd; })
/* shmem[(base+IMM)>>2] <- val */
#define gpu_shst(VAL, BASE, IMM)                                                              \
    __asm__ volatile(".insn s 0x7b, 0x2, %0, " GPU_STR(IMM) "(%1)"                            \
                     :: "r"((uint32_t)(VAL)), "r"((uint32_t)(BASE)) : "memory")

/* All-warp barrier: every pre-barrier shared store is visible to every
 * post-barrier shared load across all resident warps. */
GPU_INLINE void __syncthreads(void) { __asm__ volatile(".insn i 0x5b, 0x0, x0, x0, 0" ::: "memory"); }
GPU_INLINE void gpu_barrier(void)   { __syncthreads(); }

/* Grid-wide barrier: joins every warp of every SM in the launch. On release,
 * every global store any SM issued before the sync is visible to every SM
 * after it -- the launch is divided into EPOCHS, and the cross-SM sharing
 * rules hold within an epoch rather than across one. Full-warp op: executing
 * it under a partial active mask is a fatal panic, so it must sit outside
 * every divergent region. It is also a program contract -- every SM must
 * execute the same sequence of grid syncs or terminate, and a mismatch hangs
 * the launch. Cost is a full SM drain per SM: far cheaper than ending the
 * kernel and relaunching, far dearer than __syncthreads(), which is SM-local
 * and drains nothing. */
GPU_INLINE void gpu_grid_sync(void) { __asm__ volatile(".insn i 0x5b, 0x7, x0, x0, 0" ::: "memory"); }

/* ---------------------------------------------------------------------------
 * Tensor core (weight-stationary 16x16 systolic array -> TMEM). See the
 * hardware-truths block above for the async/drain/immediate-row contract.
 * `row` (and, for the TMMA pair, the whole instruction) must be a compile-time
 * literal -2048..2047 (the assembler bounds .insn i immediates to the signed
 * I-type range); a NEGATIVE literal resolves through the spec 7.1 wrap-once
 * rule to `base + 4096 + row` and is the sanctioned way to name a second
 * per-warp region (hardware-truth 4, the MM_SHADOW_EPILOG parity idiom) —
 * pass through a real constant expression, not a runtime
 * variable, and build with optimization enabled (kernel_cc default: -O2).
 *
 * All five ops carry a "memory" clobber: TMMA/TMEMLD read the SMEM scratchpad
 * (ordered against gpu_shst), and all of them touch TMEM state the compiler
 * has no other visibility into, so every op here must stay ordered relative
 * to its neighbors exactly as written.
 * ------------------------------------------------------------------------- */
/* Intra-tile XOR row swizzle (spec sec 2.2): TMMA operand tiles are NOT
 * plain row-major -- logical tile row r lives at 16-B chunk
 * (r & 8) | ((r & 7) ^ T) within the tile, T = (tile_base >> 8) & 7. For the
 * 256-B-aligned tiles every kernel stages, the swizzled byte address of an
 * element is obtained from its plain row-major address by
 *     addr ^ ((addr >> 4) & 0x70)
 * -- the address is self-keying (bits 10:8 are the tile's T; the XOR permutes
 * the row bits 6:4 and leaves the half bit 7 and the byte-in-row bits alone).
 * EVERY SMEM write (or non-TMMA read) of a TMMA operand tile element must go
 * through this mapping; TMMA reads it back implicitly. Rationale: consecutive
 * 256-B tile slots get distinct T, so a cooperative staging pass that writes
 * one matrix row across 8 consecutive tiles lands on 8 distinct bank quads
 * (conflict-free) instead of one. TMEMLD/TMEMRD rows and all non-tile SMEM
 * data are unaffected. */
GPU_INLINE uint32_t gpu_tile_swz(uint32_t addr) {
    return addr ^ ((addr >> 4) & 0x70u);
}

/* Enqueue a 16x16x16 tile-matmul, output columns 0-15 (LO half):
 * tmem[row+i][0..15]  += sext(A[i][k]) * sext(B[k][j])  for i,k,j in 0..15,
 * A at SMEM byte base a_base, B at SMEM byte base b_base, both stored under
 * the intra-tile XOR row swizzle above (gpu_tile_swz).
 * a_base/b_base are read from lane 0 only (warp-uniform). Async: this only
 * enqueues into the tensor orchestrator FIFO (spec sec 4.6.1); it does not
 * block and does not touch the GPRF. */
GPU_INLINE void gpu_tmma_lo(uint32_t a_base, uint32_t b_base, int row) {
    __asm__ volatile(".insn i 0x0b, 0x0, %0, %1, %2"
                     :: "r"(b_base), "r"(a_base), "i"(row) : "memory");
}
/* Same as gpu_tmma_lo but output columns 16-31 (HI half). Pair every LO with a
 * HI into the SAME row (the LO/HI super-tile idiom, hardware-truth 5 above) so
 * one gpu_tmemrd(row) yields a full 32-wide output row. */
GPU_INLINE void gpu_tmma_hi(uint32_t a_base, uint32_t b_base, int row) {
    __asm__ volatile(".insn i 0x0b, 0x1, %0, %1, %2"
                     :: "r"(b_base), "r"(a_base), "i"(row) : "memory");
}
/* Read one full TMEM row out to all 32 GPRF lanes: lane c <- tmem[row][c].
 * DRAIN FIRST — software's obligation (hardware-truth 3a): `row` must not be
 * targeted by any of THIS warp's not-yet-retired TMMA/TMEMLD/TMEMZ ops, or the
 * value is UNPREDICTABLE. Precede the first gpu_tmemrd of a readback sequence
 * with gpu_twait() (or a gpu_twait_group(N) that provably retires those rows).
 * Ordinary GPRF writeback (runs on the ALU), unlike the async
 * TMMA/TMEMZ/TMEMLD below. */
GPU_INLINE uint32_t gpu_tmemrd(int row) {
    uint32_t v;
    __asm__ volatile(".insn i 0x0b, 0x2, %0, x0, %1"
                     : "=r"(v) : "i"(row) : "memory");
    return v;
}
/* Zero one full TMEM row (all 32 columns), overwrite semantics. Async: rides
 * the tensor orchestrator FIFO like TMMA/TMEMLD. Call before the first TMMA
 * pair into a super-tile you intend to overwrite rather than accumulate onto
 * (TMMA always accumulates, +=, never overwrites). */
GPU_INLINE void gpu_tmemz(int row) {
    __asm__ volatile(".insn i 0x0b, 0x3, x0, x0, %0" :: "i"(row) : "memory");
}
/* Overwrite one full TMEM row from a raw 32-word SMEM burst:
 * tmem[row][c] <- smem_word(addr + 4*c) for c in 0..31. Unlike gpu_shld, the
 * row is NOT added to addr — addr is the SMEM byte base alone. Async: rides
 * the tensor orchestrator FIFO. */
GPU_INLINE void gpu_tmemld(uint32_t addr, int row) {
    __asm__ volatile(".insn i 0x5b, 0x3, x0, %0, %1"
                     :: "r"(addr), "i"(row) : "memory");
}
/* Set the issuing warp's per-warp TMEM base register (spec sec 2.2). Every
 * SUBSEQUENT TMEM row reference by this warp resolves to
 *     effective_row = (base + row_literal) & 0xFFF
 * so a single base-relative kernel body can address per-warp output regions
 * (the SET-ONCE idiom, hardware-truth 4 above). `base` must be a COMPILE-TIME
 * LITERAL (0..2047 as written; 2048..4095 needs the negative-literal .insn
 * encoding) — it is encoded directly into the 12-bit immediate field via
 * the "i" constraint. Immediate-only and issue-consumed: no operands, no GPRF or
 * memory effect, no execution unit, no hazard — the functional model applies the
 * base in program order, so every later TMEM op sees it. Warp-uniform (full
 * active mask required); keep it outside any divergent region. The "memory"
 * clobber prevents the compiler from reordering it across surrounding tensor
 * ops, whose row resolution depends on it. */
GPU_INLINE void gpu_set_tmem_base(int base) {
    __asm__ volatile(".insn i 0x5b, 0x1, x0, x0, %0" :: "i"(base) : "memory");
}
/* Stall the issuing warp until its own outstanding-tensor counter is 0 — a
 * full drain of every TMMA/TMEMLD/TMEMZ this warp has issued (this is
 * gpu_twait_group(0); use gpu_twait_group(N) for a partial wait_group drain).
 * Needed in TWO places (hardware-truth 3): before RESTAGING an SMEM tile a
 * still-outstanding TMMA might still be streaming from (the SMEM WAR hazard),
 * AND before the first gpu_tmemrd of a same-warp readback sequence (the
 * readback drain). The standard per-k-tile idiom is: TMMA.LO, TMMA.HI, then
 * TWAIT at the TOP of the next iteration, immediately before that iteration's
 * restaging SHSTs; the epilog that follows the last iteration opens with its
 * own TWAIT before the TMEMRDs. */
GPU_INLINE void gpu_twait(void) {
    __asm__ volatile(".insn i 0x0b, 0x4, x0, x0, 0" ::: "memory");
}
/* Partial drain (wait_group): stall the issuing warp WHILE its own
 * outstanding-tensor counter is greater than N, releasing once at most N of
 * this warp's TMMA/TMEMLD/TMEMZ ops remain outstanding. gpu_twait_group(0) is
 * exactly gpu_twait() (full drain). The canonical use is double-buffered
 * pipelining: issue round r's TMMA batch, then gpu_twait_group(BATCH) to wait
 * for all PRIOR rounds to complete while round r's batch keeps running --
 * overlapping tensor compute with the next round's staging instead of draining
 * to zero every round. N is a COMPILE-TIME LITERAL (0..4095), encoded directly
 * into the 12-bit immediate via the "i" constraint (same idiom as
 * gpu_set_tmem_base); a non-constant argument fails to compile. Like
 * gpu_twait() this only observes the issuing warp's OWN counter -- cross-warp
 * handoff still needs the gpu_twait() + __syncthreads() idiom. */
GPU_INLINE void gpu_twait_group(int n) {
    __asm__ volatile(".insn i 0x0b, 0x4, x0, x0, %0" :: "i"(n) : "memory");
}

/* ---------------------------------------------------------------------------
 * Asynchronous COPY ENGINE — 2D-strided global -> SMEM operand staging
 * (hardware-truth 7 below). Three instructions on custom-2:
 *   gpu_cp_shape(stride, packed)  set the per-warp copy shape (S-type, 0x5)
 *   gpu_cp_async(gsrc, sdst)      enqueue one descriptor      (S-type, 0x4)
 *   gpu_cp_wait_group(n)          wait_group on the counter   (I-type, 0x6)
 *   gpu_cp_wait()                 = gpu_cp_wait_group(0), the full drain
 *
 * The shape is {S, R, L, mode}: R rows of L contiguous bytes each, read from
 * global at row stride S. gpu_cp_shape() is set-once-per-configuration, like
 * gpu_set_tmem_base(); every LATER gpu_cp_async() SNAPSHOTS it, so re-shaping
 * never retroactively changes a descriptor already in flight. Both operands are
 * ordinary GPRs (runtime values) — unlike the TMEM row, nothing here is an
 * immediate. Build the packed word with GPU_CP_SHAPE_PACK, which constant-folds
 * to a single LUI/ADDI pair when its arguments are literals.
 *
 * Destination modes:
 *   GPU_CP_MODE_LINEAR  row r lands at sdst + r*L (rows packed contiguously).
 *   GPU_CP_MODE_TILE    the copy lands in the spec 2.2 SWIZZLED GROUPED TILE
 *                       layout that TMMA reads: 16-B chunk c = j>>4 of row r
 *                       becomes within-tile row (r & 15) of the c-th 256-B tile
 *                       slot of group (r >> 4), with the self-keyed
 *                       gpu_tile_swz() XOR applied. This is exactly what a
 *                       cooperative gpu_shst() staging loop produces — the
 *                       engine does the address math in hardware.
 *
 * Descriptor LEGALITY (violation = runtime panic, cause 0xB, no partial copy):
 *   R >= 1;  L >= 4 and L % 4 == 0;  S % 4 == 0;  gsrc % 4 == 0;
 *   LINEAR: sdst % 4 == 0;  TILE: L % 16 == 0 and sdst % 256 == 0;
 *   mode must be LINEAR or TILE (other values are reserved);
 *   a ROW must fit the engine's line buffers -- the cache lines it covers,
 *   ceil(((gsrc + r*S) mod 128 + L) / 128), may not exceed
 *   copy_engine_max_inflight (16) for any row r, i.e. L <= 1924 at any alignment.
 *   The engine holds every one of a row's buffers until the row has landed
 *   whole, so stage a longer run as MORE ROWS: R rows of 256 B at S = L = 256
 *   copy byte-for-byte what one R*256 row would.
 * A gpu_cp_async() issued before this warp's first gpu_cp_shape() panics (the
 * reset shape is R = 0, deliberately illegal). Global reads out of bounds raise
 * the ordinary memory fault (cause 0x7); SMEM writes are clamp-tolerant like
 * gpu_shst().
 * ------------------------------------------------------------------------- */
#define GPU_CP_MODE_LINEAR 0u
#define GPU_CP_MODE_TILE   1u
/* Pack {rows, row_bytes, mode} into the gpu_cp_shape() rs2 word: bits [15:0]
 * row_bytes, [27:16] rows, [31:28] mode. */
#define GPU_CP_SHAPE_PACK(ROWS, ROW_BYTES, MODE)                                              \
    ((((uint32_t)(MODE) & 0xFu) << 28) | (((uint32_t)(ROWS) & 0xFFFu) << 16) |                \
     ((uint32_t)(ROW_BYTES) & 0xFFFFu))

/* Set this warp's copy shape: STRIDE = global row stride in bytes, PACKED =
 * GPU_CP_SHAPE_PACK(...). Warp-uniform and issue-consumed; keep it outside any
 * divergent region. The "memory" clobber pins it in place relative to the
 * gpu_cp_async() calls whose descriptors it defines. */
GPU_INLINE void gpu_cp_shape(uint32_t stride, uint32_t packed) {
    __asm__ volatile(".insn s 0x5b, 0x5, %0, 0(%1)"
                     :: "r"(packed), "r"(stride) : "memory");
}
/* Enqueue one copy descriptor: GSRC = global byte source base, SDST = SMEM byte
 * destination base, shape from the last gpu_cp_shape(). ASYNC — this only
 * enqueues into the copy engine and increments this warp's outstanding-copy
 * counter; the data is NOT in the scratchpad until a gpu_cp_wait*() releases.
 * Warp-uniform (both operands read from lane 0). */
GPU_INLINE void gpu_cp_async(uint32_t gsrc, uint32_t sdst) {
    __asm__ volatile(".insn s 0x5b, 0x4, %0, 0(%1)"
                     :: "r"(sdst), "r"(gsrc) : "memory");
}
/* Partial drain (wait_group): stall this warp WHILE its own outstanding-copy
 * counter is greater than N, releasing once at most N of its copies remain in
 * flight. N is a COMPILE-TIME LITERAL (0..4095) encoded into the 12-bit
 * immediate via the "i" constraint — the same idiom as gpu_twait_group(). The
 * canonical double-buffered shape is: issue round r+1's descriptors, then
 * gpu_cp_wait_group(BATCH) to wait only for round r's, so staging overlaps
 * compute instead of draining to zero every round. */
GPU_INLINE void gpu_cp_wait_group(int n) {
    __asm__ volatile(".insn i 0x5b, 0x6, x0, x0, %0" :: "i"(n) : "memory");
}
/* Full drain: stall until every copy this warp issued has landed in SMEM. */
GPU_INLINE void gpu_cp_wait(void) {
    __asm__ volatile(".insn i 0x5b, 0x6, x0, x0, 0" ::: "memory");
}

/* ---------------------------------------------------------------------------
 * TLOOKUP — nonlinear-function table read. rd <- lookup_table[BASE + IMM].
 * The table BRAM is separate from data memory, so no "memory" clobber. IMM is a
 * literal 12-bit signed sub-table offset.
 * ------------------------------------------------------------------------- */
#define gpu_tlookup(BASE, IMM) ({ uint32_t gpu__rd;                                           \
    __asm__ volatile(".insn i 0x2b, 0x0, %0, %1, " GPU_STR(IMM)                               \
                     : "=r"(gpu__rd) : "r"((uint32_t)(BASE))); gpu__rd; })

/* ---------------------------------------------------------------------------
 * SFU — programmable piecewise-linear special-function unit (spec 2.3). Same
 * opcode/unit as TLOOKUP (custom-1, ExecUnit::SFU) but funct3 = 0x1 and the
 * immediate is a FUNCTION ID, not a table offset: `rd <- f_fid(rs1)` where
 * `fid = imm12[3:0]` selects one of 16 host-loaded function descriptors.
 * imm12[11:4] must be zero — a nonzero value decodes as an illegal instruction
 * (spec 4.8.3), so FID must stay in [0,15]. No "memory" clobber: like TLOOKUP,
 * this reads the segment-table BRAM, not data memory.
 *
 * The function-ID assignment (spec 2.3.2, locked by tools/sfu_tablegen.py):
 *   0  RAW         — covered by gpu_tlookup(), not by gpu_sfu()/a wrapper here.
 *   1  EXP2NEG     2^-u
 *   2  RECIP       1/x
 *   3  RSQRT       1/sqrt(x)
 *   4  SILU        x * sigmoid(x)
 *   5  GELU        Gaussian error linear unit
 *   6  SIGMOID     1/(1+e^-x)
 *   7  TANH        tanh(x)
 *   8  LOG2        log2(x)
 *   9  SIN         sin(2*pi*x) (input in turns)
 *   10 COS         cos(2*pi*x) (input in turns)
 *   11 RECIP_NORM  1/x, full-precision normalized-pack form (softmax epilog)
 * ------------------------------------------------------------------------- */
#define GPU_SFU_FID_RAW        0
#define GPU_SFU_FID_EXP2NEG    1
#define GPU_SFU_FID_RECIP      2
#define GPU_SFU_FID_RSQRT      3
#define GPU_SFU_FID_SILU       4
#define GPU_SFU_FID_GELU       5
#define GPU_SFU_FID_SIGMOID    6
#define GPU_SFU_FID_TANH       7
#define GPU_SFU_FID_LOG2       8
#define GPU_SFU_FID_SIN        9
#define GPU_SFU_FID_COS        10
#define GPU_SFU_FID_RECIP_NORM 11

/* rd <- f_FID(x). FID must be a compile-time literal in [0,15] (imm12[3:0];
 * imm12[11:4] must be zero or the instruction decodes ILLEGAL). Prefer the
 * named wrappers below unless FID is itself a build-time constant expression
 * from elsewhere. */
#define gpu_sfu(FID, X) ({ uint32_t gpu__rd;                                                  \
    __asm__ volatile(".insn i 0x2b, 0x1, %0, %1, " GPU_STR(FID)                               \
                     : "=r"(gpu__rd) : "r"((uint32_t)(X))); gpu__rd; })

/* EXP2NEG: input u16 U5.11 magnitude in [0,32), computes 2^-u. Output Q0.16. */
GPU_INLINE uint32_t gpu_exp2neg(uint32_t x) { return gpu_sfu(GPU_SFU_FID_EXP2NEG, x); }
/* RECIP: input u32 >= 1. Output Q0.31, 1/x. Loses relative precision on large
 * inputs (fixed output point) — see gpu_recip_norm() for the softmax-safe
 * form. */
GPU_INLINE uint32_t gpu_recip(uint32_t x) { return gpu_sfu(GPU_SFU_FID_RECIP, x); }
/* RSQRT: input u32 >= 1. Output Q0.31, 1/sqrt(x). */
GPU_INLINE uint32_t gpu_rsqrt(uint32_t x) { return gpu_sfu(GPU_SFU_FID_RSQRT, x); }
/* SILU: input signed Q4.11, output signed Q4.11. x * sigmoid(x). */
GPU_INLINE uint32_t gpu_silu(uint32_t x) { return gpu_sfu(GPU_SFU_FID_SILU, x); }
/* GELU: input signed Q4.11, output signed Q4.11. */
GPU_INLINE uint32_t gpu_gelu(uint32_t x) { return gpu_sfu(GPU_SFU_FID_GELU, x); }
/* SIGMOID: input signed Q4.11, output Q0.15. */
GPU_INLINE uint32_t gpu_sigmoid(uint32_t x) { return gpu_sfu(GPU_SFU_FID_SIGMOID, x); }
/* TANH: input signed Q4.11, output signed Q1.14. */
GPU_INLINE uint32_t gpu_tanh(uint32_t x) { return gpu_sfu(GPU_SFU_FID_TANH, x); }
/* LOG2: input u32 >= 1, output unsigned Q5.16, log2(x). */
GPU_INLINE uint32_t gpu_log2(uint32_t x) { return gpu_sfu(GPU_SFU_FID_LOG2, x); }
/* SIN: input Q0.16 turns (0x0000 = 0, 0x10000 wraps to a full turn), output
 * signed Q1.14. */
GPU_INLINE uint32_t gpu_sin(uint32_t x) { return gpu_sfu(GPU_SFU_FID_SIN, x); }
/* COS: input Q0.16 turns, output signed Q1.14. */
GPU_INLINE uint32_t gpu_cos(uint32_t x) { return gpu_sfu(GPU_SFU_FID_COS, x); }
/* RECIP_NORM: input u32 >= 1, output (e<<16)|mantissa in Q0.16 — full relative
 * precision at any input magnitude (bypasses the fixed-point shifter that
 * gpu_recip() uses). This is the standard softmax-denominator path: a plain
 * gpu_recip() on a wide dynamic-range sum loses precision as a row-wide scale
 * error, because its output point is fixed at Q0.31 regardless of the
 * reciprocal's true exponent. */
GPU_INLINE uint32_t gpu_recip_norm(uint32_t x) { return gpu_sfu(GPU_SFU_FID_RECIP_NORM, x); }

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
