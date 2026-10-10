/* ============================================================================
 * gpu_memory_map.h — the kernel_cc runtime's data-memory map, in one place.
 *
 * The SAME values feed the linker script: the top-level CMakeLists reads the
 * `#define`s below out of this file and substitutes them into
 * gpu_kernel.ld.in, so the runtime region the kernels are linked against and
 * the region the host benches keep clear of can never disagree. Host-side
 * C++ includes this header directly (it is macros only, no RISC-V content).
 *
 * Map (resources/kernel_cc_programming_model.md § Memory model and ABI):
 *
 *   DMEM [GPU_KERNEL_RUNTIME_BASE, GPU_STACK_BOTTOM)   .rodata/.data/.bss
 *   DMEM [GPU_STACK_BOTTOM,        GPU_STACK_TOP)      per-gwarp stacks
 *
 * The stack region holds GPU_STACK_GWARP_BLOCKS blocks of GPU_STACK_BLOCK_BYTES,
 * one per SM-global warp index gwarp = sm_id*num_warps + warp_id (crt0, spec
 * §6.8): 64 blocks cover the largest machine the RTL elaborates (8 SMs × 8
 * warps). crt0's arena guard EBREAKs on a gwarp at or beyond the count, so an
 * over-shaped launch panics instead of running its stack through .bss.
 *
 * The interleaved-spill set-skew (crt0, tools/spill_interleave_pass.py) drops
 * gwarp g's arena a further g * GPU_STACK_SKEW_BYTES. Keying it on the GLOBAL
 * index keeps the skew monotone across SM boundaries, so no two arenas ever
 * overlap; the last gwarp's window then dips
 * (GPU_STACK_GWARP_BLOCKS - 1) * GPU_STACK_SKEW_BYTES below GPU_STACK_BOTTOM,
 * and the linker keeps the highest kernel-data symbol clear of that dip.
 *
 * GPU_STACK_BLOCK_BYTES and GPU_STACK_SKEW_BYTES are MIRRORED as shift
 * amounts in crt0.S (32768 = 32 lanes x 1 KB per lane, the 1 KB skew) and as
 * STACK_PER_LANE in tools/spill_interleave_pass.py; they are recorded here so
 * the map reads whole, not as tunables.
 *
 * Everything the host stages below GPU_KERNEL_RUNTIME_BASE is bench data; the
 * whole map sits inside the 64 MB default external memory, i.e. inside the
 * first 512 MB pseudo-channel slice, which the multi-SM placement convention
 * maps identically on every SM (spec §6.8).
 * ============================================================================ */
#ifndef GPU_MEMORY_MAP_H
#define GPU_MEMORY_MAP_H

#define GPU_KERNEL_RUNTIME_BASE 0x03D00000u /* .rodata/.data/.bss start         */
#define GPU_STACK_TOP           0x04000000u /* top of the 64 MB default DMEM     */
#define GPU_STACK_GWARP_BLOCKS  64u         /* 8 SMs x 8 warps                   */
#define GPU_STACK_BLOCK_BYTES   32768u      /* 32 lanes x 1 KB per gwarp (crt0)  */
#define GPU_STACK_SKEW_BYTES    1024u       /* per-gwarp set-skew (crt0)         */
#define GPU_STACK_BOTTOM        (GPU_STACK_TOP - GPU_STACK_GWARP_BLOCKS * GPU_STACK_BLOCK_BYTES)

#endif /* GPU_MEMORY_MAP_H */
