/* ============================================================================
 * gpt2_layout.h — GPT-2 prefill memory map.
 *
 * Dual-language header: #define constants are language-agnostic and the two
 * inline helpers are valid in both gnu11 (the kernel_cc smoke kernels) and
 * gnu++17 (the host bench), so the map and the producer/consumer pattern
 * cannot drift between the RISC-V kernels and their C++ harness.
 *
 * MEMORY MAP (512 MiB external memory for this bench; SimConfig
 * external_memory_size_bytes = GPT2_MEM_BYTES). The map holds, ABOVE the
 * artifact blob, the host-pre-transposed weight matrices for all 12 layers +
 * lm_head, plus the activation / int32-C scratch:
 *
 *   [0x00000000, 0x04000000)  LEGACY 64 MB MAP — UNTOUCHED.
 *                             Kernel code (IMEM is separate), bench data
 *                             buffers, kernel .rodata/.data/.bss, and the
 *                             per-lane stacks all live here (the kernel_cc
 *                             linker script places .data/stacks at
 *                             [GPU_KERNEL_RUNTIME_BASE, GPU_STACK_TOP), see
 *                             kernel_cc/runtime/gpu_memory_map.h; stacks GROW
 *                             DOWN from GPU_STACK_TOP, so the artifact region
 *                             below never collides with them).
 *   [0x04000000, scratch)     ARTIFACT BLOB — gpt2_artifacts.bin loaded here
 *                             via load_data() (164,355,840 bytes of int8
 *                             weights, biases, and (M,s)/LN constants). The
 *                             weights are row-major [out][in] (pack_weight_tiles
 *                             input orientation).
 *   [scratch,    512 MiB)     SCRATCH, two sub-regions bump-allocated by the
 *                             host (see gpt2_prefill_layout.h / gpt2_block_layout.h):
 *
 *       (a) TRANSPOSED-WEIGHTS region. The host pre-transposes every matmul B
 *           operand from the blob's [out][in] to row-major [in][out] once at
 *           load time (matmul_shared reads B as plain row-major [K][N]). For the
 *           full prefill this is 12 layers x (qkv 1.7 + proj 0.6 + fc1 2.3 +
 *           fc2 2.3 MB) ~= 81 MB, plus lm_head 768 x 50304 ~= 38.6 MB, ~118 MB
 *           total. This host-side transposition is ONE-TIME weight prep (the
 *           real system's HPS DMA analog), NOT simulated fabric traffic.
 *
 *       (b) ACTIVATION / SCRATCH region. int16 residual ping-pong, int8 stage
 *           buffers, and int32 C accumulator buffers (the lm_head C is the
 *           biggest single buffer: 64 x 50304 x 4 ~= 12.9 MB).
 *
 * The DE-10 Nano DDR3 model channel is 1 GiB, so 512 MiB is comfortable.
 *
 * Nothing in the simulator assumes memory ends at 64 MB: the L1 cache and
 * the coalescer are address-agnostic and load_data() bounds-checks against
 * memory().size().
 * ============================================================================ */
#ifndef GPT2_LAYOUT_H
#define GPT2_LAYOUT_H

#include <stdint.h>

/* --- top-level map --------------------------------------------------------- */

/* Total external memory for the GPT-2 prefill bench: 512 MiB = 536,870,912 B.
 * (The full 12-layer transposed-weights + lm_head residency needs this
 * headroom.) */
#define GPT2_MEM_BYTES        (512u * 1024u * 1024u)

/* First byte above the untouched legacy 64 MB map (== the linker's __stack_top,
 * 0x04000000); the per-lane stacks grow DOWN from here so this base is clear. */
#define GPT2_ARTIFACT_BASE    0x04000000u

/* Size of gpt2_artifacts.bin (must equal GPT2_BIN_BYTES in gpt2_manifest.h;
 * cross-checked at runtime by the artifact-load test when the manifest is
 * present). Hardcoded so this header never hard-requires the generated
 * manifest. */
#define GPT2_ARTIFACT_BYTES   164355840u

/* MULTI-SM WEIGHT PLACEMENT. The first byte of HBM slice 1: SM address bits
 * [30:29] pick a port-splitter channel at the deployment hbm_ch_sel_lsb (29),
 * so [0x20000000, 0x40000000) is channel 1's lower half. Under the hbm_f2
 * `local` slice map that slice is PRIVATE -- each SM's lives on its own HBM
 * pseudo-channel -- while slice 0 (everything below 512 MB, this map's
 * default home) is ONE pseudo-channel every SM shares (spec 5.6.2, 6.8). A
 * placed chain moves its read-only matmul weights here and the host loads the
 * same bytes into every SM's slice 1 (read-shared replication); a column-
 * parallel matmul's SM reads only its own columns of them, from its own
 * pseudo-channel. The simulator's single functional image stands for every
 * SM's identical copy. */
#define GPT2_WEIGHT_SLICE_BASE 0x20000000u

/* MULTI-SM ATTENTION SLOTS. A multi-SM chain runs attention in SLOT ROUNDS
 * (kernel_cc/include/gpu_slot.h): one head per SM per launch, each SM on its
 * own buffer set in [GPT2_ATTN_SLOT_BASE, GPT2_ATTN_SLOT_END), the rest of
 * HBM slice 1. A slot is written and read by its own SM and the host alone,
 * so the region is private-legal under the `local` slice map, and it sits
 * outside the 512 MiB map so no prefill or KV-cache offset moves. Every
 * multi-SM chain's external memory reaches GPT2_ATTN_SLOT_END (the functional
 * image commits only touched pages). */
#define GPT2_ATTN_SLOT_BASE 0x30000000u
#define GPT2_ATTN_SLOT_END  0x40000000u

/* Scratch begins just above the artifact blob, aligned up to a 128-byte cache
 * line (cache_line_size_bytes default). */
#define GPT2_SCRATCH_BASE     (((GPT2_ARTIFACT_BASE + GPT2_ARTIFACT_BYTES) + 127u) & ~127u)

/* --- static assertions (fit the 512 MiB map) ------------------------------ */

#if defined(__cplusplus)
#define GPT2_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define GPT2_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

GPT2_STATIC_ASSERT(GPT2_ARTIFACT_BASE == 64u * 1024u * 1024u,
                   "artifact base must sit exactly at the 64 MB legacy boundary");
GPT2_STATIC_ASSERT((uint64_t)GPT2_ARTIFACT_BASE + GPT2_ARTIFACT_BYTES <= GPT2_MEM_BYTES,
                   "artifact blob overruns 512 MiB");
GPT2_STATIC_ASSERT(GPT2_SCRATCH_BASE >= GPT2_ARTIFACT_BASE + GPT2_ARTIFACT_BYTES,
                   "scratch base must sit above the artifact blob");
GPT2_STATIC_ASSERT(GPT2_SCRATCH_BASE < GPT2_MEM_BYTES,
                   "scratch base overruns 512 MiB");
GPT2_STATIC_ASSERT((GPT2_SCRATCH_BASE & 127u) == 0u,
                   "scratch base must be 128-byte aligned");

/* --- smoke-test regions (producer/consumer plumbing fixtures) -------------- */

/* Producer writes its pattern at the base of scratch; consumer writes its
 * transformed pattern + per-warp completion flags 64 KB higher (clear of the
 * producer region, which is at most 2 * MAX_WARPS * 32 words = 2 KB). */
#define GPT2_SMOKE_PRODUCER_BASE  GPT2_SCRATCH_BASE
#define GPT2_SMOKE_CONSUMER_BASE  (GPT2_SCRATCH_BASE + 0x10000u)
/* Per-lane verification status region (0 == pass); the host asserts all-zero.
 * This is how the consumer's in-kernel verification is surfaced (see the
 * consumer kernel / bench for why a per-lane DATA panic is impossible under the
 * divergence pass). */
#define GPT2_SMOKE_STATUS_BASE    (GPT2_SMOKE_CONSUMER_BASE + 0x8000u)
#define GPT2_SMOKE_SEED           0x5A5A1234u
/* Per-warp completion flag written by the consumer (low byte carries warp id). */
#define GPT2_SMOKE_FLAG_MAGIC     0xC0FFEE00u
/* Diagnostic stamped into a lane's status word when its readback mismatches. */
#define GPT2_SMOKE_STATUS_BAD     0xBAD00000u

/* --- shared pattern generator --------------------------------------------- */

/* Distinctive per-(warp,lane) word derived from a seed. Bit-identical in the
 * kernel and the host so the host can predict every word the producer wrote
 * and every word the consumer transformed. Pure uint32_t wrapping arithmetic. */
static inline uint32_t gpt2_smoke_pattern(uint32_t seed, uint32_t warp, uint32_t lane) {
    uint32_t v = seed * 2654435761u + warp * 2246822519u;
    v ^= lane * 3266489917u;
    v = (v << 13) | (v >> 19);
    return v ^ 0x9E3779B9u;
}

/* The consumer's transform applied to the producer's pattern (also bit-identical
 * on both sides). */
static inline uint32_t gpt2_smoke_transform(uint32_t pattern, uint32_t seed) {
    return pattern + seed;
}

#endif /* GPT2_LAYOUT_H */
