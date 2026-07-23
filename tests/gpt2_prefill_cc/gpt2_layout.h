/* ============================================================================
 * gpt2_layout.h — Phase-1 GPT-2 prefill memory map (per
 * project-plans/precious-tumbling-melody.md § Phase 1).
 *
 * Dual-language header: #define constants are language-agnostic and the two
 * inline helpers are valid in both gnu11 (the kernel_cc smoke kernels) and
 * gnu++17 (the host bench), so the map and the producer/consumer pattern
 * cannot drift between the RISC-V kernels and their C++ harness.
 *
 * MEMORY MAP (256 MiB external memory for this bench; SimConfig
 * external_memory_size_bytes = GPT2_MEM_BYTES):
 *
 *   [0x00000000, 0x04000000)  LEGACY 64 MB MAP — UNTOUCHED.
 *                             Kernel code (IMEM is separate), bench data
 *                             buffers, kernel .rodata/.data/.bss, and the
 *                             per-lane stacks all live here exactly as before
 *                             (the kernel_cc linker script places .data/stacks
 *                             at [0x03F00000, 0x04000000); __stack_top ==
 *                             0x04000000 and stacks GROW DOWN from it, so the
 *                             artifact region below never collides with them).
 *   [0x04000000, scratch)     ARTIFACT BLOB — gpt2_artifacts.bin loaded here
 *                             via load_data() (164,355,840 bytes of int8
 *                             weights, biases, and (M,s)/LN constants).
 *   [scratch,    256 MiB)     SCRATCH — activation round-trips + smoke-test
 *                             producer/consumer regions. Aligned up to a
 *                             128-byte cache line above the artifact blob.
 *
 * Nothing in the simulator assumes memory ends at 64 MB: the L1 cache and the
 * coalescer are address-agnostic and load_data() bounds-checks against
 * memory().size(). See the Phase-1 hidden-assumption sweep in the plan.
 * ============================================================================ */
#ifndef GPT2_LAYOUT_H
#define GPT2_LAYOUT_H

#include <stdint.h>

/* --- top-level map --------------------------------------------------------- */

/* Total external memory for the GPT-2 prefill bench: 256 MiB = 268,435,456 B. */
#define GPT2_MEM_BYTES        (256u * 1024u * 1024u)

/* First byte above the untouched legacy 64 MB map (== the linker's __stack_top,
 * 0x04000000); the per-lane stacks grow DOWN from here so this base is clear. */
#define GPT2_ARTIFACT_BASE    0x04000000u

/* Size of gpt2_artifacts.bin (must equal GPT2_BIN_BYTES in gpt2_manifest.h;
 * cross-checked at runtime by the artifact-load test when the manifest is
 * present). Hardcoded so this header never hard-requires the generated
 * manifest. */
#define GPT2_ARTIFACT_BYTES   164355840u

/* Scratch begins just above the artifact blob, aligned up to a 128-byte cache
 * line (cache_line_size_bytes default). */
#define GPT2_SCRATCH_BASE     (((GPT2_ARTIFACT_BASE + GPT2_ARTIFACT_BYTES) + 127u) & ~127u)

/* --- static assertions (fit the 256 MiB map) ------------------------------ */

#if defined(__cplusplus)
#define GPT2_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define GPT2_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

GPT2_STATIC_ASSERT(GPT2_ARTIFACT_BASE == 64u * 1024u * 1024u,
                   "artifact base must sit exactly at the 64 MB legacy boundary");
GPT2_STATIC_ASSERT((uint64_t)GPT2_ARTIFACT_BASE + GPT2_ARTIFACT_BYTES <= GPT2_MEM_BYTES,
                   "artifact blob overruns 256 MiB");
GPT2_STATIC_ASSERT(GPT2_SCRATCH_BASE >= GPT2_ARTIFACT_BASE + GPT2_ARTIFACT_BYTES,
                   "scratch base must sit above the artifact blob");
GPT2_STATIC_ASSERT(GPT2_SCRATCH_BASE < GPT2_MEM_BYTES,
                   "scratch base overruns 256 MiB");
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
