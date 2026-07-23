/* Ablation build: staging-only WITHOUT the K-transpose (K staged V-style).
 * Isolates the K-transpose premium against attention_head_stageonly_kernel.c
 * (same work minus the transpose). NOT valid attention — measurement only.
 * See attention_head_params.h. */
#define ATTN_STAGE_ONLY 1
#define ATTN_NO_TRANSPOSE 1
#include "attention_head_kernel.c"
