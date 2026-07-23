/* Ablation build: staging-only (Q+K+V stage WITH K-transpose, then exit).
 * Pause-point-#1 measurement variant — see attention_head_params.h. The real
 * kernel body lives in kernel_cc/examples/attention_head_kernel.c; this wrapper
 * only flips the compile-time flag (resolved via the #ifndef guard in the params
 * header) before including it. */
#define ATTN_STAGE_ONLY 1
#include "attention_head_kernel.c"
