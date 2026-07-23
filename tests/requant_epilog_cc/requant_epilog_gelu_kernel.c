/* requant_epilog_gelu_kernel.c — GELU-mode build of the requant epilog. Thin
 * wrapper that flips the compile-time flag and pulls in the shared kernel body
 * (mirrors the attention_head ablation wrappers). Built as its own ELF; the
 * PLAIN ELF compiles the same source with the flag off. */
#define REQUANT_EPILOG_GELU 1
#include "requant_epilog_kernel.c"
