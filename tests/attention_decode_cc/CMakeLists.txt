# C (kernel_cc) attention_decode kernel: variable-T single-row decode attention
# for ALL heads of one layer (head_dim=64, T_MAX=96) -- Phase 2 of
# project-plans/quietly-caching-heron.md. Q from the step's qkv row, K/V from the
# PINNED KV cache (gpt2_decode_layout.h). Bit-identical to the last-row slice of
# tools/gpt2_model.py `_attention_fixed` at grown length T_cur.
#
# TWO ELFs from one source: the real GPT-2 config (AD_N_HEAD=12, the default) and
# the synthetic-small CI config (AD_N_HEAD=2 via a DEFINES override of the
# #ifndef-guarded head-count macro). Both share attention_decode_params.h.
#
# INCLUDES: attention_decode_params.h (this dir) is shared by kernel + bench;
# the kernel also reads only compile-time dims (no layout header needed). The
# bench pulls in gpt2_decode_layout.h (tests/gpt2_decode_cc) for the pinned
# cache helpers, which includes gpt2_layout.h (tests/gpt2_prefill_cc).
# Skips gracefully if no RISC-V cross-compiler / python3.
set(_ad_examples ${CMAKE_SOURCE_DIR}/kernel_cc/examples)

add_gpu_kernel(attention_decode_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${_ad_examples}/attention_decode_kernel.c)
add_gpu_kernel(attention_decode_synth_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES AD_N_HEAD=2u
    SOURCES ${_ad_examples}/attention_decode_kernel.c)

if(NOT TARGET attention_decode_cc_kernel)
    return()
endif()

add_executable(attention_decode_cc_bench attention_decode_cc_bench.cpp)
add_dependencies(attention_decode_cc_bench
    attention_decode_cc_kernel
    attention_decode_synth_cc_kernel)
target_link_libraries(attention_decode_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(attention_decode_cc_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/tests/gpt2_decode_cc
    ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc)
target_compile_definitions(attention_decode_cc_bench PRIVATE
    ATTENTION_DECODE_REAL_ELF="${attention_decode_cc_kernel_ELF}"
    ATTENTION_DECODE_SYNTH_ELF="${attention_decode_synth_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

# Synthetic bench (default, CI): bit-exact vs the in-C++ golden across the
# T_cur x head-count x warp-count matrix (default 8 warps + adversarial 3).
add_test(NAME attention_decode_cc_bench COMMAND attention_decode_cc_bench)
# Adversarial num_warps=2: 12 heads over 2 warps is 6 waves (and the 2-head
# synth config is exactly one head per warp) -- exercises the guarded-wave
# barrier discipline at a different wave count.
add_test(NAME attention_decode_cc_bench_w2 COMMAND attention_decode_cc_bench --num-warps=2)
