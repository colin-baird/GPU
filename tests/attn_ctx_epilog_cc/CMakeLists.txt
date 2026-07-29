# C (kernel_cc) attn_ctx_epilog kernel: the attention context epilog as a
# standalone elementwise launch (per-row RECIP_NORM + per-column requant reading
# the int32 P.V accumulator from DRAM) -- Phase 3 of
# project-plans/firmly-braiding-finch.md. It is the ONE new kernel of the
# decomposed prefill-attention path; the other three stages are existing
# matmul_shared / softmax_causal launches.
#
# INCLUDES: attn_ctx_epilog_params.h (this dir) is shared by the kernel and the
# bench so they cannot drift.
# Skips gracefully if no RISC-V cross-compiler / python3.
#
# ONE ELF. head_dim is architectural (64) and compile-time; the only shape the
# arbitrary-length work varies -- the row count -- is a runtime kernel arg.
add_gpu_kernel(attn_ctx_epilog_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/attn_ctx_epilog_kernel.c)

if(NOT TARGET attn_ctx_epilog_cc_kernel)
    return()
endif()

add_executable(attn_ctx_epilog_cc_bench attn_ctx_epilog_cc_bench.cpp)
add_dependencies(attn_ctx_epilog_cc_bench attn_ctx_epilog_cc_kernel)
target_link_libraries(attn_ctx_epilog_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(attn_ctx_epilog_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(attn_ctx_epilog_cc_bench PRIVATE
    ATTN_CTX_EPILOG_ELF="${attn_ctx_epilog_cc_kernel_ELF}"
    # RECIP_NORM (fid 11) is identical in both images; the bringup image matches
    # what attention_head_cc_bench's synthetic golden uses.
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

# Synthetic CI bench: element-exact vs the single-copy stage golden.
add_test(NAME attn_ctx_epilog_cc_bench COMMAND attn_ctx_epilog_cc_bench)
# Adversarial num_warps=3: 64 rows over 3 warps is an uneven per-warp wave
# distribution, exercising the guarded-wave row bound.
add_test(NAME attn_ctx_epilog_cc_bench_w3 COMMAND attn_ctx_epilog_cc_bench --num-warps=3)
# Row counts below / above the warp count (the num_waves == 1 fast path and a
# multi-wave sweep), and a count that divides neither.
add_test(NAME attn_ctx_epilog_cc_bench_r1 COMMAND attn_ctx_epilog_cc_bench --rows 1)
add_test(NAME attn_ctx_epilog_cc_bench_r13 COMMAND attn_ctx_epilog_cc_bench --rows 13)
add_test(NAME attn_ctx_epilog_cc_bench_r128 COMMAND attn_ctx_epilog_cc_bench --rows 128)
