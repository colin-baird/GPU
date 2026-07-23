# C (kernel_cc) softmax_causal kernel: the in-kernel CAUSAL softmax epilog for
# GPT-2 attention -- Phase 2b of project-plans/precious-tumbling-melody.md.
# int32 [T][T] scores -> max-scaled int8 P (masked entries 0) + int32 row
# denominators, bit-identical to tools/gpt2_model.py `_attention_fixed`'s
# softmax steps. The P.V + RECIP_NORM normalization belongs to Phase 2c.
#
# INCLUDES: softmax_causal_params.h is a shared dims/constants header included by
# both the kernel and the bench (softmax_causal_cc_bench.cpp), so they cannot
# drift; add this directory to the kernel's include path.
# Skips gracefully if no RISC-V cross-compiler / python3.
add_gpu_kernel(softmax_causal_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/softmax_causal_kernel.c)

if(NOT TARGET softmax_causal_cc_kernel)
    return()
endif()

add_executable(softmax_causal_cc_bench softmax_causal_cc_bench.cpp)
add_dependencies(softmax_causal_cc_bench softmax_causal_cc_kernel)
target_link_libraries(softmax_causal_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(softmax_causal_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(softmax_causal_cc_bench PRIVATE
    SOFTMAX_CAUSAL_KERNEL_ELF="${softmax_causal_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

# Synthetic bench (default, CI): bit-exact vs the in-C++ golden across five
# adversarial score-row families.
add_test(NAME softmax_causal_cc_bench COMMAND softmax_causal_cc_bench)
# Adversarial num_warps=3: 64 rows over 3 warps is an uneven per-warp wave
# distribution (22/21/21) that exercises the guarded-wave barrier discipline
# (every warp must still execute an identical barrier count).
add_test(NAME softmax_causal_cc_bench_w3 COMMAND softmax_causal_cc_bench --num-warps=3)
