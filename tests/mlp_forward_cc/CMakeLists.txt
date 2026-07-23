# C (kernel_cc) mlp_forward kernel: the project's first end-to-end quantized
# LLM inference chain (embedding gather -> linear+SiLU -> linear -> RMSNorm ->
# logits), per project-plans/calmly-chaining-crane.md. No hand-written .S twin
# -- C-primary policy, and this bench is itself the composition test.
# INCLUDES: mlp_forward_params.h is a shared dims/shifts/layout header included
# by both this kernel and the bench (mlp_forward_cc_bench.cpp), so they cannot
# drift; add this directory to the kernel's include path.
# Skips gracefully if no RISC-V cross-compiler / python3.
add_gpu_kernel(mlp_forward_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/mlp_forward_kernel.c)

if(NOT TARGET mlp_forward_cc_kernel)
    return()
endif()

add_executable(mlp_forward_cc_bench mlp_forward_cc_bench.cpp)
add_dependencies(mlp_forward_cc_bench mlp_forward_cc_kernel)
target_link_libraries(mlp_forward_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(mlp_forward_cc_bench PRIVATE
    MLP_FORWARD_KERNEL_ELF="${mlp_forward_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

add_test(NAME mlp_forward_cc_bench COMMAND mlp_forward_cc_bench)
# num_warps=3 is the adversarial partitioning case: the gather guard goes
# lane-divergent (half-warps straddle the token bound) and every layer's band
# count is a non-multiple of the warp count (unequal per-warp trip counts),
# so this single extra configuration pins the boundary-only-barrier design.
add_test(NAME mlp_forward_cc_bench_w3 COMMAND mlp_forward_cc_bench --num-warps=3)
