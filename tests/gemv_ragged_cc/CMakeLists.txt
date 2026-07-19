# C (kernel_cc) ragged-row GEMV -- the warp-divergence demonstration workload
# (project-plans/gently-forking-fjord.md Phase 6). Compiles
# kernel_cc/examples/gemv_ragged_kernel.c (through the divergence
# instrumentation pass, AddGpuKernel.cmake) to a RISC-V ELF and runs it
# through the same harness style as gemv_cc, asserting both output
# correctness and the warp-divergence observability counters. Skips
# gracefully if no RISC-V cross-compiler is found.
add_gpu_kernel(gemv_ragged_cc_kernel SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/gemv_ragged_kernel.c)

if(NOT TARGET gemv_ragged_cc_kernel)
    return()
endif()

add_executable(gemv_ragged_cc_bench gemv_ragged_cc_bench.cpp)
add_dependencies(gemv_ragged_cc_bench gemv_ragged_cc_kernel)
target_link_libraries(gemv_ragged_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(gemv_ragged_cc_bench PRIVATE GEMV_RAGGED_CC_KERNEL_ELF="${gemv_ragged_cc_kernel_ELF}")

add_test(NAME gemv_ragged_cc_bench COMMAND gemv_ragged_cc_bench)
