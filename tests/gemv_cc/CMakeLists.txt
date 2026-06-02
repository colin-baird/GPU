# C (kernel_cc) port of the gemv kernel. Compiles kernel_cc/examples/gemv_kernel.c
# to a RISC-V ELF and runs it through the same harness as the assembly gemv, so
# the two can be A/B compared. Skips gracefully if no RISC-V cross-compiler.
add_gpu_kernel(gemv_cc_kernel SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/gemv_kernel.c)

if(NOT TARGET gemv_cc_kernel)
    return()
endif()

add_executable(gemv_cc_bench gemv_cc_bench.cpp)
add_dependencies(gemv_cc_bench gemv_cc_kernel)
target_link_libraries(gemv_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(gemv_cc_bench PRIVATE GEMV_CC_KERNEL_ELF="${gemv_cc_kernel_ELF}")

add_test(NAME gemv_cc_bench COMMAND gemv_cc_bench)
