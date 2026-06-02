# C (kernel_cc) port of the matmul_shared kernel. Compiles
# kernel_cc/examples/matmul_shared_kernel.c to a RISC-V ELF and runs it through
# the same harness as the assembly matmul_shared, so the two can be A/B
# compared. Skips gracefully if no RISC-V cross-compiler.
# -O1: this kernel is register-bound (8 accumulator tiles + many staging bases).
# At -O2, loop-invariant motion hoists address bases into long-lived registers
# that then spill, and each uniform spill scatters across the 32 per-lane stacks
# (32 cache lines), inflating DRAM traffic. -O1 hoists less and roughly halves the
# gap to the hand-written assembly. See resources/kernel_cc_programming_model.md.
add_gpu_kernel(matmul_shared_cc_kernel OPT -O1
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_shared_kernel.c)

if(NOT TARGET matmul_shared_cc_kernel)
    return()
endif()

add_executable(matmul_shared_cc_bench matmul_shared_cc_bench.cpp)
add_dependencies(matmul_shared_cc_bench matmul_shared_cc_kernel)
target_link_libraries(matmul_shared_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(matmul_shared_cc_bench PRIVATE MATMUL_SHARED_CC_KERNEL_ELF="${matmul_shared_cc_kernel_ELF}")

add_test(NAME matmul_shared_cc_bench COMMAND matmul_shared_cc_bench)
