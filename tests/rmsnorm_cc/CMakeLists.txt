# C (kernel_cc) RMSNorm kernel — the SFU compiled-C demonstration bench for
# RSQRT on an IN-KERNEL sum of squares. Compiles the co-located rmsnorm_kernel.c
# to a RISC-V ELF (through the divergence pass) and runs it through a bit-exact
# SFU harness. Skips gracefully if no RISC-V cross-compiler / python3.
add_gpu_kernel(rmsnorm_cc_kernel SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/rmsnorm_kernel.c)

if(NOT TARGET rmsnorm_cc_kernel)
    return()
endif()

add_executable(rmsnorm_cc_bench rmsnorm_cc_bench.cpp)
add_dependencies(rmsnorm_cc_bench rmsnorm_cc_kernel)
target_link_libraries(rmsnorm_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(rmsnorm_cc_bench PRIVATE
    RMSNORM_CC_KERNEL_ELF="${rmsnorm_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

add_test(NAME rmsnorm_cc_bench COMMAND rmsnorm_cc_bench)
