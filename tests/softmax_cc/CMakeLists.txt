# C (kernel_cc) row-softmax kernel — the SFU compiled-C demonstration bench for
# EXP2NEG + IN-KERNEL RECIP_NORM. Compiles the co-located softmax_kernel.c to a
# RISC-V ELF (through the divergence pass) and runs it through a bit-exact SFU
# harness. Skips gracefully if no RISC-V cross-compiler / python3.
add_gpu_kernel(softmax_cc_kernel SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/softmax_kernel.c)

if(NOT TARGET softmax_cc_kernel)
    return()
endif()

add_executable(softmax_cc_bench softmax_cc_bench.cpp)
add_dependencies(softmax_cc_bench softmax_cc_kernel)
target_link_libraries(softmax_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(softmax_cc_bench PRIVATE
    SOFTMAX_CC_KERNEL_ELF="${softmax_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

add_test(NAME softmax_cc_bench COMMAND softmax_cc_bench)
