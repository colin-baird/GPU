# C (kernel_cc) port of the softmax_row kernel. Compiles
# kernel_cc/examples/softmax_row_kernel.c to a RISC-V ELF (through the
# divergence pass) and runs it through the same bit-exact SFU harness as the
# assembly softmax_row, so the two can be A/B compared. Skips gracefully if no
# RISC-V cross-compiler / python3.
add_gpu_kernel(softmax_row_cc_kernel SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/softmax_row_kernel.c
               REQUIRE_SPILL_INTERLEAVE)

if(NOT TARGET softmax_row_cc_kernel)
    return()
endif()

add_executable(softmax_row_cc_bench softmax_row_cc_bench.cpp)
add_dependencies(softmax_row_cc_bench softmax_row_cc_kernel)
target_link_libraries(softmax_row_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(softmax_row_cc_bench PRIVATE
    SOFTMAX_ROW_CC_KERNEL_ELF="${softmax_row_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

add_test(NAME softmax_row_cc_bench COMMAND softmax_row_cc_bench)
