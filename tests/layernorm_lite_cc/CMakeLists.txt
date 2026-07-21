# C (kernel_cc) port of the layernorm_lite kernel. Compiles
# kernel_cc/examples/layernorm_lite_kernel.c to a RISC-V ELF (through the
# divergence pass) and runs it through the same bit-exact SFU harness as the
# assembly layernorm_lite, so the two can be A/B compared. Skips gracefully if
# no RISC-V cross-compiler / python3.
add_gpu_kernel(layernorm_lite_cc_kernel SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_lite_kernel.c
               REQUIRE_SPILL_INTERLEAVE)

if(NOT TARGET layernorm_lite_cc_kernel)
    return()
endif()

add_executable(layernorm_lite_cc_bench layernorm_lite_cc_bench.cpp)
add_dependencies(layernorm_lite_cc_bench layernorm_lite_cc_kernel)
target_link_libraries(layernorm_lite_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(layernorm_lite_cc_bench PRIVATE
    LAYERNORM_LITE_CC_KERNEL_ELF="${layernorm_lite_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

add_test(NAME layernorm_lite_cc_bench COMMAND layernorm_lite_cc_bench)
