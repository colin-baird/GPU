# C (kernel_cc) port of the fused_linear_activation kernel. Compiles
# kernel_cc/examples/fused_linear_activation_kernel.c to a RISC-V ELF (through
# the spill-interleave + divergence passes) and runs it through the same
# bit-exact SFU harness as the assembly fused_linear_activation, so the two can
# be A/B compared. Skips gracefully if no RISC-V cross-compiler / python3.
# -O2 (default): compute-bound (tensor-core fed body + SFU epilog), same shape
# as gemv_cc; it compiles with zero stack spills.
# REQUIRE_SPILL_INTERLEAVE: no address-taken locals, so the spill-interleave
# pass runs cleanly (no bail) today; --require makes any future edit that trips
# a bail fail the build loudly rather than silently regress to scattered spills.
add_gpu_kernel(fused_linear_activation_cc_kernel REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/fused_linear_activation_kernel.c)

if(NOT TARGET fused_linear_activation_cc_kernel)
    return()
endif()

add_executable(fused_linear_activation_cc_bench fused_linear_activation_cc_bench.cpp)
add_dependencies(fused_linear_activation_cc_bench fused_linear_activation_cc_kernel)
target_link_libraries(fused_linear_activation_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(fused_linear_activation_cc_bench PRIVATE
    FUSED_LINEAR_ACTIVATION_KERNEL_ELF="${fused_linear_activation_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

add_test(NAME fused_linear_activation_cc_bench COMMAND fused_linear_activation_cc_bench)
