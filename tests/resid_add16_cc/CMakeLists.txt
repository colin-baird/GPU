# C (kernel_cc) resid_add16 kernel: int16 static residual carry add (V3
# `static16` recipe) -- Phase 3 of project-plans/precious-tumbling-melody.md.
# Bit-identical to the resid16 branch of tools/gpt2_model.py `fixed_forward`.
#
# INCLUDES: resid_add16_params.h (this dir) is shared by the kernel and the
# bench so they cannot drift.
# Skips gracefully if no RISC-V cross-compiler / python3.
add_gpu_kernel(resid_add16_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/resid_add16_kernel.c)
# Single-token (1-row) decode variant: same source, RA_ROWS overridden to 1 via
# DEFINES (project-plans/quietly-caching-heron.md Phase 2). Exercised by the same
# bench under --t1.
add_gpu_kernel(resid_add16_t1_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/resid_add16_kernel.c
    DEFINES RA_ROWS=1u)
# Batched-decode B-row variants (project-plans/widely-weaving-wren.md Phase 0B):
# same source, RA_ROWS overridden to B, for the batched-decode stream counts
# B in {2,4,8,16}. Generated targets (literal names, for grep and for the
# Phase-1 harness's ${<target>_ELF} lookups):
#   resid_add16_b2_cc_kernel  resid_add16_b4_cc_kernel
#   resid_add16_b8_cc_kernel  resid_add16_b16_cc_kernel
# Exercised by the same bench under --rows B.
set(_ra_batch_targets)
set(_ra_batch_defs)
foreach(_b 2 4 8 16)
    add_gpu_kernel(resid_add16_b${_b}_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
        SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/resid_add16_kernel.c
        DEFINES RA_ROWS=${_b}u)
    list(APPEND _ra_batch_targets resid_add16_b${_b}_cc_kernel)
    list(APPEND _ra_batch_defs
        RESID_ADD16_B${_b}_ELF="${resid_add16_b${_b}_cc_kernel_ELF}")
endforeach()

if(NOT TARGET resid_add16_cc_kernel)
    return()
endif()

add_executable(resid_add16_cc_bench resid_add16_cc_bench.cpp)
add_dependencies(resid_add16_cc_bench resid_add16_cc_kernel resid_add16_t1_cc_kernel
    ${_ra_batch_targets})
target_link_libraries(resid_add16_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(resid_add16_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(resid_add16_cc_bench PRIVATE
    RESID_ADD16_ELF="${resid_add16_cc_kernel_ELF}"
    RESID_ADD16_T1_ELF="${resid_add16_t1_cc_kernel_ELF}"
    ${_ra_batch_defs})

# Synthetic CI bench (bit-exact vs the in-C++ golden).
add_test(NAME resid_add16_cc_bench COMMAND resid_add16_cc_bench)
# Adversarial num_warps=3: uneven per-warp wave distribution over 64 rows.
add_test(NAME resid_add16_cc_bench_w3 COMMAND resid_add16_cc_bench --num-warps=3)
# Single-token (1-row) decode variant, bit-exact vs the same golden at 1 row.
add_test(NAME resid_add16_cc_bench_t1 COMMAND resid_add16_cc_bench --t1)
# Batched-decode B-row variants (widely-weaving-wren Phase 0B): the RA_ROWS=B
# builds must be bit-exact vs the same golden at B rows.
foreach(_b 2 4 8 16)
    add_test(NAME resid_add16_cc_bench_b${_b} COMMAND resid_add16_cc_bench --rows ${_b})
endforeach()
# Adversarial: B=16 rows over 3 warps does NOT divide evenly (waves 6, last wave
# covers rows 15..17 of which only 15 is live) -- the uneven-wave guard check at
# the batched-decode design point.
add_test(NAME resid_add16_cc_bench_b16_w3
         COMMAND resid_add16_cc_bench --rows 16 --num-warps=3)
