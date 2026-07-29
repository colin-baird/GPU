# C (kernel_cc) resid_add16 kernel: int16 static residual carry add (V3
# `static16` recipe) -- Phase 3 of project-plans/precious-tumbling-melody.md.
# Bit-identical to the resid16 branch of tools/gpt2_model.py `fixed_forward`.
#
# INCLUDES: resid_add16_params.h (this dir) is shared by the kernel and the
# bench so they cannot drift.
# Skips gracefully if no RISC-V cross-compiler / python3.
#
# ONE ELF PER WIDTH. The row count is a RUNTIME kernel value (packed into the
# high half of arg5; see resid_add16_params.h), so the single-token decode build
# and the batched-decode B-row builds that used to be separate RA_ROWS DEFINES
# variants are gone — this one ELF serves every row count, exercised by the bench
# through --rows N.
add_gpu_kernel(resid_add16_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/resid_add16_kernel.c)

if(NOT TARGET resid_add16_cc_kernel)
    return()
endif()

add_executable(resid_add16_cc_bench resid_add16_cc_bench.cpp)
add_dependencies(resid_add16_cc_bench resid_add16_cc_kernel)
target_link_libraries(resid_add16_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(resid_add16_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(resid_add16_cc_bench PRIVATE
    RESID_ADD16_ELF="${resid_add16_cc_kernel_ELF}")

# Synthetic CI bench (bit-exact vs the in-C++ golden).
add_test(NAME resid_add16_cc_bench COMMAND resid_add16_cc_bench)
# Adversarial num_warps=3: uneven per-warp wave distribution over 64 rows.
add_test(NAME resid_add16_cc_bench_w3 COMMAND resid_add16_cc_bench --num-warps=3)
# Single-token (1-row) decode row count, bit-exact vs the same golden at 1 row.
add_test(NAME resid_add16_cc_bench_t1 COMMAND resid_add16_cc_bench --t1)
# Batched-decode B-row counts (widely-weaving-wren Phase 0B): the same ELF must
# be bit-exact vs the same golden at B rows.
foreach(_b 2 4 8 16)
    add_test(NAME resid_add16_cc_bench_b${_b} COMMAND resid_add16_cc_bench --rows ${_b})
endforeach()
# Adversarial: B=16 rows over 3 warps does NOT divide evenly (waves 6, last wave
# covers rows 15..17 of which only 15 is live) -- the uneven-wave guard check at
# the batched-decode design point.
add_test(NAME resid_add16_cc_bench_b16_w3
         COMMAND resid_add16_cc_bench --rows 16 --num-warps=3)
