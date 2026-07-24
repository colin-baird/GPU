# C (kernel_cc) requant_epilog kernel: int32-accumulator -> int8 requant epilog
# for a projection matmul -- Phase 3 of project-plans/precious-tumbling-melody.md.
# Two COMPILE-TIME modes built as two ELFs (PLAIN + GELU); the GELU build is a
# thin wrapper that flips REQUANT_EPILOG_GELU and #includes the shared kernel
# body (mirrors the attention_head ablation wrappers).
#
# INCLUDES: requant_epilog_params.h (this dir) is shared by the kernel and the
# bench so they cannot drift; the kernel also needs the examples dir for the
# GELU wrapper's #include of requant_epilog_kernel.c.
# Skips gracefully if no RISC-V cross-compiler / python3.
set(_rq_examples ${CMAKE_SOURCE_DIR}/kernel_cc/examples)

add_gpu_kernel(requant_epilog_plain_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${_rq_examples}/requant_epilog_kernel.c)
add_gpu_kernel(requant_epilog_gelu_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${_rq_examples}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/requant_epilog_gelu_kernel.c)
# Single-token (1-row) decode variants: same sources, RQ_ROWS overridden to 1 via
# DEFINES (project-plans/quietly-caching-heron.md Phase 2). Both modes so decode's
# qkv/proj/fc2 (PLAIN) and fc1 (GELU) requants have a 1-row build. Exercised by
# the same bench under --t1.
add_gpu_kernel(requant_epilog_plain_t1_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${_rq_examples}/requant_epilog_kernel.c
    DEFINES RQ_ROWS=1u)
add_gpu_kernel(requant_epilog_gelu_t1_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${_rq_examples}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/requant_epilog_gelu_kernel.c
    DEFINES RQ_ROWS=1u)

if(NOT TARGET requant_epilog_plain_cc_kernel)
    return()
endif()

add_executable(requant_epilog_cc_bench requant_epilog_cc_bench.cpp)
add_dependencies(requant_epilog_cc_bench
    requant_epilog_plain_cc_kernel requant_epilog_gelu_cc_kernel
    requant_epilog_plain_t1_cc_kernel requant_epilog_gelu_t1_cc_kernel)
target_link_libraries(requant_epilog_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(requant_epilog_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(requant_epilog_cc_bench PRIVATE
    REQUANT_EPILOG_PLAIN_ELF="${requant_epilog_plain_cc_kernel_ELF}"
    REQUANT_EPILOG_GELU_ELF="${requant_epilog_gelu_cc_kernel_ELF}"
    REQUANT_EPILOG_PLAIN_T1_ELF="${requant_epilog_plain_t1_cc_kernel_ELF}"
    REQUANT_EPILOG_GELU_T1_ELF="${requant_epilog_gelu_t1_cc_kernel_ELF}"
    # The gpt2 SFU image (fid 5 == gelu_tanh) -- the bringup image's fid 5 is the
    # EXACT gelu and would not match the fixed_forward golden.
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_gpt2_image.bin")

# Synthetic CI bench (both modes bit-exact vs the in-C++ golden).
add_test(NAME requant_epilog_cc_bench COMMAND requant_epilog_cc_bench)
# Adversarial num_warps=3: 64 rows over 3 warps is an uneven per-warp wave
# distribution that exercises the guarded-wave discipline (no barriers here, so
# trivially uniform, but confirms the guard prunes / stays divergence-free).
add_test(NAME requant_epilog_cc_bench_w3 COMMAND requant_epilog_cc_bench --num-warps=3)
# Single-token (1-row) decode variant, both modes bit-exact vs the same golden.
add_test(NAME requant_epilog_cc_bench_t1 COMMAND requant_epilog_cc_bench --t1)
