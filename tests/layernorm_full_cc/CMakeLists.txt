# C (kernel_cc) layernorm_full kernel: mean-subtracted LayerNorm with
# per-channel gamma/beta fold, int16 in / int8 out -- Phase 2a of
# project-plans/precious-tumbling-melody.md and the FIRST kernel to compute real
# GPT-2 math (bit-identical to tools/gpt2_model.py `_ln_apply`, dyn=False).
#
# INCLUDES: layernorm_full_params.h is a shared dims/shift/FID header included by
# both the kernel and the bench (layernorm_full_cc_bench.cpp), so they cannot
# drift; add this directory to the kernel's include path.
# Skips gracefully if no RISC-V cross-compiler / python3.
add_gpu_kernel(layernorm_full_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_full_kernel.c)
# Single-token (1-row) decode variant: same source, LN_TOKENS overridden to 1 via
# DEFINES (project-plans/quietly-caching-heron.md Phase 2). The fixed-wave
# structure keeps the barrier count uniform at T=1 (num_waves = ceil(1/nw) = 1,
# every resident warp crosses both barriers; only warp 0 owns the row). Exercised
# by the same bench under --t1.
add_gpu_kernel(layernorm_full_t1_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_full_kernel.c
    DEFINES LN_TOKENS=1u)
# Batched-decode B-row variants (project-plans/widely-weaving-wren.md Phase 0B):
# same source, LN_TOKENS overridden to B, for the batched-decode stream counts
# B in {2,4,8,16}. The fixed-wave structure keeps the barrier count uniform at
# any B (num_waves = ceil(B/nw), every resident warp crosses both barriers of
# every wave; only warps owning a live token do work). Generated targets
# (literal names, for grep and for the Phase-1 harness's ${<target>_ELF}):
#   layernorm_full_b2_cc_kernel   layernorm_full_b4_cc_kernel
#   layernorm_full_b8_cc_kernel   layernorm_full_b16_cc_kernel
# Exercised by the same bench under --rows B.
set(_ln_batch_targets)
set(_ln_batch_defs)
foreach(_b 2 4 8 16)
    add_gpu_kernel(layernorm_full_b${_b}_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
        SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_full_kernel.c
        DEFINES LN_TOKENS=${_b}u)
    list(APPEND _ln_batch_targets layernorm_full_b${_b}_cc_kernel)
    list(APPEND _ln_batch_defs
        LAYERNORM_FULL_B${_b}_ELF="${layernorm_full_b${_b}_cc_kernel_ELF}")
endforeach()

if(NOT TARGET layernorm_full_cc_kernel)
    return()
endif()

add_executable(layernorm_full_cc_bench layernorm_full_cc_bench.cpp)
add_dependencies(layernorm_full_cc_bench layernorm_full_cc_kernel layernorm_full_t1_cc_kernel
    ${_ln_batch_targets})
target_link_libraries(layernorm_full_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(layernorm_full_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(layernorm_full_cc_bench PRIVATE
    LAYERNORM_FULL_KERNEL_ELF="${layernorm_full_cc_kernel_ELF}"
    LAYERNORM_FULL_T1_ELF="${layernorm_full_t1_cc_kernel_ELF}"
    ${_ln_batch_defs}
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

# Real mode (--real) needs the GPT-2 memory map (tests/gpt2_prefill_cc) and, when
# present, the generated manifest offsets. Both are optional: without the
# manifest the bench still builds and --real SKIPs at runtime.
set(_gpt2_artifacts_dir ${CMAKE_SOURCE_DIR}/models/gpt2/artifacts)
target_include_directories(layernorm_full_cc_bench PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc)
target_compile_definitions(layernorm_full_cc_bench PRIVATE
    GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")
if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
    target_include_directories(layernorm_full_cc_bench PRIVATE ${_gpt2_artifacts_dir})
    target_compile_definitions(layernorm_full_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
endif()

# Synthetic bench (default, CI): bit-exact vs the in-C++ golden.
add_test(NAME layernorm_full_cc_bench COMMAND layernorm_full_cc_bench)
# Adversarial num_warps=3: 64 tokens over 3 warps is an uneven per-warp wave
# distribution (22/21/21) that exercises the guarded-wave barrier discipline
# (every warp must still execute an identical barrier count).
add_test(NAME layernorm_full_cc_bench_w3 COMMAND layernorm_full_cc_bench --num-warps=3)
# Single-token (1-row) decode variant: only warp 0 owns the row, but ALL warps
# cross both barriers (num_waves = 1) — the barrier-uniformity check at T=1.
add_test(NAME layernorm_full_cc_bench_t1 COMMAND layernorm_full_cc_bench --t1)
# Batched-decode B-row variants (widely-weaving-wren Phase 0B): the LN_TOKENS=B
# builds must be bit-exact vs the same golden at B rows.
foreach(_b 2 4 8 16)
    add_test(NAME layernorm_full_cc_bench_b${_b} COMMAND layernorm_full_cc_bench --rows ${_b})
endforeach()
# Adversarial: B=16 tokens over 3 warps is an uneven wave distribution
# (num_waves = 6; the last wave has one live token and two inactive warps that
# must still cross both barriers) -- the barrier-uniformity check at the
# batched-decode design point.
add_test(NAME layernorm_full_cc_bench_b16_w3
         COMMAND layernorm_full_cc_bench --rows 16 --num-warps=3)

# Real mode: layer-0 ln1 on real GPT-2 weights, bit-exact vs the Phase-0 golden.
# SKIPs (exit 77) when models/gpt2/artifacts/ is absent.
add_test(NAME layernorm_full_cc_real COMMAND layernorm_full_cc_bench --real
         --artifacts-dir=${_gpt2_artifacts_dir})
set_tests_properties(layernorm_full_cc_real PROPERTIES SKIP_RETURN_CODE 77)
