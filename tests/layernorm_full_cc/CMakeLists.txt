# C (kernel_cc) layernorm_full kernel: mean-subtracted LayerNorm with
# per-channel gamma/beta fold, int16 in / int8 out -- Phase 2a of
# project-plans/precious-tumbling-melody.md and the FIRST kernel to compute real
# GPT-2 math (bit-identical to tools/gpt2_model.py `_ln_apply`, dyn=False).
#
# INCLUDES: layernorm_full_params.h is a shared dims/shift/FID header included by
# both the kernel and the bench (layernorm_full_cc_bench.cpp), so they cannot
# drift; add this directory to the kernel's include path.
# Skips gracefully if no RISC-V cross-compiler / python3.
#
# ONE ELF PER WIDTH. The token-row count is a RUNTIME kernel value (packed into
# the high half of arg4; see layernorm_full_params.h), so the single-token decode
# build and the batched-decode B-row builds that used to be separate LN_TOKENS
# DEFINES variants are gone — this one ELF serves every row count. The
# fixed-wave structure keeps the barrier count uniform at any row count
# (num_waves = ceil(rows/num_warps); every resident warp crosses both barriers of
# every wave, only warps owning a live token do work). The bench exercises the
# row counts through --rows N.
add_gpu_kernel(layernorm_full_cc_kernel INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_full_kernel.c)

if(NOT TARGET layernorm_full_cc_kernel)
    return()
endif()

add_executable(layernorm_full_cc_bench layernorm_full_cc_bench.cpp)
add_dependencies(layernorm_full_cc_bench layernorm_full_cc_kernel)
target_link_libraries(layernorm_full_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(layernorm_full_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(layernorm_full_cc_bench PRIVATE
    LAYERNORM_FULL_KERNEL_ELF="${layernorm_full_cc_kernel_ELF}"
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
# Single-token (1-row) decode row count: only warp 0 owns the row, but ALL warps
# cross both barriers (num_waves = 1) — the barrier-uniformity check at T=1.
add_test(NAME layernorm_full_cc_bench_t1 COMMAND layernorm_full_cc_bench --t1)
# Batched-decode B-row counts (widely-weaving-wren Phase 0B): the same ELF must
# be bit-exact vs the same golden at B rows.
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
