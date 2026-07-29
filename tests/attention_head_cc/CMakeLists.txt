# C (kernel_cc) attention_head kernel: single-head causal attention (T=64,
# head_dim=64), int8 Q/K/V from DRAM -> int8 context -- Phase 2c of
# project-plans/precious-tumbling-melody.md (the attention core; pause point #1).
# Bit-identical to tools/gpt2_model.py `_attention_fixed` (one head).
#
# INCLUDES: attention_head_params.h is a shared dims/constants/SMEM-map header
# included by the kernel AND the bench, so they cannot drift; add this directory
# to every kernel's include path. The two ablation variants are thin wrappers
# that #define a compile-time flag (resolved via the params header's #ifndef
# guard) and #include kernel_cc/examples/attention_head_kernel.c, so they also
# need the examples dir on the include path.
# Skips gracefully if no RISC-V cross-compiler / python3.
set(_attn_examples ${CMAKE_SOURCE_DIR}/kernel_cc/examples)

add_gpu_kernel(attention_head_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${_attn_examples}/attention_head_kernel.c)
add_gpu_kernel(attention_head_stageonly_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${_attn_examples}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/attention_head_stageonly_kernel.c)
add_gpu_kernel(attention_head_notranspose_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${_attn_examples}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/attention_head_notranspose_kernel.c)

if(NOT TARGET attention_head_cc_kernel)
    return()
endif()

add_executable(attention_head_cc_bench attention_head_cc_bench.cpp)
add_dependencies(attention_head_cc_bench
    attention_head_cc_kernel
    attention_head_stageonly_cc_kernel
    attention_head_notranspose_cc_kernel
    # --decomposed A/B arm (project-plans/firmly-braiding-finch.md Phase 3):
    # the same S / softmax / P.V / ctx-epilog launch chain the prefill chain
    # takes at T > 64, driven here at the T=64 oracle shape.
    matmul_shared_cc_kernel
    softmax_causal_cc_kernel
    attn_ctx_epilog_cc_kernel)
target_link_libraries(attention_head_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(attention_head_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(attention_head_cc_bench PRIVATE
    ATTENTION_HEAD_KERNEL_ELF="${attention_head_cc_kernel_ELF}"
    ATTENTION_HEAD_STAGEONLY_ELF="${attention_head_stageonly_cc_kernel_ELF}"
    ATTENTION_HEAD_NOTRANSPOSE_ELF="${attention_head_notranspose_cc_kernel_ELF}"
    MATMUL_SHARED_ELF="${matmul_shared_cc_kernel_ELF}"
    SOFTMAX_CAUSAL_ELF="${softmax_causal_cc_kernel_ELF}"
    ATTN_CTX_EPILOG_ELF="${attn_ctx_epilog_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

# Real mode (--real) needs the GPT-2 memory map (tests/gpt2_prefill_cc) and, when
# present, the generated manifest offsets. Both optional: without the manifest
# the bench still builds and --real SKIPs at runtime.
set(_gpt2_artifacts_dir ${CMAKE_SOURCE_DIR}/models/gpt2/artifacts)
target_include_directories(attention_head_cc_bench PRIVATE
    ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc)
target_compile_definitions(attention_head_cc_bench PRIVATE
    GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")
if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
    target_include_directories(attention_head_cc_bench PRIVATE ${_gpt2_artifacts_dir})
    target_compile_definitions(attention_head_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
endif()

# Synthetic bench (default, CI): bit-exact vs the in-C++ golden + the
# pause-point-#1 K-transpose measurement (full / staging-only / no-transpose).
add_test(NAME attention_head_cc_bench COMMAND attention_head_cc_bench)
# Adversarial num_warps=3: 64 rows/super-tiles over 3 warps is an uneven
# per-warp distribution that exercises the guarded-wave / owned-super-tile
# barrier discipline (every warp still executes an identical barrier count).
add_test(NAME attention_head_cc_bench_w3 COMMAND attention_head_cc_bench --num-warps=3)

# Real mode: all 12 layer-0 heads bit-exact vs the Phase-0 golden. SKIPs
# (exit 77) when models/gpt2/artifacts/ is absent.
add_test(NAME attention_head_cc_real COMMAND attention_head_cc_bench --real
         --artifacts-dir=${_gpt2_artifacts_dir})
set_tests_properties(attention_head_cc_real PROPERTIES SKIP_RETURN_CODE 77)

# DECOMPOSED-vs-FUSED A/B at the T=64 oracle shape
# (project-plans/firmly-braiding-finch.md Phase 3). The decomposed arm is what
# T > 64 prefill will run; at T == 64 it exists only to be gated, PER STAGE
# (S / P + padding / den / C2 / ctx), against the reference the fused kernel is
# itself gated against. Always-run synthetic CI + the real 12-head variant.
add_test(NAME attention_head_cc_decomposed COMMAND attention_head_cc_bench --decomposed)
# 4 warps: the S launch's SM tile becomes 32x128 (m_bands 1) -- a different
# tiling of the same shape, still exact.
add_test(NAME attention_head_cc_decomposed_w4
         COMMAND attention_head_cc_bench --decomposed --num-warps=4)
add_test(NAME attention_head_cc_decomposed_real
         COMMAND attention_head_cc_bench --real --decomposed
         --artifacts-dir=${_gpt2_artifacts_dir})
set_tests_properties(attention_head_cc_decomposed_real PROPERTIES SKIP_RETURN_CODE 77)
