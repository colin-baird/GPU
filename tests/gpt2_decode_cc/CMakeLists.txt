# GPT-2 autoregressive decode + KV cache, Phase 1
# (project-plans/quietly-caching-heron.md): the KV-cache memory map
# (gpt2_decode_layout.h) + host decode-loop harness. NO new kernels -- the bench
# drives the shared prefill chain (tests/gpt2_prefill_cc/gpt2_prefill_chain.h)
# with a post-qkv hook to harvest K/V into the cache, and reuses the block-stage
# ELFs (layernorm_full / attention_head / matmul_shared / requant_epilog /
# resid_add16) plus the synthetic-small variant ELFs built by gpt2_prefill_cc.
# Added after those subdirs in the top-level CMakeLists so their ELF targets
# exist. A weights-free checkout still configures + runs the synth CI bench;
# --real SKIPs at runtime.

set(_gpt2_artifacts_dir ${CMAKE_SOURCE_DIR}/models/gpt2/artifacts)

set(_gpt2_decode_needed
    layernorm_full_cc_kernel attention_head_cc_kernel matmul_shared_cc_kernel
    requant_epilog_plain_cc_kernel requant_epilog_gelu_cc_kernel
    resid_add16_cc_kernel layernorm_full_synth_cc_kernel resid_add16_synth_cc_kernel)
set(_gpt2_decode_ok TRUE)
foreach(_t ${_gpt2_decode_needed})
    if(NOT TARGET ${_t})
        message(STATUS "Skipping gpt2_decode_cc_bench: kernel target ${_t} not built")
        set(_gpt2_decode_ok FALSE)
    endif()
endforeach()

if(_gpt2_decode_ok)
    add_executable(gpt2_decode_cc_bench gpt2_decode_cc_bench.cpp)
    add_dependencies(gpt2_decode_cc_bench ${_gpt2_decode_needed})
    target_link_libraries(gpt2_decode_cc_bench PRIVATE gpu_sim_lib)
    target_include_directories(gpt2_decode_cc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_head_cc
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc)
    target_compile_definitions(gpt2_decode_cc_bench PRIVATE
        LAYERNORM_FULL_ELF="${layernorm_full_cc_kernel_ELF}"
        ATTENTION_HEAD_ELF="${attention_head_cc_kernel_ELF}"
        MATMUL_SHARED_ELF="${matmul_shared_cc_kernel_ELF}"
        REQUANT_PLAIN_ELF="${requant_epilog_plain_cc_kernel_ELF}"
        REQUANT_GELU_ELF="${requant_epilog_gelu_cc_kernel_ELF}"
        RESID_ADD16_ELF="${resid_add16_cc_kernel_ELF}"
        LAYERNORM_FULL_SYNTH_ELF="${layernorm_full_synth_cc_kernel_ELF}"
        RESID_ADD16_SYNTH_ELF="${resid_add16_synth_cc_kernel_ELF}"
        SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_gpt2_image.bin"
        GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")
    if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
        target_include_directories(gpt2_decode_cc_bench PRIVATE ${_gpt2_artifacts_dir})
        target_compile_definitions(gpt2_decode_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
    endif()

    # Synthetic-small KV-init + decode-loop skeleton, always runs (no weights).
    # d_model=128 (2 heads) -> matmul_shared's N%(32*n_blocks) tiling supports
    # {1,2,4,8} warps but NOT 3, so the adversarial variant uses 2 warps (n_blocks
    # 2 vs 4), mirroring gpt2_prefill_cc_synth_w2.
    add_test(NAME gpt2_decode_kvinit_synth COMMAND gpt2_decode_cc_bench)
    add_test(NAME gpt2_decode_kvinit_synth_w2 COMMAND gpt2_decode_cc_bench --num-warps=2)

    # Real 12-layer KV-init: opt-in, SKIPs (exit 77) without models/gpt2/artifacts/.
    # Runs the prefill chain (minus lm_head) and verifies the harvested K/V cache
    # bit-exact vs the blkL_qkv goldens.
    add_test(NAME gpt2_decode_kvinit_real COMMAND gpt2_decode_cc_bench --real
             --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_decode_kvinit_real PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
