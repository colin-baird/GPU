# C (kernel_cc) GPT-2 block-0 end-to-end bench, Phase 3 of
# project-plans/precious-tumbling-melody.md: one full transformer block (real
# layer-0 weights) chained as fine-grained host launches via the launch
# sequencer, every stage bit-exact vs its Phase-0 golden.
#
# REUSES the ELFs built by other subdirs (added earlier in the root CMakeLists):
# layernorm_full_cc_kernel, attention_head_cc_kernel, matmul_shared_cc_kernel,
# requant_epilog_{plain,gelu}_cc_kernel, resid_add16_cc_kernel. Real-only: SKIPs
# (exit 77) without models/gpt2/artifacts/, so it builds only when every required
# kernel target exists (a weights-free checkout still configures cleanly).

set(_gpt2_block_needed
    layernorm_full_cc_kernel attention_head_cc_kernel matmul_shared_cc_kernel
    requant_epilog_plain_cc_kernel requant_epilog_gelu_cc_kernel
    resid_add16_cc_kernel)
foreach(_t ${_gpt2_block_needed})
    if(NOT TARGET ${_t})
        message(STATUS "Skipping gpt2_block_cc_bench: kernel target ${_t} not built")
        return()
    endif()
endforeach()

add_executable(gpt2_block_cc_bench gpt2_block_cc_bench.cpp)
add_dependencies(gpt2_block_cc_bench ${_gpt2_block_needed})
target_link_libraries(gpt2_block_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(gpt2_block_cc_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc      # gpt2_layout.h
    ${CMAKE_SOURCE_DIR}/tests/attention_head_cc    # attention_head_params.h
    ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc    # requant_epilog_params.h
    ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc    # layernorm_full_params.h
    ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc)      # resid_add16_params.h
target_compile_definitions(gpt2_block_cc_bench PRIVATE
    LAYERNORM_FULL_ELF="${layernorm_full_cc_kernel_ELF}"
    ATTENTION_HEAD_ELF="${attention_head_cc_kernel_ELF}"
    MATMUL_SHARED_ELF="${matmul_shared_cc_kernel_ELF}"
    REQUANT_PLAIN_ELF="${requant_epilog_plain_cc_kernel_ELF}"
    REQUANT_GELU_ELF="${requant_epilog_gelu_cc_kernel_ELF}"
    RESID_ADD16_ELF="${resid_add16_cc_kernel_ELF}"
    # gpt2 SFU image (fid 5 == gelu_tanh) -- the fc1 GELU stage needs it; the
    # bringup image's exact-gelu fid 5 would NOT match the fixed_forward golden.
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_gpt2_image.bin")

# Real weights + generated manifest are optional: without gpt2_manifest.h the
# bench still builds and SKIPs at runtime (its whole body is GPT2_HAVE_MANIFEST).
set(_gpt2_artifacts_dir ${CMAKE_SOURCE_DIR}/models/gpt2/artifacts)
target_compile_definitions(gpt2_block_cc_bench PRIVATE
    GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")
if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
    target_include_directories(gpt2_block_cc_bench PRIVATE ${_gpt2_artifacts_dir})
    target_compile_definitions(gpt2_block_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
endif()

# Real-only bench: all 13 stages bit-exact vs the Phase-0 goldens. SKIPs (exit
# 77) when models/gpt2/artifacts/ is absent (NOT in the workload script -- it
# needs weights).
add_test(NAME gpt2_block_cc_real COMMAND gpt2_block_cc_bench
         --artifacts-dir=${_gpt2_artifacts_dir})
set_tests_properties(gpt2_block_cc_real PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
