# C (kernel_cc) attention_decode kernel: variable-T single-row decode attention
# for ALL heads of one layer (head_dim=64) -- Phase 2 of
# project-plans/quietly-caching-heron.md. Q from the step's qkv row, K/V from the
# PINNED tile-major KV cache (gpt2_decode_layout.h). Bit-identical to the last-row
# slice of tools/gpt2_model.py `_attention_fixed` at grown length T_cur. The cache
# DEPTH is fully runtime since project-plans/firmly-braiding-finch.md P5 (params-word
# strides + DRAM score/P scratch), so there is no depth axis in the build matrix --
# T_cur is swept by the bench up to the wpe context extent 1024.
#
# FOUR ELFs from one source, two config axes x two arms:
#   head count  -- the real GPT-2 config (AD_N_HEAD=12, the default) and the
#                  synthetic-small CI config (AD_N_HEAD=2 via a DEFINES override
#                  of the #ifndef-guarded head-count macro);
#   arm         -- the single-stream default and the AD_BATCHED build (one launch
#                  = one layer x all heads x all B lockstep decode streams over a
#                  FLATTENED (head, stream) work space;
#                  project-plans/widely-weaving-wren.md Phase 2). B is a RUNTIME
#                  params word, so ONE batched ELF per head count serves every B.
# All four share attention_decode_params.h.
#
# INCLUDES: attention_decode_params.h (this dir) is shared by kernel + bench;
# the kernel also reads only compile-time dims (no layout header needed). The
# bench pulls in gpt2_decode_layout.h (tests/gpt2_decode_cc) for the pinned
# cache helpers, which includes gpt2_layout.h (tests/gpt2_prefill_cc).
# Skips gracefully if no RISC-V cross-compiler / python3.
set(_ad_examples ${CMAKE_SOURCE_DIR}/kernel_cc/examples)

add_gpu_kernel(attention_decode_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${_ad_examples}/attention_decode_kernel.c)
add_gpu_kernel(attention_decode_synth_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES AD_N_HEAD=2u
    SOURCES ${_ad_examples}/attention_decode_kernel.c)
add_gpu_kernel(attention_decode_batch_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES AD_BATCHED=1
    SOURCES ${_ad_examples}/attention_decode_kernel.c)
add_gpu_kernel(attention_decode_batch_synth_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES AD_BATCHED=1 AD_N_HEAD=2u
    SOURCES ${_ad_examples}/attention_decode_kernel.c)
# TENSOR arm (project-plans/firmly-braiding-finch.md § "P6 revision"): same
# per-(head, stream) unit and same flattened wave sweep as AD_BATCHED, with both
# matmuls on TMMA in M-padded form. Streams the Kt MIRROR block (params word
# AD_PARAM_KT_BASE) for S = q.Kt and the native V block for ctx = p.V. B is a
# runtime params word here too, so one ELF per head count serves every B.
add_gpu_kernel(attention_decode_tensor_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES AD_TENSOR=1
    SOURCES ${_ad_examples}/attention_decode_kernel.c)
add_gpu_kernel(attention_decode_tensor_synth_cc_kernel
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES AD_TENSOR=1 AD_N_HEAD=2u
    SOURCES ${_ad_examples}/attention_decode_kernel.c)

if(NOT TARGET attention_decode_cc_kernel)
    return()
endif()

add_executable(attention_decode_cc_bench attention_decode_cc_bench.cpp)
add_dependencies(attention_decode_cc_bench
    attention_decode_cc_kernel
    attention_decode_synth_cc_kernel
    attention_decode_batch_cc_kernel
    attention_decode_batch_synth_cc_kernel
    attention_decode_tensor_cc_kernel
    attention_decode_tensor_synth_cc_kernel)
target_link_libraries(attention_decode_cc_bench PRIVATE gpu_sim_lib)
target_include_directories(attention_decode_cc_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/tests/gpt2_decode_cc
    ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc)
target_compile_definitions(attention_decode_cc_bench PRIVATE
    ATTENTION_DECODE_REAL_ELF="${attention_decode_cc_kernel_ELF}"
    ATTENTION_DECODE_SYNTH_ELF="${attention_decode_synth_cc_kernel_ELF}"
    ATTENTION_DECODE_BATCH_ELF="${attention_decode_batch_cc_kernel_ELF}"
    ATTENTION_DECODE_BATCH_SYNTH_ELF="${attention_decode_batch_synth_cc_kernel_ELF}"
    ATTENTION_DECODE_TENSOR_ELF="${attention_decode_tensor_cc_kernel_ELF}"
    ATTENTION_DECODE_TENSOR_SYNTH_ELF="${attention_decode_tensor_synth_cc_kernel_ELF}"
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_bringup_image.bin")

# Synthetic bench (default, CI): bit-exact vs the in-C++ golden across the
# T_cur x head-count x warp-count matrix (T_cur in {1,33,65,96,512,1024}, default
# 8 warps + adversarial 3; each point sizes its own cache for pad16(T_cur)), for
# BOTH arms -- the single-stream kernel and the batched kernel at n_stream in
# {1,2,3}. The batched sweep deliberately includes stream counts whose flattened
# work space (n_head*n_stream) does NOT divide the warp count: 12x3 = 36 over 8
# warps is 5 waves with a 4-warp tail, and 2x3 = 6 over 8 warps is a single
# 2-warp-idle wave.
add_test(NAME attention_decode_cc_bench COMMAND attention_decode_cc_bench)
# Adversarial num_warps=2: 12 heads over 2 warps is 6 waves (and the 2-head
# synth config is exactly one head per warp) -- exercises the guarded-wave
# barrier discipline at a different wave count.
add_test(NAME attention_decode_cc_bench_w2 COMMAND attention_decode_cc_bench --num-warps=2)
# Adversarial num_warps=5: divides NONE of the batched work spaces (12, 24, 36,
# 2, 4, 6), so every batched point runs a partially-filled tail wave.
add_test(NAME attention_decode_cc_bench_w5 COMMAND attention_decode_cc_bench --num-warps=5)
