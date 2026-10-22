# GPT-2 autoregressive decode + KV cache: the KV-cache memory map
# (gpt2_decode_layout.h) + host decode-loop harness. NO new kernels -- the bench
# drives the shared prefill chain (tests/gpt2_prefill_cc/gpt2_prefill_chain.h)
# with a post-qkv hook to harvest K/V into the cache, and reuses the block-stage
# ELFs (layernorm_full / attention_head / matmul_shared / requant_epilog /
# resid_add16) plus the synthetic-small variant ELFs built by gpt2_prefill_cc.
# Added after those subdirs in the top-level CMakeLists so their ELF targets
# exist. A weights-free checkout still configures + runs the synth CI bench;
# --real SKIPs at runtime.

set(_gpt2_artifacts_dir ${CMAKE_SOURCE_DIR}/models/gpt2/artifacts)

# --------------------------------------------------------------------------
# Scalar-path M=1 GEMV kernel + projection-path measurement.
# gemv_scalar computes the raw int32 accumulator y[1][N]=x[1][K].W[K][N] WITHOUT
# the tensor core (candidate path (c)); the bench also drives matmul_shared
# M-padded-to-64 (candidate (a)) for the cycles comparison. New kernel, no new
# weight prep (W is the same host-transposed [K][N] layout matmul_shared reads).
# --------------------------------------------------------------------------
add_gpu_kernel(gemv_scalar_cc_kernel
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/gemv_scalar_kernel.c)

if(TARGET gemv_scalar_cc_kernel AND TARGET matmul_shared_cc_kernel)
    add_executable(gemv_scalar_cc_bench gemv_scalar_cc_bench.cpp)
    add_dependencies(gemv_scalar_cc_bench gemv_scalar_cc_kernel matmul_shared_cc_kernel)
    target_link_libraries(gemv_scalar_cc_bench PRIVATE gpu_sim_lib)
    target_include_directories(gemv_scalar_cc_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(gemv_scalar_cc_bench PRIVATE
        GEMV_SCALAR_ELF="${gemv_scalar_cc_kernel_ELF}"
        MATMUL_SHARED_ELF="${matmul_shared_cc_kernel_ELF}")
    # CI (default): small M=1 shapes bit-exact vs a local golden, divergence 0.
    add_test(NAME gemv_scalar_cc_bench COMMAND gemv_scalar_cc_bench)
    add_test(NAME gemv_scalar_cc_bench_w4 COMMAND gemv_scalar_cc_bench --num-warps=4)
    # The five-shape both-paths measurement is opt-in (--measure): run by hand /
    # the orchestrator to record the comparison, not a CI gate.
endif()

# Matmul execution-shape arm: the decode benches resolve their prefill-chain
# matmul ELFs through gpt2_prefill_chain.h matmul_elfs(), which can select the
# MM_WARP_SPEC arm (the real-mode 8-warp default) or the MM_SHADOW_EPILOG
# ablation arm, plus the narrow-M slot for the decode step and the prefill
# lm_head override -- the warp-specialized matmul_narrow build by default, the
# data-parallel MM_MT16 build under --no-wspec-matmul. Shared kernel-target +
# compile-definition lists so every chain-running bench carries the full arm set.
set(_gpt2_mm_arm_kernels
    matmul_shared_mt16_cc_kernel matmul_narrow_cc_kernel
    matmul_shared_wspec_cc_kernel matmul_fused_plain_wspec_cc_kernel
    matmul_fused_gelu_wspec_cc_kernel matmul_fused_resid_wspec_cc_kernel
    matmul_shared_shadow_cc_kernel matmul_fused_plain_shadow_cc_kernel
    matmul_fused_gelu_shadow_cc_kernel matmul_fused_resid_shadow_cc_kernel
    matmul_shared_mt16_shadow_cc_kernel
    matmul_fused_plain_mt16_cc_kernel matmul_fused_gelu_mt16_cc_kernel
    matmul_fused_resid_mt16_cc_kernel matmul_fused_plain_narrow_cc_kernel
    matmul_fused_gelu_narrow_cc_kernel matmul_fused_resid_narrow_cc_kernel)
set(_gpt2_mm_arm_defs
    MATMUL_MT16_ELF="${matmul_shared_mt16_cc_kernel_ELF}"
    MATMUL_NARROW_ELF="${matmul_narrow_cc_kernel_ELF}"
    MATMUL_SHARED_WSPEC_ELF="${matmul_shared_wspec_cc_kernel_ELF}"
    MATMUL_FUSED_PLAIN_WSPEC_ELF="${matmul_fused_plain_wspec_cc_kernel_ELF}"
    MATMUL_FUSED_GELU_WSPEC_ELF="${matmul_fused_gelu_wspec_cc_kernel_ELF}"
    MATMUL_FUSED_RESID_WSPEC_ELF="${matmul_fused_resid_wspec_cc_kernel_ELF}"
    MATMUL_SHARED_SHADOW_ELF="${matmul_shared_shadow_cc_kernel_ELF}"
    MATMUL_FUSED_PLAIN_SHADOW_ELF="${matmul_fused_plain_shadow_cc_kernel_ELF}"
    MATMUL_FUSED_GELU_SHADOW_ELF="${matmul_fused_gelu_shadow_cc_kernel_ELF}"
    MATMUL_FUSED_RESID_SHADOW_ELF="${matmul_fused_resid_shadow_cc_kernel_ELF}"
    MATMUL_MT16_SHADOW_ELF="${matmul_shared_mt16_shadow_cc_kernel_ELF}"
    MATMUL_FUSED_PLAIN_MT16_ELF="${matmul_fused_plain_mt16_cc_kernel_ELF}"
    MATMUL_FUSED_GELU_MT16_ELF="${matmul_fused_gelu_mt16_cc_kernel_ELF}"
    MATMUL_FUSED_RESID_MT16_ELF="${matmul_fused_resid_mt16_cc_kernel_ELF}"
    MATMUL_FUSED_PLAIN_NARROW_ELF="${matmul_fused_plain_narrow_cc_kernel_ELF}"
    MATMUL_FUSED_GELU_NARROW_ELF="${matmul_fused_gelu_narrow_cc_kernel_ELF}"
    MATMUL_FUSED_RESID_NARROW_ELF="${matmul_fused_resid_narrow_cc_kernel_ELF}")

# Availability guard, shared by every bench below: set <outvar> FALSE (and say
# which target is missing) if any listed kernel target was not built. A
# weights-free / cross-compiler-free checkout must still configure.
function(gpt2_require_targets _outvar _label)
    set(_ok TRUE)
    foreach(_t ${ARGN})
        if(NOT TARGET ${_t})
            message(STATUS "Skipping ${_label}: kernel target ${_t} not built")
            set(_ok FALSE)
        endif()
    endforeach()
    set(${_outvar} ${_ok} PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# Shared chain-ELF groups. Every bench in this directory drives the same prefill
# chain, so the kernel-target list and the matching compile-definition list are
# stated ONCE per group here and composed per target below -- four hand-copied
# ~19-macro lists is exactly what drifts one entry at a time.
#
#   _gpt2_chain_*      the block stages + matmul arms (ALL benches)
#   _gpt2_attn_*       the decode attention kernel
#   _gpt2_synth_*      the synth-width (d_model=128) block stages
#   _gpt2_synth_attn_* the synth-width decode attention kernel
#
# The elementwise block stages carry NO row-count variants: their row counts are
# runtime kernel values, so one ELF per WIDTH serves prefill (64 rows),
# single-token decode (1) and batched decode (B).
# ---------------------------------------------------------------------------
# The DECOMPOSED prefill-attention arm's two extra kernels are part of this group
# because the decode benches' prefill takes that arm at any prompt length != 64
# (gpt2_decode_prefill.h).
set(_gpt2_chain_kernels
    layernorm_full_cc_kernel attention_head_cc_kernel matmul_shared_cc_kernel
    requant_epilog_plain_cc_kernel requant_epilog_gelu_cc_kernel resid_add16_cc_kernel
    matmul_fused_plain_cc_kernel matmul_fused_gelu_cc_kernel matmul_fused_resid_cc_kernel
    softmax_causal_cc_kernel attn_ctx_epilog_cc_kernel layernorm_split_cc_kernel
    ${_gpt2_mm_arm_kernels})
set(_gpt2_chain_defs
    LAYERNORM_FULL_ELF="${layernorm_full_cc_kernel_ELF}"
    ATTENTION_HEAD_ELF="${attention_head_cc_kernel_ELF}"
    MATMUL_SHARED_ELF="${matmul_shared_cc_kernel_ELF}"
    REQUANT_PLAIN_ELF="${requant_epilog_plain_cc_kernel_ELF}"
    REQUANT_GELU_ELF="${requant_epilog_gelu_cc_kernel_ELF}"
    RESID_ADD16_ELF="${resid_add16_cc_kernel_ELF}"
    MATMUL_FUSED_PLAIN_ELF="${matmul_fused_plain_cc_kernel_ELF}"
    MATMUL_FUSED_GELU_ELF="${matmul_fused_gelu_cc_kernel_ELF}"
    MATMUL_FUSED_RESID_ELF="${matmul_fused_resid_cc_kernel_ELF}"
    SOFTMAX_CAUSAL_ELF="${softmax_causal_cc_kernel_ELF}"
    ATTN_CTX_EPILOG_ELF="${attn_ctx_epilog_cc_kernel_ELF}"
    LAYERNORM_SPLIT_ELF="${layernorm_split_cc_kernel_ELF}"
    ${_gpt2_mm_arm_defs}
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_gpt2_image.bin"
    GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")

# Decode-only additions. The elementwise stages need NO row-count variant any
# more (the count is a runtime kernel arg), so this group is just the decode
# attention kernel; the 64-row chain group above supplies the elementwise ELFs
# at every row count.
set(_gpt2_attn_kernels attention_decode_cc_kernel)
set(_gpt2_attn_defs ATTENTION_DECODE_ELF="${attention_decode_cc_kernel_ELF}")

set(_gpt2_synth_kernels layernorm_full_synth_cc_kernel resid_add16_synth_cc_kernel
    layernorm_split_synth_cc_kernel)
set(_gpt2_synth_defs
    LAYERNORM_FULL_SYNTH_ELF="${layernorm_full_synth_cc_kernel_ELF}"
    LAYERNORM_SPLIT_SYNTH_ELF="${layernorm_split_synth_cc_kernel_ELF}"
    RESID_ADD16_SYNTH_ELF="${resid_add16_synth_cc_kernel_ELF}")

set(_gpt2_decode_needed ${_gpt2_chain_kernels} ${_gpt2_synth_kernels})
gpt2_require_targets(_gpt2_decode_ok gpt2_decode_cc_bench ${_gpt2_decode_needed})

if(_gpt2_decode_ok)
    add_executable(gpt2_decode_cc_bench gpt2_decode_cc_bench.cpp)
    add_dependencies(gpt2_decode_cc_bench ${_gpt2_decode_needed})
    target_link_libraries(gpt2_decode_cc_bench PRIVATE gpu_sim_lib)
    target_include_directories(gpt2_decode_cc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_head_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_decode_cc
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc
        ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
        ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
        ${CMAKE_SOURCE_DIR}/tests/softmax_causal_cc
        ${CMAKE_SOURCE_DIR}/tests/attn_ctx_epilog_cc)
    target_compile_definitions(gpt2_decode_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_synth_defs})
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
    add_test(NAME gpt2_decode_kvinit_synth_sms2 COMMAND gpt2_decode_cc_bench --num-sms=2)

    # Real 12-layer KV-init: opt-in, SKIPs (exit 77) without models/gpt2/artifacts/.
    # Runs the prefill chain (minus lm_head) and verifies the harvested K/V cache
    # bit-exact vs the blkL_qkv goldens.
    add_test(NAME gpt2_decode_kvinit_real COMMAND gpt2_decode_cc_bench --real
             --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_decode_kvinit_real PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

# --------------------------------------------------------------------------
# ONE decode step end-to-end on real weights (gpt2_decode_step_cc_bench).
# Runs the prefill chain WITH lm_head + K/V harvest, then one decode step
# (run_decode_step, gpt2_decode_step.h) at M=1 shapes gated bit-exact vs the
# decode/ step-0 goldens. Real-only (SKIP 77 without weights or the decode tree).
# Needs the 64-row block ELFs, the t1 single-token variants, matmul_shared, and
# the real (12-head) attention_decode ELF.
# --------------------------------------------------------------------------
set(_gpt2_step_needed ${_gpt2_chain_kernels} ${_gpt2_attn_kernels})
gpt2_require_targets(_gpt2_step_ok gpt2_decode_step_cc_bench ${_gpt2_step_needed})

if(_gpt2_step_ok)
    add_executable(gpt2_decode_step_cc_bench gpt2_decode_step_cc_bench.cpp)
    add_dependencies(gpt2_decode_step_cc_bench ${_gpt2_step_needed})
    target_link_libraries(gpt2_decode_step_cc_bench PRIVATE gpu_sim_lib)
    target_include_directories(gpt2_decode_step_cc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_head_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_decode_cc
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc
        ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
        ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
        ${CMAKE_SOURCE_DIR}/tests/softmax_causal_cc
        ${CMAKE_SOURCE_DIR}/tests/attn_ctx_epilog_cc)
    target_compile_definitions(gpt2_decode_step_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_attn_defs})
    if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
        target_include_directories(gpt2_decode_step_cc_bench PRIVATE ${_gpt2_artifacts_dir})
        target_compile_definitions(gpt2_decode_step_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
    endif()

    # One decode step, real weights: opt-in, SKIPs (exit 77) without the weights
    # OR the decode/ golden tree (generate via `tools/gpt2_model.py decode --emit`).
    add_test(NAME gpt2_decode_step_real COMMAND gpt2_decode_step_cc_bench --real
             --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_decode_step_real PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

# --------------------------------------------------------------------------
# N-token greedy GENERATION end-to-end (gpt2_decode_gen_cc_bench). Prefill ->
# g[0] -> loop run_decode_step to generate the rest, ids + per-step logits
# gated. Two modes: --real (full GPT-2 124M, SKIP 77 without weights/decode
# goldens) and the always-run synthetic-small decode loop WITH embedding
# feedback (2 layers, d_model 128).
#
# NO extra row-count ELF combos: the elementwise row counts are runtime kernel
# values, so the synth-width 64-row ELFs above serve the 1-row decode config
# too. Only the synth-width decode attention kernel is decode-specific.
# --------------------------------------------------------------------------
set(_gpt2_synth_attn_kernels attention_decode_synth_cc_kernel)
set(_gpt2_synth_attn_defs
    ATTENTION_DECODE_SYNTH_ELF="${attention_decode_synth_cc_kernel_ELF}")

# --------------------------------------------------------------------------
# The BATCHED LOCKSTEP decode bench. B independent streams per step through
# gpt2_decode_batch.h's run_decode_step_batched. Synth CI (always runs, B in
# {2,4}, golden +
# stream-vs-solo + pad-row gates) and the two real gates (A: 16 identical study
# prompts vs the decode golden; B: 2 streams, one rotated prompt, stream-vs-solo
# with a positive control) which SKIP 77 without weights / decode goldens.
# NO new kernels and NO row-count ELF variants: the elementwise row counts are
# runtime kernel values, so the same ELFs the single-stream decode benches use
# cover every B.
# --------------------------------------------------------------------------
set(_gpt2_dbatch_needed
    ${_gpt2_chain_kernels} ${_gpt2_attn_kernels} ${_gpt2_synth_kernels}
    ${_gpt2_synth_attn_kernels}
    attention_decode_batch_cc_kernel attention_decode_batch_synth_cc_kernel
    attention_decode_tensor_cc_kernel attention_decode_tensor_synth_cc_kernel)
gpt2_require_targets(_gpt2_dbatch_ok gpt2_decode_batch_cc_bench ${_gpt2_dbatch_needed})

if(_gpt2_dbatch_ok)
    add_executable(gpt2_decode_batch_cc_bench gpt2_decode_batch_cc_bench.cpp)
    add_dependencies(gpt2_decode_batch_cc_bench ${_gpt2_dbatch_needed})
    target_link_libraries(gpt2_decode_batch_cc_bench PRIVATE gpu_sim_lib)
    target_include_directories(gpt2_decode_batch_cc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_head_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_decode_cc
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc
        ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
        ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
        ${CMAKE_SOURCE_DIR}/tests/softmax_causal_cc
        ${CMAKE_SOURCE_DIR}/tests/attn_ctx_epilog_cc)
    target_compile_definitions(gpt2_decode_batch_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_attn_defs} ${_gpt2_synth_defs} ${_gpt2_synth_attn_defs}
        ATTENTION_DECODE_BATCH_ELF="${attention_decode_batch_cc_kernel_ELF}"
        ATTENTION_DECODE_BATCH_SYNTH_ELF="${attention_decode_batch_synth_cc_kernel_ELF}"
        ATTENTION_DECODE_TENSOR_ELF="${attention_decode_tensor_cc_kernel_ELF}"
        ATTENTION_DECODE_TENSOR_SYNTH_ELF="${attention_decode_tensor_synth_cc_kernel_ELF}")
    if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
        target_include_directories(gpt2_decode_batch_cc_bench PRIVATE ${_gpt2_artifacts_dir})
        target_compile_definitions(gpt2_decode_batch_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
    endif()
    # --rtl runs the chain's launches on the Verilated full SM
    # (tests/common/rtl_launch_runner.h). The harness exists only where
    # Verilator does, so the flag compiles in conditionally and a tree without
    # it still builds this bench.
    if(TARGET sm_top_harness)
        target_link_libraries(gpt2_decode_batch_cc_bench PRIVATE sm_top_harness)
        target_compile_definitions(gpt2_decode_batch_cc_bench PRIVATE GPT2_HAVE_RTL_LAUNCH=1)
    endif()
    # --rtl-cl runs the whole chain on one Verilated CL core over its CSR /
    # load-window host surface (tests/common/cl_launch_runner.h), the same
    # conditional shape. The x0 library is the one a bench links; the X-unique
    # variant serves the RTL tier gates.
    if(TARGET cl_core_harness)
        target_link_libraries(gpt2_decode_batch_cc_bench PRIVATE cl_core_harness)
        target_compile_definitions(gpt2_decode_batch_cc_bench PRIVATE GPT2_HAVE_CL_LAUNCH=1)
        # --rtl-cl --num-sms=2 runs the chain on the two-SM elaboration.
        if(TARGET cl_core_harness_sms2)
            target_link_libraries(gpt2_decode_batch_cc_bench PRIVATE cl_core_harness_sms2)
            target_compile_definitions(gpt2_decode_batch_cc_bench PRIVATE GPT2_HAVE_CL_LAUNCH_SMS2=1)
        endif()
    endif()

    # Synthetic-small batched decode, always runs (no weights). d_model=128
    # (2 heads) -> matmul_shared's warp grid supports {1,2,4,8} but NOT 3 (see the
    # prefill synth note); the adversarial variant uses 2 warps, which also drops
    # the decode matmuls off the MM_MT16 4-warp path onto the classic M=64 build.
    add_test(NAME gpt2_decode_batch_synth COMMAND gpt2_decode_batch_cc_bench)
    add_test(NAME gpt2_decode_batch_synth_b1 COMMAND gpt2_decode_batch_cc_bench --batch 1)
    add_test(NAME gpt2_decode_batch_synth_b4 COMMAND gpt2_decode_batch_cc_bench --batch 4)
    add_test(NAME gpt2_decode_batch_synth_w2 COMMAND gpt2_decode_batch_cc_bench --num-warps=2)
    # MULTI-SM batched decode: both attention arms (the bench's cross-arm gate
    # runs each batch through the other arm too) with their (head, stream)
    # units dealt over the SM-global grid.
    add_test(NAME gpt2_decode_batch_synth_b4_sms2 COMMAND gpt2_decode_batch_cc_bench
             --batch 4 --num-sms=2)
    add_test(NAME gpt2_decode_batch_synth_b4_sms6 COMMAND gpt2_decode_batch_cc_bench
             --batch 4 --num-sms=6)
    # The fused narrow-M projections store only the live rows (arg3's M = B):
    # an odd B on the fixed backend's data-parallel MM_MT16 builds, and B = 2
    # on hbm_f2's warp-specialized matmul_narrow builds, which also takes the
    # split-row LayerNorm at two rows.
    add_test(NAME gpt2_decode_batch_synth_b3 COMMAND gpt2_decode_batch_cc_bench --batch 3)
    # The unfused chain (GPT2_NO_FUSE=1): the one-row requant / GELU / residual
    # launches and the int8-delta stage gates the fused projections skip.
    add_test(NAME gpt2_decode_batch_synth_unfused COMMAND gpt2_decode_batch_cc_bench --batch 4)
    set_tests_properties(gpt2_decode_batch_synth_unfused PROPERTIES ENVIRONMENT GPT2_NO_FUSE=1)
    add_test(NAME gpt2_decode_batch_synth_b2_hbm_sms2 COMMAND gpt2_decode_batch_cc_bench
             --batch 2 --num-sms=2 --memory-backend=hbm_f2)
    # Attention-arm A/B. The three entries above take the shape-aware default
    # (batched at B >= 2); this one forces the v1 LOOPED arm so it stays
    # exercised as the bit-exactness oracle.
    # Either way the bench's cross-arm gate runs the batch through BOTH arms.
    add_test(NAME gpt2_decode_batch_synth_looped
             COMMAND gpt2_decode_batch_cc_bench --looped-attention)
    # TENSOR arm, forced explicitly here (independent of the default below), so
    # the M-padded TMMA form is gated on DISTINCT-PROMPT streams -- the
    # configuration that catches an operand shape which mixes one stream's K
    # into another stream's scores
    # (real gate A's 16 identical prompts cannot: identical caches make a
    # block-diagonal product look correct). Every stream is gated against the
    # golden AND its own batch-1 re-run, and the bench's cross-arm gate then
    # re-runs the same batch through a scalar arm.
    add_test(NAME gpt2_decode_batch_synth_tensor
             COMMAND gpt2_decode_batch_cc_bench --tensor-attention)
    add_test(NAME gpt2_decode_batch_synth_tensor_b4
             COMMAND gpt2_decode_batch_cc_bench --batch 4 --tensor-attention)
    add_test(NAME gpt2_decode_batch_synth_tensor_w2
             COMMAND gpt2_decode_batch_cc_bench --num-warps=2 --tensor-attention)
    # The tensor arm is the default (no crossover: it wins at every measured
    # T and warp count). These pin the SCALAR oracle under CI via the permanent
    # --no-tensor-attn flag, so the arm that every bit-exactness claim is checked
    # against cannot rot.
    add_test(NAME gpt2_decode_batch_synth_no_tensor
             COMMAND gpt2_decode_batch_cc_bench --no-tensor-attn)
    add_test(NAME gpt2_decode_batch_synth_no_tensor_b4
             COMMAND gpt2_decode_batch_cc_bench --batch 4 --no-tensor-attn)

    # PREFILL-MEMOIZATION gates. The real gates' B=16 run replicates one prompt's
    # post-prefill KV cache across streams instead of prefilling 16 times, so the
    # replication path and its byte-identity verification both need standing
    # coverage. Synth prompts are distinct per stream by default, so --dup-prompts
    # narrows them to two (stream s takes prompt s%2), giving two multi-stream
    # prompt groups at B=4. One step keeps both cheap.
    #   _memo           : --prefill-each => every stream genuinely prefilled, so
    #                     the shared-prompt snapshots must be BYTE-IDENTICAL
    #                     (the MEMO gate; this is the path real gate A relies on).
    #   _memo_replicate : memoization ON => 2 genuine prefills + 2 replicated
    #                     caches, and the replicated streams must still be
    #                     bit-exact vs the golden and vs their solo re-runs.
    add_test(NAME gpt2_decode_batch_synth_memo
             COMMAND gpt2_decode_batch_cc_bench --batch 4 --steps 1 --dup-prompts
                     --prefill-each)
    add_test(NAME gpt2_decode_batch_synth_memo_replicate
             COMMAND gpt2_decode_batch_cc_bench --batch 4 --steps 1 --dup-prompts)

    # Real gates: opt-in, SKIP (exit 77) without weights or the decode/ golden
    # tree. CTest keeps both at --steps 2 (the standing-regression bound);
    # longer traces and the per-B perf sweep are run by hand.
    add_test(NAME gpt2_decode_batch_real_a COMMAND gpt2_decode_batch_cc_bench --real
             --batch 16 --steps 2 --artifacts-dir=${_gpt2_artifacts_dir})
    add_test(NAME gpt2_decode_batch_real_b COMMAND gpt2_decode_batch_cc_bench --real
             --batch 2 --steps 2 --artifacts-dir=${_gpt2_artifacts_dir})
    # The SAME two real gates re-run on the forced TENSOR arm. real_b is the
    # load-bearing one (stream 1 = the study prompt rotated by 32, so the two
    # streams' KV caches genuinely differ); real_a is necessary but NOT
    # sufficient for an attention-arm change, because its 16 identical prompts
    # give 16 identical caches.
    # The two gates above run the DEFAULT selection, which is the tensor
    # arm. These two pin the SCALAR oracle on the same real shapes.
    add_test(NAME gpt2_decode_batch_real_a_scalar COMMAND gpt2_decode_batch_cc_bench --real
             --batch 16 --steps 2 --no-tensor-attn --artifacts-dir=${_gpt2_artifacts_dir})
    add_test(NAME gpt2_decode_batch_real_b_scalar COMMAND gpt2_decode_batch_cc_bench --real
             --batch 2 --steps 2 --no-tensor-attn --artifacts-dir=${_gpt2_artifacts_dir})
    # MULTI-SM real batched decode on six SMs: the load-bearing two-stream
    # gate (stream 1's KV cache differs from stream 0's) with every projection
    # column-split, each SM reading its own block of weight columns.
    add_test(NAME gpt2_decode_batch_real_b_sms6 COMMAND gpt2_decode_batch_cc_bench --real
             --batch 2 --steps 2 --num-sms=6 --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_decode_batch_real_a gpt2_decode_batch_real_b
                         gpt2_decode_batch_real_a_scalar gpt2_decode_batch_real_b_scalar
                         gpt2_decode_batch_real_b_sms6
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

set(_gpt2_gen_needed
    ${_gpt2_chain_kernels} ${_gpt2_attn_kernels} ${_gpt2_synth_kernels}
    ${_gpt2_synth_attn_kernels})
gpt2_require_targets(_gpt2_gen_ok gpt2_decode_gen_cc_bench ${_gpt2_gen_needed})

if(_gpt2_gen_ok)
    add_executable(gpt2_decode_gen_cc_bench gpt2_decode_gen_cc_bench.cpp)
    add_dependencies(gpt2_decode_gen_cc_bench ${_gpt2_gen_needed})
    target_link_libraries(gpt2_decode_gen_cc_bench PRIVATE gpu_sim_lib)
    target_include_directories(gpt2_decode_gen_cc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_head_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_decode_cc
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc
        ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
        ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
        ${CMAKE_SOURCE_DIR}/tests/softmax_causal_cc
        ${CMAKE_SOURCE_DIR}/tests/attn_ctx_epilog_cc)
    target_compile_definitions(gpt2_decode_gen_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_attn_defs} ${_gpt2_synth_defs} ${_gpt2_synth_attn_defs})
    if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
        target_include_directories(gpt2_decode_gen_cc_bench PRIVATE ${_gpt2_artifacts_dir})
        target_compile_definitions(gpt2_decode_gen_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
    endif()
    # --rtl runs the chain's launches on the Verilated full SM
    # (tests/common/rtl_launch_runner.h). The harness exists only where
    # Verilator does, so the flag compiles in conditionally and a tree without
    # it still builds this bench.
    if(TARGET sm_top_harness)
        target_link_libraries(gpt2_decode_gen_cc_bench PRIVATE sm_top_harness)
        target_compile_definitions(gpt2_decode_gen_cc_bench PRIVATE GPT2_HAVE_RTL_LAUNCH=1)
    endif()
    # --rtl-cl runs the whole chain on one Verilated CL core over its CSR /
    # load-window host surface (tests/common/cl_launch_runner.h), the same
    # conditional shape. The x0 library is the one a bench links; the X-unique
    # variant serves the RTL tier gates.
    if(TARGET cl_core_harness)
        target_link_libraries(gpt2_decode_gen_cc_bench PRIVATE cl_core_harness)
        target_compile_definitions(gpt2_decode_gen_cc_bench PRIVATE GPT2_HAVE_CL_LAUNCH=1)
        # --rtl-cl --num-sms=2 runs the chain on the two-SM elaboration.
        if(TARGET cl_core_harness_sms2)
            target_link_libraries(gpt2_decode_gen_cc_bench PRIVATE cl_core_harness_sms2)
            target_compile_definitions(gpt2_decode_gen_cc_bench PRIVATE GPT2_HAVE_CL_LAUNCH_SMS2=1)
        endif()
    endif()

    # Synthetic-small decode-loop generation, always runs (no weights). d_model=128
    # (2 heads) -> matmul_shared warp-grid supports {1,2,4,8} but NOT 3 (see the
    # prefill synth note); adversarial variant uses 2 warps.
    add_test(NAME gpt2_decode_gen_synth COMMAND gpt2_decode_gen_cc_bench)
    add_test(NAME gpt2_decode_gen_synth_w2 COMMAND gpt2_decode_gen_cc_bench --num-warps=2)
    # MULTI-SM generation on the lockstep machine: the prefill in head-slot
    # rounds, every decode step's projections and lm_head column-split, the
    # decode attention's heads dealt over the SM-interleaved grid.
    add_test(NAME gpt2_decode_gen_synth_sms6 COMMAND gpt2_decode_gen_cc_bench --num-sms=6)
    add_test(NAME gpt2_decode_gen_synth_hbm_sms6 COMMAND gpt2_decode_gen_cc_bench
             --num-sms=6 --memory-backend=hbm_f2 --steps 3)

    # DEEP variant: the same synth chain at a runtime KV depth of 144 with enough
    # steps to drive T_cur to 103 -- PAST the 96 positions an SMEM-resident
    # score/P layout could hold. This is the only ALWAYS-RUN gate that exercises
    # the full decode chain (not just the attention kernel) past that ceiling,
    # and it is what would catch a runtime-stride or score/P-scratch addressing
    # error that only manifests deeper than the study schedule. Cheap enough for
    # CI: ~7.2M simulated cycles.
    add_test(NAME gpt2_decode_gen_synth_deep
             COMMAND gpt2_decode_gen_cc_bench --steps 40 --t-max 144)

    # Real N-token generation: opt-in, SKIPs (exit 77) without weights or the
    # decode/ golden tree. CTest runs --steps 4 (bounds the standing regression);
    # the full 32-step trace is run by hand for the perf report.
    add_test(NAME gpt2_decode_gen_real COMMAND gpt2_decode_gen_cc_bench --real --steps 4
             --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_decode_gen_real PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

# --------------------------------------------------------------------------
# ARBITRARY-PROMPT completion demo (gpt2_generate_cc_bench). Same prefill chain
# and same run_decode_step loop as the generation bench, but the prompt is a
# file of int32 token ids (any length 1..64, padded to the fixed prefill T=64
# and read back at row L-1) and there is no golden to gate against -- it reports
# ids + the cycle breakdown. tools/gpt2_generate.py drives text -> ids -> bench
# -> ids -> text, with an optional cross-check against tools/gpt2_model.py.
# NO new kernels: the same ELF set gpt2_decode_gen_cc_bench uses.
# --------------------------------------------------------------------------
set(_gpt2_generate_needed ${_gpt2_chain_kernels} ${_gpt2_attn_kernels})
gpt2_require_targets(_gpt2_generate_ok gpt2_generate_cc_bench ${_gpt2_generate_needed})

if(_gpt2_generate_ok)
    add_executable(gpt2_generate_cc_bench gpt2_generate_cc_bench.cpp)
    add_dependencies(gpt2_generate_cc_bench ${_gpt2_generate_needed})
    target_link_libraries(gpt2_generate_cc_bench PRIVATE gpu_sim_lib)
    target_include_directories(gpt2_generate_cc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests/gpt2_prefill_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_head_cc
        ${CMAKE_SOURCE_DIR}/tests/attention_decode_cc
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc
        ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
        ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
        ${CMAKE_SOURCE_DIR}/tests/softmax_causal_cc
        ${CMAKE_SOURCE_DIR}/tests/attn_ctx_epilog_cc)
    target_compile_definitions(gpt2_generate_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_attn_defs})
    if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
        target_include_directories(gpt2_generate_cc_bench PRIVATE ${_gpt2_artifacts_dir})
        target_compile_definitions(gpt2_generate_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
    endif()

    # FULL-LENGTH path (L = 64 == the flagship prefill shape): the committed
    # study prompt is a valid --prompt-file, and its argmax is the known 262
    # (' the'), so this gates the free-prompt driver against the decode trace's
    # first token without needing any new golden. Opt-in (SKIP 77 w/o weights).
    add_test(NAME gpt2_generate_real_study COMMAND gpt2_generate_cc_bench --steps=1
             --prompt-file=${_gpt2_artifacts_dir}/study_tokens.bin --expect-first=262
             --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_generate_real_study PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)

    # SHORT-PROMPT path (L < 64: pad-to-64 prefill, logits read at row L-1). No
    # committed golden exists for a truncated prompt, so the gate is the Python
    # fixed-point model: the wrapper tokenizes, runs the bench, and compares the
    # generated ids against tools/gpt2_model.py's free-running fixed trace for
    # the same prompt. SKIPs (77) without weights or numpy.
    add_test(NAME gpt2_generate_real_short
             COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
                     python3 ${CMAKE_SOURCE_DIR}/tools/gpt2_generate.py
                     --text "The capital of France is"
                     --steps 2 --verify --build-dir ${CMAKE_BINARY_DIR}
                     --model-dir ${CMAKE_SOURCE_DIR}/models/gpt2)
    set_tests_properties(gpt2_generate_real_short PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
    # The same short-prompt gate on six SMs (fused prefill arm in head-slot
    # rounds, column-split decode steps).
    add_test(NAME gpt2_generate_real_short_sms6
             COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
                     python3 ${CMAKE_SOURCE_DIR}/tools/gpt2_generate.py
                     --text "The capital of France is" --num-sms 6
                     --steps 2 --verify --build-dir ${CMAKE_BINARY_DIR}
                     --model-dir ${CMAKE_SOURCE_DIR}/models/gpt2)
    set_tests_properties(gpt2_generate_real_short_sms6
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)

    # LONG FREE-RUNNING path: a 200-token prompt (past the fused attention tile,
    # so the DECOMPOSED prefill arm) generating 100 tokens, i.e. a runtime KV
    # depth of 304 -- 3.2x deeper than an SMEM-resident score/P layout could
    # hold. Gated on BOTH the ids and
    # EVERY step's raw int32 logits row (gen-ref --logits-trace-out), so a
    # runtime-stride or scratch-addressing error at any depth in [200, 299] fails
    # rather than drifting. ~1.3 billion simulated cycles (prefill 166.4M at T=200
    # plus ~11.3-11.5M per decode step).
    #
    # MEASURED wall clock, both halves large: gen-ref re-forwards the whole sequence
    # in numpy once per step, which is ~77 min at this length (not the ~37 s/step
    # first guessed), and the simulation is a further ~70 min -- call it 2.5 h end to
    # end. The reference also peaks around 11 GB RSS, so on a 13 GB machine nothing
    # else memory-hungry can run beside it. The gen-ref half only runs ONCE per
    # machine: gpt2_generate.py caches its output in
    # models/gpt2/artifacts/gen_ref_cache keyed on (prompt ids, steps), so
    # re-runs of this test cost the ~70 min simulation only (--refresh-ref to
    # force regeneration). That is why the properties below are
    # TIMEOUT 21600 (6 h, generous against slower hosts) and RUN_SERIAL: ctest -j
    # must not co-schedule this with the other real gates, both because it would
    # multiply their wall clock and because two of these would not fit in RAM.
    # This is the slowest test in the suite by an order of magnitude, so it
    # carries the real_long label and sits behind the long_test_guard.sh
    # opt-in gate: every ctest invocation skips it instantly unless
    # GPU_RUN_LONG_TESTS=1 is set. Run it via the `check-long` target (which
    # sets it) when the deep-KV logits gate is actually needed.
    add_test(NAME gpt2_generate_real_long
             COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
                     bash ${CMAKE_SOURCE_DIR}/tests/common/long_test_guard.sh
                     python3 ${CMAKE_SOURCE_DIR}/tools/gpt2_generate.py
                     --text-file ${CMAKE_SOURCE_DIR}/tests/common/gpt2_long_prompt.txt
                     --prompt-len 200 --steps 100 --verify-logits
                     --build-dir ${CMAKE_BINARY_DIR}
                     --model-dir ${CMAKE_SOURCE_DIR}/models/gpt2)
    set_tests_properties(gpt2_generate_real_long
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 21600 RUN_SERIAL TRUE
                                    LABELS real_long)
endif()
