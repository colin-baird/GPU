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

# --------------------------------------------------------------------------
# Phase 2 (A2): scalar-path M=1 GEMV kernel + projection-path measurement.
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
    # the orchestrator for the pause-point record, not a CI gate.
endif()

# Matmul execution-shape arm: the decode benches resolve their prefill-chain
# matmul ELFs through gpt2_prefill_chain.h matmul_elfs(), which can select the
# MM_WARP_SPEC arm (the real-mode 8-warp default) or the MM_SHADOW_EPILOG
# ablation arm, plus the MM_MT16 narrow-M build for the decode step and the
# prefill lm_head override. Shared kernel-target + compile-definition lists so
# every chain-running bench carries the full arm set.
set(_gpt2_mm_arm_kernels
    matmul_shared_mt16_cc_kernel
    matmul_shared_wspec_cc_kernel matmul_fused_plain_wspec_cc_kernel
    matmul_fused_gelu_wspec_cc_kernel matmul_fused_resid_wspec_cc_kernel
    matmul_shared_shadow_cc_kernel matmul_fused_plain_shadow_cc_kernel
    matmul_fused_gelu_shadow_cc_kernel matmul_fused_resid_shadow_cc_kernel
    matmul_shared_mt16_shadow_cc_kernel)
set(_gpt2_mm_arm_defs
    MATMUL_MT16_ELF="${matmul_shared_mt16_cc_kernel_ELF}"
    MATMUL_SHARED_WSPEC_ELF="${matmul_shared_wspec_cc_kernel_ELF}"
    MATMUL_FUSED_PLAIN_WSPEC_ELF="${matmul_fused_plain_wspec_cc_kernel_ELF}"
    MATMUL_FUSED_GELU_WSPEC_ELF="${matmul_fused_gelu_wspec_cc_kernel_ELF}"
    MATMUL_FUSED_RESID_WSPEC_ELF="${matmul_fused_resid_wspec_cc_kernel_ELF}"
    MATMUL_SHARED_SHADOW_ELF="${matmul_shared_shadow_cc_kernel_ELF}"
    MATMUL_FUSED_PLAIN_SHADOW_ELF="${matmul_fused_plain_shadow_cc_kernel_ELF}"
    MATMUL_FUSED_GELU_SHADOW_ELF="${matmul_fused_gelu_shadow_cc_kernel_ELF}"
    MATMUL_FUSED_RESID_SHADOW_ELF="${matmul_fused_resid_shadow_cc_kernel_ELF}"
    MATMUL_MT16_SHADOW_ELF="${matmul_shared_mt16_shadow_cc_kernel_ELF}")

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
#   _gpt2_chain_*      the 64-row block stages + matmul arms (ALL benches)
#   _gpt2_t1_*         the 1-row (t1) decode variants + attention_decode
#   _gpt2_synth_*      the synth-width (d_model=128) 64-row block stages
#   _gpt2_synth_t1_*   the synth-width 1-row variants + synth attention_decode
# ---------------------------------------------------------------------------
set(_gpt2_chain_kernels
    layernorm_full_cc_kernel attention_head_cc_kernel matmul_shared_cc_kernel
    requant_epilog_plain_cc_kernel requant_epilog_gelu_cc_kernel resid_add16_cc_kernel
    matmul_fused_plain_cc_kernel matmul_fused_gelu_cc_kernel matmul_fused_resid_cc_kernel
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
    ${_gpt2_mm_arm_defs}
    SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_gpt2_image.bin"
    GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")

set(_gpt2_t1_kernels
    layernorm_full_t1_cc_kernel requant_epilog_plain_t1_cc_kernel
    requant_epilog_gelu_t1_cc_kernel resid_add16_t1_cc_kernel attention_decode_cc_kernel)
set(_gpt2_t1_defs
    LAYERNORM_FULL_T1_ELF="${layernorm_full_t1_cc_kernel_ELF}"
    REQUANT_PLAIN_T1_ELF="${requant_epilog_plain_t1_cc_kernel_ELF}"
    REQUANT_GELU_T1_ELF="${requant_epilog_gelu_t1_cc_kernel_ELF}"
    RESID_ADD16_T1_ELF="${resid_add16_t1_cc_kernel_ELF}"
    ATTENTION_DECODE_ELF="${attention_decode_cc_kernel_ELF}")

set(_gpt2_synth_kernels layernorm_full_synth_cc_kernel resid_add16_synth_cc_kernel)
set(_gpt2_synth_defs
    LAYERNORM_FULL_SYNTH_ELF="${layernorm_full_synth_cc_kernel_ELF}"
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
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc)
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

    # Real 12-layer KV-init: opt-in, SKIPs (exit 77) without models/gpt2/artifacts/.
    # Runs the prefill chain (minus lm_head) and verifies the harvested K/V cache
    # bit-exact vs the blkL_qkv goldens.
    add_test(NAME gpt2_decode_kvinit_real COMMAND gpt2_decode_cc_bench --real
             --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_decode_kvinit_real PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

# --------------------------------------------------------------------------
# Phase 3: ONE decode step end-to-end on real weights (gpt2_decode_step_cc_bench).
# Runs the prefill chain WITH lm_head + K/V harvest, then one decode step
# (run_decode_step, gpt2_decode_step.h) at M=1 shapes gated bit-exact vs the
# decode/ step-0 goldens. Real-only (SKIP 77 without weights or the decode tree).
# Needs the 64-row block ELFs, the t1 single-token variants, matmul_shared, and
# the real (12-head) attention_decode ELF.
# --------------------------------------------------------------------------
set(_gpt2_step_needed ${_gpt2_chain_kernels} ${_gpt2_t1_kernels})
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
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc)
    target_compile_definitions(gpt2_decode_step_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_t1_defs})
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
# Phase 4 (THE deliverable): N-token greedy GENERATION end-to-end
# (gpt2_decode_gen_cc_bench). Prefill -> g[0] -> loop run_decode_step to
# generate the rest, ids + per-step logits gated. Two modes: --real (full
# GPT-2 124M, SKIP 77 without weights/decode goldens) and the always-run
# synthetic-small decode loop WITH embedding feedback (2 layers, d_model 128).
#
# Two extra DEFINES combos of existing sources for the synth decode config:
# single-token (LN_TOKENS=1 / RA_ROWS=1) at the synth width (d_model=128).
# --------------------------------------------------------------------------
add_gpu_kernel(layernorm_full_synth_t1_cc_kernel
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_full_kernel.c
    DEFINES LN_DMODEL=128u LN_CHUNKS=4u LN_TOKENS=1u)
add_gpu_kernel(resid_add16_synth_t1_cc_kernel
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/resid_add16_kernel.c
    DEFINES RA_COLS=128u RA_CHUNKS=4u RA_ROWS=1u)

# Synth-width 1-row group (used by the generation and batched benches).
set(_gpt2_synth_t1_kernels
    layernorm_full_synth_t1_cc_kernel resid_add16_synth_t1_cc_kernel
    attention_decode_synth_cc_kernel)
set(_gpt2_synth_t1_defs
    LAYERNORM_FULL_SYNTH_T1_ELF="${layernorm_full_synth_t1_cc_kernel_ELF}"
    RESID_ADD16_SYNTH_T1_ELF="${resid_add16_synth_t1_cc_kernel_ELF}"
    ATTENTION_DECODE_SYNTH_ELF="${attention_decode_synth_cc_kernel_ELF}")

# --------------------------------------------------------------------------
# Batched decode streams (project-plans/widely-weaving-wren.md Phase 0B):
# synth-width (d_model=128) B-row combos of the two row-parameterized
# elementwise sources, for the synthetic CI stream counts B in {2,4}. Generated
# targets (literal names, for grep and for the Phase-1 batched harness's
# ${<target>_ELF} lookups):
#   layernorm_full_synth_b2_cc_kernel   layernorm_full_synth_b4_cc_kernel
#   resid_add16_synth_b2_cc_kernel      resid_add16_synth_b4_cc_kernel
# requant_epilog needs no synth-width variant: its column count is a runtime
# kernel arg, so the real-width RQ_ROWS=B ELFs (tests/requant_epilog_cc) serve
# both widths. The list below gathers BOTH widths' B-row targets and their ELF
# path definitions for the Phase-1B batched bench.
# --------------------------------------------------------------------------
set(_gpt2_batch_kernels)
set(_gpt2_batch_defs)
foreach(_b 2 4)
    add_gpu_kernel(layernorm_full_synth_b${_b}_cc_kernel
        INCLUDES ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
        SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_full_kernel.c
        DEFINES LN_DMODEL=128u LN_CHUNKS=4u LN_TOKENS=${_b}u)
    add_gpu_kernel(resid_add16_synth_b${_b}_cc_kernel
        INCLUDES ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
        SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/resid_add16_kernel.c
        DEFINES RA_COLS=128u RA_CHUNKS=4u RA_ROWS=${_b}u)
    list(APPEND _gpt2_batch_kernels
        layernorm_full_synth_b${_b}_cc_kernel resid_add16_synth_b${_b}_cc_kernel)
    list(APPEND _gpt2_batch_defs
        LAYERNORM_FULL_SYNTH_B${_b}_ELF="${layernorm_full_synth_b${_b}_cc_kernel_ELF}"
        RESID_ADD16_SYNTH_B${_b}_ELF="${resid_add16_synth_b${_b}_cc_kernel_ELF}")
endforeach()
# Real-width B-row builds (tests/layernorm_full_cc, tests/resid_add16_cc,
# tests/requant_epilog_cc). The requant pair serves BOTH widths.
foreach(_b 2 4 8 16)
    list(APPEND _gpt2_batch_kernels
        layernorm_full_b${_b}_cc_kernel resid_add16_b${_b}_cc_kernel
        requant_epilog_plain_b${_b}_cc_kernel requant_epilog_gelu_b${_b}_cc_kernel)
    # The requant pair keeps the producing directory's REQUANT_EPILOG_* spelling
    # (tests/requant_epilog_cc exports the same two macros for its own bench), so
    # one ELF is not reachable under two macro names.
    list(APPEND _gpt2_batch_defs
        LAYERNORM_FULL_B${_b}_ELF="${layernorm_full_b${_b}_cc_kernel_ELF}"
        RESID_ADD16_B${_b}_ELF="${resid_add16_b${_b}_cc_kernel_ELF}"
        REQUANT_EPILOG_PLAIN_B${_b}_ELF="${requant_epilog_plain_b${_b}_cc_kernel_ELF}"
        REQUANT_EPILOG_GELU_B${_b}_ELF="${requant_epilog_gelu_b${_b}_cc_kernel_ELF}")
endforeach()
gpt2_require_targets(_gpt2_batch_ok gpt2_decode_batch_kernels ${_gpt2_batch_kernels})
if(_gpt2_batch_ok)
    add_custom_target(gpt2_decode_batch_kernels ALL)
    add_dependencies(gpt2_decode_batch_kernels ${_gpt2_batch_kernels})
endif()

# --------------------------------------------------------------------------
# Phase 1B (project-plans/widely-weaving-wren.md): the BATCHED LOCKSTEP decode
# bench. B independent streams per step through gpt2_decode_batch.h's
# run_decode_step_batched. Synth CI (always runs, B in {2,4}, golden +
# stream-vs-solo + pad-row gates) and the two real gates (A: 16 identical study
# prompts vs the decode golden; B: 2 streams, one rotated prompt, stream-vs-solo
# with a positive control) which SKIP 77 without weights / decode goldens.
# NO new kernels: the row-count ELFs above plus the same matmul / attention
# builds the single-stream decode benches use.
# --------------------------------------------------------------------------
set(_gpt2_dbatch_needed
    ${_gpt2_chain_kernels} ${_gpt2_t1_kernels} ${_gpt2_synth_kernels}
    ${_gpt2_synth_t1_kernels} ${_gpt2_batch_kernels}
    attention_decode_batch_cc_kernel attention_decode_batch_synth_cc_kernel)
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
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc)
    target_compile_definitions(gpt2_decode_batch_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_t1_defs} ${_gpt2_synth_defs} ${_gpt2_synth_t1_defs}
        ATTENTION_DECODE_BATCH_ELF="${attention_decode_batch_cc_kernel_ELF}"
        ATTENTION_DECODE_BATCH_SYNTH_ELF="${attention_decode_batch_synth_cc_kernel_ELF}"
        ${_gpt2_batch_defs})
    if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
        target_include_directories(gpt2_decode_batch_cc_bench PRIVATE ${_gpt2_artifacts_dir})
        target_compile_definitions(gpt2_decode_batch_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
    endif()

    # Synthetic-small batched decode, always runs (no weights). d_model=128
    # (2 heads) -> matmul_shared's warp grid supports {1,2,4,8} but NOT 3 (see the
    # prefill synth note); the adversarial variant uses 2 warps, which also drops
    # the decode matmuls off the MM_MT16 4-warp path onto the classic M=64 build.
    add_test(NAME gpt2_decode_batch_synth COMMAND gpt2_decode_batch_cc_bench)
    add_test(NAME gpt2_decode_batch_synth_b1 COMMAND gpt2_decode_batch_cc_bench --batch 1)
    add_test(NAME gpt2_decode_batch_synth_b4 COMMAND gpt2_decode_batch_cc_bench --batch 4)
    add_test(NAME gpt2_decode_batch_synth_w2 COMMAND gpt2_decode_batch_cc_bench --num-warps=2)
    # Attention-arm A/B (project-plans/widely-weaving-wren.md Phase 2). The three
    # entries above take the shape-aware default (batched at B >= 2); this one
    # forces the v1 LOOPED arm so it stays exercised as the bit-exactness oracle.
    # Either way the bench's cross-arm gate runs the batch through BOTH arms.
    add_test(NAME gpt2_decode_batch_synth_looped
             COMMAND gpt2_decode_batch_cc_bench --looped-attention)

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
    # tree. CTest keeps both at --steps 2 (the standing-regression bound, plan
    # Risk #5); longer traces and the per-B perf sweep are run by hand.
    add_test(NAME gpt2_decode_batch_real_a COMMAND gpt2_decode_batch_cc_bench --real
             --batch 16 --steps 2 --artifacts-dir=${_gpt2_artifacts_dir})
    add_test(NAME gpt2_decode_batch_real_b COMMAND gpt2_decode_batch_cc_bench --real
             --batch 2 --steps 2 --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_decode_batch_real_a gpt2_decode_batch_real_b
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

set(_gpt2_gen_needed
    ${_gpt2_chain_kernels} ${_gpt2_t1_kernels} ${_gpt2_synth_kernels}
    ${_gpt2_synth_t1_kernels})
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
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc)
    target_compile_definitions(gpt2_decode_gen_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_t1_defs} ${_gpt2_synth_defs} ${_gpt2_synth_t1_defs})
    if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
        target_include_directories(gpt2_decode_gen_cc_bench PRIVATE ${_gpt2_artifacts_dir})
        target_compile_definitions(gpt2_decode_gen_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
    endif()

    # Synthetic-small decode-loop generation, always runs (no weights). d_model=128
    # (2 heads) -> matmul_shared warp-grid supports {1,2,4,8} but NOT 3 (see the
    # prefill synth note); adversarial variant uses 2 warps.
    add_test(NAME gpt2_decode_gen_synth COMMAND gpt2_decode_gen_cc_bench)
    add_test(NAME gpt2_decode_gen_synth_w2 COMMAND gpt2_decode_gen_cc_bench --num-warps=2)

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
set(_gpt2_generate_needed ${_gpt2_chain_kernels} ${_gpt2_t1_kernels})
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
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc)
    target_compile_definitions(gpt2_generate_cc_bench PRIVATE
        ${_gpt2_chain_defs} ${_gpt2_t1_defs})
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
endif()
