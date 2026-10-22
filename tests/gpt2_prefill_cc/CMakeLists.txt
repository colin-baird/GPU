# GPT-2 prefill: the multi-launch plumbing the rest of this bench builds on --
# a 256 MiB memory map, a host-side launch sequencer
# (tests/common/launch_sequencer.h), and artifact loading. NO new simulator
# behavior; this is bench-side infrastructure.
#
# Two smoke KERNELS local to this dir (plumbing fixtures, deliberately NOT in
# kernel_cc/examples/): a producer that writes a per-(warp,lane) pattern and a
# DIFFERENT consumer ELF that verifies it and writes a transformed pattern.
# Both share gpt2_layout.h with the host bench so the map/pattern cannot drift.
# add_gpu_kernel skips gracefully without the RISC-V cross-compiler / python3.
add_gpu_kernel(gpt2_smoke_producer INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/smoke_producer_kernel.c)
add_gpu_kernel(gpt2_smoke_consumer INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/smoke_consumer_kernel.c)
# Dedicated always-panic fixture: exercises gpu_panic() + the sequencer's panic
# handling (its ebreak is at the kernel entry, not after a ret, so it is not
# speculatively decoded in a branch shadow -- see smoke_consumer_kernel.c).
add_gpu_kernel(gpt2_smoke_panic INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/smoke_panic_kernel.c)

if(NOT TARGET gpt2_smoke_producer OR NOT TARGET gpt2_smoke_consumer
        OR NOT TARGET gpt2_smoke_panic)
    return()
endif()

add_executable(gpt2_smoke gpt2_smoke.cpp)
add_dependencies(gpt2_smoke gpt2_smoke_producer gpt2_smoke_consumer gpt2_smoke_panic)
target_link_libraries(gpt2_smoke PRIVATE gpu_sim_lib)
target_include_directories(gpt2_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

set(_gpt2_artifacts_dir ${CMAKE_SOURCE_DIR}/models/gpt2/artifacts)
target_compile_definitions(gpt2_smoke PRIVATE
    SMOKE_PRODUCER_ELF="${gpt2_smoke_producer_ELF}"
    SMOKE_CONSUMER_ELF="${gpt2_smoke_consumer_ELF}"
    SMOKE_PANIC_ELF="${gpt2_smoke_panic_ELF}"
    GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")

# The generated manifest is optional: when it exists (weights prepared), expose
# its byte offsets to the artifact-load spot-checks; otherwise the bench falls
# back to a coarse start/end check and the artifact test SKIPs at runtime.
if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
    target_include_directories(gpt2_smoke PRIVATE ${_gpt2_artifacts_dir})
    target_compile_definitions(gpt2_smoke PRIVATE GPT2_HAVE_MANIFEST=1)
endif()

# gpt2_launch_smoke: always runs, no weights. Two entries mirror the mlp bench's
# adversarial num_warps=3 partitioning (odd warp count crosses the barrier and
# the producer/consumer hand-off with a non-power-of-two resident set).
add_test(NAME gpt2_launch_smoke COMMAND gpt2_smoke --mode=launch)
add_test(NAME gpt2_launch_smoke_w3 COMMAND gpt2_smoke --mode=launch --num-warps=3)

# gpt2_artifact_load: opt-in. Loads the 164 MB blob and verifies it against the
# file + manifest; SKIPs (exit 77) when models/gpt2/artifacts/ is absent.
add_test(NAME gpt2_artifact_load COMMAND gpt2_smoke --mode=artifact
         --artifacts-dir=${_gpt2_artifacts_dir})
set_tests_properties(gpt2_artifact_load PROPERTIES SKIP_RETURN_CODE 77)

# ============================================================================
# gpt2_prefill_cc_bench — the full 12-layer prefill bench, plus a
# synthetic-small (2 layers, d_model=128) always-run CI regression.
# ============================================================================

# Re-dimensioned variant ELFs for the synthetic-small config (d_model=128,
# d_ff=512). Same kernel SOURCES as the 768-wide production ELFs; the params
# headers #ifndef-guard LN_DMODEL/LN_CHUNKS and RA_COLS/RA_CHUNKS so a DEFINES
# override re-tiles them. NOT new kernels (this is host orchestration) —
# alternate-dimension builds of existing kernels for the small CI config.
add_gpu_kernel(layernorm_full_synth_cc_kernel
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_full_kernel.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
    DEFINES LN_DMODEL=128u LN_CHUNKS=4u)
# The split-row LayerNorm (LN_SPLIT) at the same synth width, for the synth
# decode chains' one- and two-row LayerNorm stages.
add_gpu_kernel(layernorm_split_synth_cc_kernel
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/layernorm_full_kernel.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
    DEFINES LN_DMODEL=128u LN_CHUNKS=4u LN_SPLIT=1)
add_gpu_kernel(resid_add16_synth_cc_kernel
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/resid_add16_kernel.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
    DEFINES RA_COLS=128u RA_CHUNKS=4u)

# FUSED-EPILOG matmul variants (same matmul_shared source; MM_FUSE selects the
# writeback epilog per tests/matmul_shared_cc/matmul_fused_params.h). These
# replace the standalone requant_epilog / resid_add16 launches in the prefill
# chain, applying the epilog math directly to the TMEMRD readback — deleting
# the int32-C DRAM round trip and hiding the elementwise work in the matmul's
# idle issue slots. Same -O1 / spill rationale as matmul_shared_cc_kernel.
add_gpu_kernel(matmul_fused_plain_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=1)
add_gpu_kernel(matmul_fused_gelu_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=2)
add_gpu_kernel(matmul_fused_resid_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=3)

# MM_SHADOW_EPILOG builds of the same three fused variants: the requant/GELU/
# residual epilog of SM tile N runs while the array streams tile N+1's
# already-enqueued TMMAs, out of the warp's second TMEM accumulator parity.
# Selected by the bench's --shadow-matmul; results are bit-identical by
# contract, so the synth chain gate below is a direct A/B on the whole fused
# chain.
add_gpu_kernel(matmul_fused_plain_shadow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=1 MM_SHADOW_EPILOG=1)
add_gpu_kernel(matmul_fused_gelu_shadow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=2 MM_SHADOW_EPILOG=1)
add_gpu_kernel(matmul_fused_resid_shadow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=3 MM_SHADOW_EPILOG=1)

# MM_WARP_SPEC builds of the same three fused variants: warp 0 steers the whole
# 64x128 SM tile while warps 1..7 run the requant / GELU / residual epilog of
# the PREVIOUS TMEM parity inside the array's compute window. Selected by the
# bench's --wspec-matmul (num_warps == 8 only); results are bit-identical by
# contract, so the synth chain gate below is a direct A/B on the whole fused
# chain.
add_gpu_kernel(matmul_fused_plain_wspec_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_gemm.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=1)
add_gpu_kernel(matmul_fused_gelu_wspec_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_gemm.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=2)
add_gpu_kernel(matmul_fused_resid_wspec_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_gemm.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=3)

# NARROW-M builds of the same three fused variants, for the decode step's
# projections: the data-parallel MM_MT16 shape (the fixed-backend narrow slot)
# and the warp-specialized matmul_narrow.c shape (the modelled-memory narrow
# slot), launched on 4 warps. arg3's M field is the LIVE row count (a decode
# step's B streams), and the epilog stores only those rows, so the one-row
# requant / GELU / residual launches disappear from the step.
add_gpu_kernel(matmul_fused_plain_mt16_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=1 MM_MT16=1)
add_gpu_kernel(matmul_fused_gelu_mt16_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=2 MM_MT16=1)
add_gpu_kernel(matmul_fused_resid_mt16_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=3 MM_MT16=1)
add_gpu_kernel(matmul_fused_plain_narrow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_narrow.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=1)
add_gpu_kernel(matmul_fused_gelu_narrow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_narrow.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=2)
add_gpu_kernel(matmul_fused_resid_narrow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_narrow.c
    INCLUDES ${CMAKE_SOURCE_DIR}/tests/matmul_shared_cc
    DEFINES MM_FUSE=3)

# The bench reuses the same six block-stage ELFs as gpt2_block_cc, plus the two
# synth variants above. It builds only when every required kernel target exists
# (a weights-free checkout still configures cleanly; --real SKIPs at runtime).
set(_gpt2_prefill_needed
    layernorm_full_cc_kernel attention_head_cc_kernel matmul_shared_cc_kernel
    requant_epilog_plain_cc_kernel requant_epilog_gelu_cc_kernel
    resid_add16_cc_kernel layernorm_full_synth_cc_kernel resid_add16_synth_cc_kernel
    matmul_fused_plain_cc_kernel matmul_fused_gelu_cc_kernel
    matmul_fused_resid_cc_kernel matmul_shared_mt16_cc_kernel
    matmul_narrow_cc_kernel
    matmul_shared_shadow_cc_kernel matmul_shared_mt16_shadow_cc_kernel
    matmul_fused_plain_shadow_cc_kernel matmul_fused_gelu_shadow_cc_kernel
    matmul_fused_resid_shadow_cc_kernel matmul_shared_wspec_cc_kernel
    matmul_fused_plain_wspec_cc_kernel matmul_fused_gelu_wspec_cc_kernel
    matmul_fused_resid_wspec_cc_kernel
    # The DECOMPOSED prefill-attention arm's two extra kernels: the S matmul
    # and the P.V matmul reuse matmul_shared, so only the softmax and the new
    # context epilog are additions.
    softmax_causal_cc_kernel attn_ctx_epilog_cc_kernel)
set(_gpt2_prefill_ok TRUE)
foreach(_t ${_gpt2_prefill_needed})
    if(NOT TARGET ${_t})
        message(STATUS "Skipping gpt2_prefill_cc_bench: kernel target ${_t} not built")
        set(_gpt2_prefill_ok FALSE)
    endif()
endforeach()

if(_gpt2_prefill_ok)
    add_executable(gpt2_prefill_cc_bench gpt2_prefill_cc_bench.cpp)
    add_dependencies(gpt2_prefill_cc_bench ${_gpt2_prefill_needed})
    target_link_libraries(gpt2_prefill_cc_bench PRIVATE gpu_sim_lib)
    target_include_directories(gpt2_prefill_cc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/tests/attention_head_cc
        ${CMAKE_SOURCE_DIR}/tests/requant_epilog_cc
        ${CMAKE_SOURCE_DIR}/tests/layernorm_full_cc
        ${CMAKE_SOURCE_DIR}/tests/resid_add16_cc
        ${CMAKE_SOURCE_DIR}/tests/softmax_causal_cc
        ${CMAKE_SOURCE_DIR}/tests/attn_ctx_epilog_cc)
    target_compile_definitions(gpt2_prefill_cc_bench PRIVATE
        LAYERNORM_FULL_ELF="${layernorm_full_cc_kernel_ELF}"
        ATTENTION_HEAD_ELF="${attention_head_cc_kernel_ELF}"
        MATMUL_SHARED_ELF="${matmul_shared_cc_kernel_ELF}"
        REQUANT_PLAIN_ELF="${requant_epilog_plain_cc_kernel_ELF}"
        REQUANT_GELU_ELF="${requant_epilog_gelu_cc_kernel_ELF}"
        RESID_ADD16_ELF="${resid_add16_cc_kernel_ELF}"
        LAYERNORM_FULL_SYNTH_ELF="${layernorm_full_synth_cc_kernel_ELF}"
        RESID_ADD16_SYNTH_ELF="${resid_add16_synth_cc_kernel_ELF}"
        MATMUL_FUSED_PLAIN_ELF="${matmul_fused_plain_cc_kernel_ELF}"
        MATMUL_FUSED_GELU_ELF="${matmul_fused_gelu_cc_kernel_ELF}"
        MATMUL_FUSED_RESID_ELF="${matmul_fused_resid_cc_kernel_ELF}"
        MATMUL_MT16_ELF="${matmul_shared_mt16_cc_kernel_ELF}"
        MATMUL_NARROW_ELF="${matmul_narrow_cc_kernel_ELF}"
        MATMUL_SHARED_SHADOW_ELF="${matmul_shared_shadow_cc_kernel_ELF}"
        MATMUL_MT16_SHADOW_ELF="${matmul_shared_mt16_shadow_cc_kernel_ELF}"
        MATMUL_FUSED_PLAIN_SHADOW_ELF="${matmul_fused_plain_shadow_cc_kernel_ELF}"
        MATMUL_FUSED_GELU_SHADOW_ELF="${matmul_fused_gelu_shadow_cc_kernel_ELF}"
        MATMUL_FUSED_RESID_SHADOW_ELF="${matmul_fused_resid_shadow_cc_kernel_ELF}"
        MATMUL_SHARED_WSPEC_ELF="${matmul_shared_wspec_cc_kernel_ELF}"
        MATMUL_FUSED_PLAIN_WSPEC_ELF="${matmul_fused_plain_wspec_cc_kernel_ELF}"
        MATMUL_FUSED_GELU_WSPEC_ELF="${matmul_fused_gelu_wspec_cc_kernel_ELF}"
        MATMUL_FUSED_RESID_WSPEC_ELF="${matmul_fused_resid_wspec_cc_kernel_ELF}"
        MATMUL_FUSED_PLAIN_MT16_ELF="${matmul_fused_plain_mt16_cc_kernel_ELF}"
        MATMUL_FUSED_GELU_MT16_ELF="${matmul_fused_gelu_mt16_cc_kernel_ELF}"
        MATMUL_FUSED_RESID_MT16_ELF="${matmul_fused_resid_mt16_cc_kernel_ELF}"
        MATMUL_FUSED_PLAIN_NARROW_ELF="${matmul_fused_plain_narrow_cc_kernel_ELF}"
        MATMUL_FUSED_GELU_NARROW_ELF="${matmul_fused_gelu_narrow_cc_kernel_ELF}"
        MATMUL_FUSED_RESID_NARROW_ELF="${matmul_fused_resid_narrow_cc_kernel_ELF}"
        SOFTMAX_CAUSAL_ELF="${softmax_causal_cc_kernel_ELF}"
        ATTN_CTX_EPILOG_ELF="${attn_ctx_epilog_cc_kernel_ELF}"
        SFU_IMAGE_PATH="${CMAKE_SOURCE_DIR}/tests/common/sfu_gpt2_image.bin"
        GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")
    if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
        target_include_directories(gpt2_prefill_cc_bench PRIVATE ${_gpt2_artifacts_dir})
        target_compile_definitions(gpt2_prefill_cc_bench PRIVATE GPT2_HAVE_MANIFEST=1)
    endif()
    # --rtl runs the chain's launches on the Verilated full SM
    # (tests/common/rtl_launch_runner.h). The harness exists only where
    # Verilator does, so the flag compiles in conditionally and a tree without
    # it still builds this bench.
    if(TARGET sm_top_harness)
        target_link_libraries(gpt2_prefill_cc_bench PRIVATE sm_top_harness)
        target_compile_definitions(gpt2_prefill_cc_bench PRIVATE GPT2_HAVE_RTL_LAUNCH=1)
    endif()
    # --rtl-cl runs the whole chain on one Verilated CL core over its CSR /
    # load-window host surface (tests/common/cl_launch_runner.h), the same
    # conditional shape. The x0 library is the one a bench links; the X-unique
    # variant serves the RTL tier gates.
    if(TARGET cl_core_harness)
        target_link_libraries(gpt2_prefill_cc_bench PRIVATE cl_core_harness)
        target_compile_definitions(gpt2_prefill_cc_bench PRIVATE GPT2_HAVE_CL_LAUNCH=1)
        # --rtl-cl --num-sms=2 runs the chain on the two-SM elaboration.
        if(TARGET cl_core_harness_sms2)
            target_link_libraries(gpt2_prefill_cc_bench PRIVATE cl_core_harness_sms2)
            target_compile_definitions(gpt2_prefill_cc_bench PRIVATE GPT2_HAVE_CL_LAUNCH_SMS2=1)
        endif()
        # The launch-runner path's one standing per-commit gate: the synthetic
        # chain (18 launches, no weights, ~20 s) bit-exact through ONE
        # powered-up CL core over the CSR/load-window surface. The two decode
        # chains stay run-on-demand — same path, 3-5x the wall time.
        add_test(NAME gpt2_prefill_cc_synth_rtl_cl
                 COMMAND gpt2_prefill_cc_bench --rtl-cl)
        # The multi-SM chain on the two-SM Verilated CL core (soc_top, both
        # SMs' bridges and CDCs): T = 40 runs the decomposed arm in head-slot
        # rounds and every projection column-split over both SMs, bit-exact.
        if(TARGET cl_core_harness_sms2)
            add_test(NAME gpt2_prefill_cc_synth_rtl_cl_sms2
                     COMMAND gpt2_prefill_cc_bench --rtl-cl --num-sms=2 --seq-len=40)
        endif()
    endif()

    # Synthetic-small end-to-end, always runs (no weights). d_model=128 (2 heads)
    # -> matmul_shared's N%(32*n_blocks) tiling supports {1,2,4,8} warps but NOT 3
    # (n_blocks=3 needs N%96==0, which the 128-wide proj/fc2 and 256-wide lm_head
    # columns violate), so the adversarial variant uses a valid non-8 partition (2
    # warps -> n_blocks 2 vs 4).
    add_test(NAME gpt2_prefill_cc_synth COMMAND gpt2_prefill_cc_bench)
    add_test(NAME gpt2_prefill_cc_synth_w2 COMMAND gpt2_prefill_cc_bench --num-warps=2)

    # Same synthetic chain on the MM_SHADOW_EPILOG matmul builds — the only
    # always-run bit-exactness gate on the fused shadow variants (MM_FUSE 1/2/3
    # end to end plus the classic lm_head), and the one that proves the parity
    # flip survives 20+ launches per layer. The same-warp TMEMRD hazard checker
    # is fatal by default, so a mis-timed shadow readback aborts the run.
    add_test(NAME gpt2_prefill_cc_synth_shadow COMMAND gpt2_prefill_cc_bench --shadow-matmul)
    add_test(NAME gpt2_prefill_cc_synth_shadow_w2 COMMAND gpt2_prefill_cc_bench
             --shadow-matmul --num-warps=2)

    # Same synthetic chain on the MM_WARP_SPEC matmul builds — the always-run
    # bit-exactness gate on the FUSED fleet epilogs (MM_FUSE 1/2/3 driven
    # cross-warp out of the previous TMEM parity, plus the classic wspec
    # lm_head). MM_WARP_SPEC requires 8 resident warps, so the bench SKIPs
    # (exit 77) at any other count; the w2 entry proves that gate fires rather
    # than silently running the wrong shape.
    add_test(NAME gpt2_prefill_cc_synth_wspec COMMAND gpt2_prefill_cc_bench --wspec-matmul)
    add_test(NAME gpt2_prefill_cc_synth_wspec_w2 COMMAND gpt2_prefill_cc_bench
             --wspec-matmul --num-warps=2)
    set_tests_properties(gpt2_prefill_cc_synth_wspec_w2 PROPERTIES SKIP_RETURN_CODE 77)

    # Same synthetic chain forced through the DECOMPOSED attention arm: four
    # DRAM-staged launches per head instead of the fused single launch. At
    # T == 64 the decomposed path is NOT production -- the shape-aware arm
    # select keeps the fused kernel -- so this is purely the always-run A/B
    # gate that the decomposed chain the T > 64 work will use is bit-exact end
    # to end.
    add_test(NAME gpt2_prefill_cc_synth_decomposed
             COMMAND gpt2_prefill_cc_bench --decomposed-attn)
    add_test(NAME gpt2_prefill_cc_synth_decomposed_w2
             COMMAND gpt2_prefill_cc_bench --decomposed-attn --num-warps=2)

    # ARBITRARY-LENGTH synthetic prefill: the same 2-layer chain at T=160,
    # i.e. T_padM 192 (64-granular matmul M) and T_padN 256 (128-granular
    # score columns). This is the always-run CI gate on every padded path at
    # once -- padded matmul rows, runtime elementwise row counts, the
    # decomposed attention arm at a non-64 length, and the causal masking of
    # padded score columns -- all against the same C++ stage goldens the T=64
    # chain uses. The w4 entry re-tiles the warp grid (m_bands 1 -> 32-row M
    # tiles) over the same shape.
    add_test(NAME gpt2_prefill_cc_synth_t160 COMMAND gpt2_prefill_cc_bench --seq-len=160)
    add_test(NAME gpt2_prefill_cc_synth_t160_w4 COMMAND gpt2_prefill_cc_bench
             --seq-len=160 --num-warps=4)
    # A SHORTER-than-64 prompt is the other padded case: T_padM 64 with 24 padded
    # matmul rows, and the decomposed arm at t_len < the tile.
    add_test(NAME gpt2_prefill_cc_synth_t40 COMMAND gpt2_prefill_cc_bench --seq-len=40)

    # Real 12-layer prefill: opt-in, SKIPs (exit 77) without models/gpt2/artifacts/.
    # Generous timeout (the 50304-wide lm_head is the single biggest matmul).
    add_test(NAME gpt2_prefill_cc_real COMMAND gpt2_prefill_cc_bench --real
             --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_prefill_cc_real PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 7200)

    # Real 12-layer prefill forced through the DECOMPOSED attention arm: the
    # end-to-end bit-exactness gate on the arm at real weights (same last-token
    # logits, same argmax 262). Opt-in; measures the decomposition overhead
    # against the fused production number.
    add_test(NAME gpt2_prefill_cc_real_decomposed COMMAND gpt2_prefill_cc_bench --real
             --decomposed-attn --artifacts-dir=${_gpt2_artifacts_dir})
    set_tests_properties(gpt2_prefill_cc_real_decomposed
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 7200)

    # MULTI-SM prefill on the lockstep machine (launch_sequencer.h), the same
    # synthetic chain bit-exact at every SM count. The synth model has 2 heads,
    # so the entries cover both attention policies: the fused arm in head-slot
    # rounds with idle SMs (sms6), the decomposed arm in rounds (t40_sms2) and
    # split per head over more SMs than heads (t40_sms3, the uneven column
    # split), the warp-specialized matmuls, and hbm_f2 with the weights placed
    # in HBM slice 1.
    add_test(NAME gpt2_prefill_cc_synth_sms2 COMMAND gpt2_prefill_cc_bench --num-sms=2)
    add_test(NAME gpt2_prefill_cc_synth_sms6 COMMAND gpt2_prefill_cc_bench --num-sms=6)
    add_test(NAME gpt2_prefill_cc_synth_t40_sms2 COMMAND gpt2_prefill_cc_bench
             --seq-len=40 --num-sms=2)
    add_test(NAME gpt2_prefill_cc_synth_t40_sms3 COMMAND gpt2_prefill_cc_bench
             --seq-len=40 --num-sms=3)
    add_test(NAME gpt2_prefill_cc_synth_wspec_sms6 COMMAND gpt2_prefill_cc_bench
             --wspec-matmul --seq-len=40 --num-sms=6)
    add_test(NAME gpt2_prefill_cc_synth_hbm_sms6 COMMAND gpt2_prefill_cc_bench
             --memory-backend=hbm_f2 --seq-len=40 --num-sms=6)
    # The simulation thread count is a wall-time knob only: the six-SM chain
    # (every stage's launches, each ended by the machine's DONE join) gives
    # the same --json at one thread and at four, on the fixed backend and on
    # hbm_f2, where the DRAM engine's channel ticks share the pool with the
    # SM ticks.
    add_test(NAME gpt2_prefill_cc_synth_sms6_threads_identity
             COMMAND bash ${CMAKE_SOURCE_DIR}/tests/common/sim_threads_json_identity.sh
                     --threads 4 -- $<TARGET_FILE:gpt2_prefill_cc_bench> --num-sms=6)
    add_test(NAME gpt2_prefill_cc_synth_hbm_sms6_threads_identity
             COMMAND bash ${CMAKE_SOURCE_DIR}/tests/common/sim_threads_json_identity.sh
                     --threads 4 -- $<TARGET_FILE:gpt2_prefill_cc_bench>
                     --memory-backend=hbm_f2 --seq-len=40 --num-sms=6)

    # MULTI-SM REAL prefill: a 12-token prompt gated bit-exact against the
    # fixed-point reference on five SMs -- the decomposed arm in head-slot
    # rounds of 5 + 5 + 2 heads (a partial round) and every projection split
    # unevenly (18 / 6 / 24 / 6 tiles over 5). Opt-in like the real gates
    # above (SKIP 77 without weights or numpy); a few minutes.
    add_test(NAME gpt2_prefill_real_ref_t12_sms5
             COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/gpt2_prefill_ref.py
                     --prompt-len 12 --num-sms 5 --build-dir ${CMAKE_BINARY_DIR}
                     --model-dir ${CMAKE_SOURCE_DIR}/models/gpt2)
    set_tests_properties(gpt2_prefill_real_ref_t12_sms5
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)

    # ARBITRARY-LENGTH REAL prefill. The committed per-stage goldens exist only
    # for the 64-token study prompt, so these lengths are gated against the
    # fixed-point reference model's golden instead: tools/gpt2_prefill_ref.py
    # tokenizes a prompt, truncates it to an exact length, gets
    # `gpt2_model.py gen-ref`'s int32 last-token logits row + argmax for those
    # very ids, and requires the simulator to reproduce both bit-exactly.
    # Opt-in (numpy + weights + a built bench; SKIP 77 otherwise). Each runs a
    # multi-minute Python reference forward pass plus a >64-token prefill
    # simulation, so both carry the real_long label and sit behind the
    # long_test_guard.sh opt-in gate: every ctest invocation skips them
    # instantly unless GPU_RUN_LONG_TESTS=1 is set. Run them via the
    # `check-long` target (which sets it) when the arbitrary-length
    # real-prefill gate is needed.
    #   t200 — a NON-multiple of 64 and of 128: T_padM 256, T_padN 256.
    #   t288 — beyond 256 with a T_padN that differs from T_padM (320 vs 384).
    add_test(NAME gpt2_prefill_real_ref_t200
             COMMAND bash ${CMAKE_SOURCE_DIR}/tests/common/long_test_guard.sh
                     python3 ${CMAKE_SOURCE_DIR}/tools/gpt2_prefill_ref.py
                     --prompt-len 200 --build-dir ${CMAKE_BINARY_DIR}
                     --model-dir ${CMAKE_SOURCE_DIR}/models/gpt2)
    add_test(NAME gpt2_prefill_real_ref_t288
             COMMAND bash ${CMAKE_SOURCE_DIR}/tests/common/long_test_guard.sh
                     python3 ${CMAKE_SOURCE_DIR}/tools/gpt2_prefill_ref.py
                     --prompt-len 288 --build-dir ${CMAKE_BINARY_DIR}
                     --model-dir ${CMAKE_SOURCE_DIR}/models/gpt2)
    set_tests_properties(gpt2_prefill_real_ref_t200 gpt2_prefill_real_ref_t288
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 14400
                                    LABELS real_long)
endif()
