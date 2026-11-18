cmake_minimum_required(VERSION 3.16)
project(gpu VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BUILD_TESTS "Build tests" ON)
if(BUILD_TESTS)
    enable_testing()
endif()

set(GPU_MAX_WARPS "8" CACHE STRING "Maximum resident warps per SM (compile-time array bound)")

# Instruction-BRAM size (spec §4.1, default 32 KB = 8192 instructions). Single
# source of truth shared by the simulator (SimConfig::instruction_mem_size_bytes,
# via a compile definition in sim/), the kernel_cc linker script (configured
# below), and the RTL harnesses, which static_assert their elaborated
# IMEM_WORDS against it. Raising it costs target-FPGA BRAM, so do it
# deliberately; see resources/kernel_cc_programming_model.md. A build
# directory configured before a change of this default keeps its cached value:
# reconfigure with -DGPU_INSTR_MEM_BYTES=<bytes> (or drop the cache entry).
set(GPU_INSTR_MEM_BYTES "32768" CACHE STRING "Instruction memory size in bytes")

# kernel_cc: CUDA-flavored C/C++ kernel authoring frontend (compiles to RISC-V
# ELF via riscv-gcc; see resources/kernel_cc_programming_model.md). Configure the
# linker script with the IMEM size and the runtime data-memory map, then expose
# the add_gpu_kernel() helper.
set(KERNEL_CC_DIR ${CMAKE_SOURCE_DIR}/kernel_cc)
set(GPU_KERNEL_LD ${CMAKE_BINARY_DIR}/gpu_kernel.ld)
set(IMEM_BYTES ${GPU_INSTR_MEM_BYTES})

# The runtime data-memory map (the .rodata/.data/.bss region and the per-gwarp
# stack reservation) is defined ONCE, in kernel_cc/runtime/gpu_memory_map.h,
# which the host benches include to keep their data clear of it. The linker
# script is configured from the same #defines, so the two cannot drift.
set(GPU_MEMORY_MAP_H ${KERNEL_CC_DIR}/runtime/gpu_memory_map.h)
function(gpu_memory_map_value NAME OUT_VAR)
    file(STRINGS ${GPU_MEMORY_MAP_H} _line
         REGEX "^#define[ \t]+${NAME}[ \t]+(0x[0-9A-Fa-f]+|[0-9]+)u?")
    if(NOT _line MATCHES "^#define[ \t]+${NAME}[ \t]+(0x[0-9A-Fa-f]+|[0-9]+)")
        message(FATAL_ERROR "gpu_memory_map.h: no literal #define for ${NAME}")
    endif()
    set(${OUT_VAR} ${CMAKE_MATCH_1} PARENT_SCOPE)
endfunction()
gpu_memory_map_value(GPU_KERNEL_RUNTIME_BASE RUNTIME_BASE)
gpu_memory_map_value(GPU_STACK_TOP           STACK_TOP)
gpu_memory_map_value(GPU_STACK_GWARP_BLOCKS  STACK_GWARP_BLOCKS)
gpu_memory_map_value(GPU_STACK_BLOCK_BYTES   STACK_BLOCK_BYTES)
gpu_memory_map_value(GPU_STACK_SKEW_BYTES    STACK_SKEW_BYTES)
math(EXPR STACK_BOTTOM "${STACK_TOP} - ${STACK_GWARP_BLOCKS} * ${STACK_BLOCK_BYTES}"
     OUTPUT_FORMAT HEXADECIMAL)
math(EXPR RUNTIME_DATA_BYTES "${STACK_BOTTOM} - ${RUNTIME_BASE}" OUTPUT_FORMAT HEXADECIMAL)
math(EXPR STACK_SKEW_DIP "(${STACK_GWARP_BLOCKS} - 1) * ${STACK_SKEW_BYTES}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GPU_MEMORY_MAP_H})
configure_file(${KERNEL_CC_DIR}/runtime/gpu_kernel.ld.in ${GPU_KERNEL_LD} @ONLY)
include_directories(${KERNEL_CC_DIR}/runtime)  # gpu_memory_map.h for host-side code
include(${KERNEL_CC_DIR}/cmake/AddGpuKernel.cmake)

add_subdirectory(sim)

# The Verilated full-SM harness library (rtl/harness/sm_top/): the host-side
# driver that stands in for the absent CSR/DMA control plane around
# rtl/core/sm_top.sv. Added BEFORE runner/ so a runner RTL backend can link it,
# and after sim/ because it links gpu_sim_lib for the program and SFU-image
# parsers the perf_sim backend already uses. Skips itself with a warning when
# Verilator is absent.
add_subdirectory(rtl/harness/sm_top)

# The Verilated multi-SM harness library (rtl/harness/soc_top/): the same
# stand-in around rtl/core/soc_top.sv, for the runner rtl_soc backend and the
# soc smoke suite. Same placement rationale as the single-SM harness.
add_subdirectory(rtl/harness/soc_top)

# The Verilated F2 CL-core harness library (rtl/harness/cl_core/): the host
# itself rather than a stand-in — rtl/core/cl_core.sv carries its own control
# plane, so the harness drives the two host faces and the AXI3 memory planes.
# Same placement rationale as the other two.
add_subdirectory(rtl/harness/cl_core)

add_subdirectory(runner)
add_subdirectory(rtl)

if(BUILD_TESTS)
    add_subdirectory(tests/matmul)
    add_subdirectory(tests/matmul_shared)
    add_subdirectory(tests/gemv)
    add_subdirectory(tests/fused_linear_activation)
    add_subdirectory(tests/softmax_row)
    add_subdirectory(tests/embedding_gather)
    add_subdirectory(tests/layernorm_lite)
    add_subdirectory(tests/synthetic)

    # RTL end-to-end differential collateral: the hand-written .S bring-up
    # programs and the backend-vs-backend driver comparing their --dump-mem
    # captures. Registers a self-check test (perf_sim on both sides); the same
    # driver takes --backend-b rtl once that backend exists.
    add_subdirectory(tests/rtl_e2e)

    # C/C++ kernel ports (kernel_cc frontend), each parity-checked against the
    # hand-written assembly kernel of the same name.
    add_subdirectory(tests/gemv_cc)
    add_subdirectory(tests/matmul_shared_cc)
    add_subdirectory(tests/copy_bw_cc)
    add_subdirectory(tests/fused_linear_activation_cc)
    add_subdirectory(tests/softmax_row_cc)
    add_subdirectory(tests/embedding_gather_cc)
    add_subdirectory(tests/layernorm_lite_cc)

    # SFU compiled-C demonstration benches (kernel_cc frontend): softmax_cc
    # exercises EXP2NEG + IN-KERNEL RECIP_NORM (shared-memory cross-lane
    # reduction), rmsnorm_cc exercises RSQRT on an in-kernel sum of squares.
    # Both verify bit-exactly against sfu_evaluate on the loaded SFU image.
    add_subdirectory(tests/softmax_cc)
    add_subdirectory(tests/rmsnorm_cc)

    # Warp-divergence demonstration workload (kernel_cc frontend; no
    # hand-written assembly counterpart): a ragged-row GEMV whose
    # bounds-guard early return genuinely diverges when `rows` is not a
    # multiple of 32.
    add_subdirectory(tests/gemv_ragged_cc)

    # MLP-forward inference test bench: the first end-to-end chain (gather ->
    # linear+SiLU -> linear -> RMSNorm -> logits) across warps in one launch,
    # verified bit-exact against a host-side reference chain.
    add_subdirectory(tests/mlp_forward_cc)

    # LayerNorm-full test bench: mean-subtracted LayerNorm with per-channel
    # gamma/beta fold, int16 in / int8 out -- the first kernel to compute real
    # GPT-2 math (bit-identical to tools/gpt2_model.py `_ln_apply`). Synthetic
    # bench (CI) + opt-in --real mode that computes layer-0 ln1 on real
    # weights and checks it bit-exact against the fixed-point reference
    # model's golden.
    add_subdirectory(tests/layernorm_full_cc)

    # Softmax-causal test bench: the in-kernel CAUSAL softmax epilog for
    # GPT-2 attention -- int32 [T][T] scores -> max-scaled int8 P (masked
    # entries 0) + int32 row denominators, bit-identical to
    # tools/gpt2_model.py `_attention_fixed`'s softmax steps. Synthetic-only
    # (no P golden in the artifact set by design; real validation arrives
    # end-to-end in attention_head_cc). Runtime row-max + sum SMEM+BARRIER
    # trees.
    add_subdirectory(tests/softmax_causal_cc)

    # Attention context epilog: attention_head's phase 7b (per-row
    # RECIP_NORM + per-column requant) as a standalone elementwise launch
    # reading its int32 P.V accumulator from DRAM.
    # The ONE new kernel of the DECOMPOSED prefill-attention path, which lifts
    # the fixed T=64 prompt ceiling by keeping the [T][T] score matrix in DRAM
    # and expressing the two matmuls as ordinary matmul_shared launches.
    # Synthetic weights-free CI bench, element-exact vs the single-copy stage
    # golden the fused attention golden also calls. Added BEFORE
    # attention_head_cc / gpt2_prefill_cc, which link its ELF.
    add_subdirectory(tests/attn_ctx_epilog_cc)

    # Attention-head test bench: single-head causal attention (T=64,
    # head_dim=64) -- int8 Q/K/V from DRAM -> int8 context, chaining the
    # computed-operand K-transpose staging, Q.K^T, inline causal-softmax,
    # P.V, and the RECIP_NORM + per-column requant epilog in one launch.
    # Bit-identical to tools/gpt2_model.py `_attention_fixed` (one head).
    # Synthetic bench (CI) + a K-transpose repack measurement + opt-in
    # --real mode (all 12 layer-0 heads bit-exact vs the fixed-point
    # reference model's golden).
    add_subdirectory(tests/attention_head_cc)

    # GPT-2 block building blocks: the two new elementwise epilog kernels the
    # block chain needs, each with a synthetic weights-free CI bench
    # bit-exact vs a C++ golden. requant_epilog is the int32->int8 projection
    # requant (PLAIN + GELU modes); resid_add16 is the int16 static residual
    # carry add.
    add_subdirectory(tests/requant_epilog_cc)
    add_subdirectory(tests/resid_add16_cc)

    # GPT-2 prefill: the multi-launch plumbing (a 512 MiB memory map, the
    # host-side launch sequencer, artifact-blob loading) and the full
    # 12-layer prefill producing next-token logits bit-exact to the
    # fixed-point reference model (gpt2_prefill_cc_bench), plus a
    # synthetic-small always-run CI regression. Added AFTER the block-stage
    # kernel subdirs (layernorm_full / attention_head / matmul_shared /
    # requant_epilog / resid_add16) since it reuses their ELFs.
    add_subdirectory(tests/gpt2_prefill_cc)

    # GPT-2 block-0 end-to-end: one full transformer block (real layer-0
    # weights) chained as 20+ fine-grained host launches via the launch
    # sequencer, every stage bit-exact vs its fixed-point reference model's
    # golden. Reuses the layernorm_full / attention_head / matmul_shared /
    # requant_epilog / resid_add16 ELFs (subdirs above), so it is added
    # after them. Real-only (SKIPs without models/gpt2/artifacts/).
    add_subdirectory(tests/gpt2_block_cc)

    # GPT-2 decode-shaped kernels: variable-T single-row decode attention for
    # all heads of one layer. Consumes the pinned KV-cache layout
    # (tests/gpt2_decode_cc/gpt2_decode_layout.h) as an INCLUDE path only (headers
    # need no target ordering), so it is added BEFORE gpt2_decode_cc — whose
    # decode-step bench links the attention_decode_cc_kernel ELF.
    add_subdirectory(tests/attention_decode_cc)

    # GPT-2 autoregressive decode + KV cache: the KV-cache memory map
    # (gpt2_decode_layout.h) + host decode harness. The kvinit bench
    # drives the shared prefill chain (tests/gpt2_prefill_cc/gpt2_prefill_chain.h)
    # with a post-qkv K/V-harvest hook; the decode-step bench runs one
    # full decode step end-to-end (run_decode_step, gpt2_decode_step.h) reusing
    # the block-stage, t1 single-token, and attention_decode ELFs. Added AFTER
    # gpt2_prefill_cc / attention_decode_cc / the kernel subdirs it reuses.
    add_subdirectory(tests/gpt2_decode_cc)

    # Cross-stage accessor naming lint, enforcement mode (any
    # finding fails the test). Use `tools/lint_timing_naming.py
    # --report-only` locally to inspect findings without failing.
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME timing_naming_lint
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/lint_timing_naming.py
                         --compile-db ${CMAKE_BINARY_DIR}/compile_commands.json
                         --sim-root ${CMAKE_SOURCE_DIR}/sim)
        add_test(NAME timing_naming_lint_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_lint_timing_naming.py)
        # No plan-document references in source files: comments must be
        # timeless (rationale stated in place or in the spec, never a pointer
        # into project-plans/). Use `tools/lint_no_plan_refs.py --report-only`
        # locally to inspect findings without failing.
        add_test(NAME no_plan_refs_lint
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/lint_no_plan_refs.py
                         --repo-root ${CMAKE_SOURCE_DIR})
        add_test(NAME signal_diagram_ast_snapshot
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tests/test_signal_diagram.py)
        # The comment-only checker (tools/check_comment_only.py) is the
        # proof behind a "this change touched comments only" claim; its
        # tests pin that a one-token code change or a moved tool-read
        # comment fails it.
        add_test(NAME check_comment_only
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_check_comment_only.py)
        # Comment lints over the simulator and RTL sources (the rule is
        # resources/cpp_coding_standard.md section Comments). History: rounds,
        # probe and defect ids, dates, fit figures, line citations. Budget: a
        # ratchet on each file's header, longest block and comment words in
        # tools/comment_budget.json. References: a cited spec section, path
        # or simulator symbol must exist.
        add_test(NAME history_vocab_lint
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/lint_history_vocab.py
                         --repo-root ${CMAKE_SOURCE_DIR})
        add_test(NAME comment_budget_lint
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/lint_comment_budget.py
                         --repo-root ${CMAKE_SOURCE_DIR})
        add_test(NAME comment_refs_lint
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/lint_comment_refs.py
                         --repo-root ${CMAKE_SOURCE_DIR})
        add_test(NAME history_vocab_lint_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_lint_history_vocab.py)
        add_test(NAME comment_budget_lint_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_lint_comment_budget.py)
        add_test(NAME comment_refs_lint_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_lint_comment_refs.py)
        # The simulator's timing constants against the RTL packages: the same
        # offsets, depths and geometry are typed by hand on both sides.
        add_test(NAME sim_rtl_constants
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/check_sim_rtl_constants.py
                         --cxx ${CMAKE_CXX_COMPILER})
        add_test(NAME sim_rtl_constants_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_check_sim_rtl_constants.py)
        set_tests_properties(sim_rtl_constants_selftest PROPERTIES
                             ENVIRONMENT "CXX=${CMAKE_CXX_COMPILER}")
        # Each rtl/*.f against the closure of its top's instantiations and
        # package imports, with every package listed before its users.
        add_test(NAME rtl_filelists
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/gen_rtl_filelists.py --check)
        add_test(NAME rtl_filelists_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_gen_rtl_filelists.py)
        # The RTL style rules slang-tidy does not check, reported without
        # failing until the tree is clean.
        add_test(NAME rtl_style_lint
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/lint_rtl_style.py
                         --report-only --summary)
        add_test(NAME rtl_style_lint_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_lint_rtl_style.py)
        set_tests_properties(signal_diagram_ast_snapshot PROPERTIES
                             ENVIRONMENT "GPU_SIGNAL_COMPILE_DB=${CMAKE_BINARY_DIR}/compile_commands.json")
        # Divergence instrumentation pass: CFG/IPDOM/insertion snapshots,
        # --verify structural checks, static depth/span rejection, and
        # assemble-clean checks on the real kernel fixtures (assembly steps
        # skip gracefully when no RISC-V cross-compiler is present).
        add_test(NAME divergence_pass
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_divergence_pass.py)
        # Spill-interleave pass: per-lane-stack -> interleaved-arena rewrite
        # (off(sp) accesses -> tp-relative) snapshots, all-or-nothing bail
        # semantics, and the static stack-depth hard error. Assembly steps
        # skip gracefully when no RISC-V cross-compiler is present.
        add_test(NAME spill_interleave_pass
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/test_spill_interleave_pass.py)
        # Tensor operand SMEM layout checker: proves, for each candidate tile
        # placement, whether cooperative staging is bank-conflict-free AND the
        # spec §4.6.1 stream contract C1-C3 holds. Self-validating -- it exits
        # nonzero if its model fails to reproduce the two MEASURED facts about
        # the shipping layout (degree-8 staging, zero stream violations), so a
        # drift in the kernel's layout that invalidates the model is caught.
        add_test(NAME tensor_layout_check
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/tensor_layout_check.py)
        # GPT-2 fixed-point reference model self-test: tiny synthetic config
        # (no weights) exercising the V1-V4 quantize+forward paths, every
        # chk* guard, determinism, and a float-vs-quant sanity bound. Fast,
        # CI-able; the real-weights `quant`/`emit` paths need models/gpt2/.
        add_test(NAME gpt2_model_selftest
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_SOURCE_DIR}/tools/gpt2_model.py selftest)
        # `ctest -L lint`: the source-tree checks and their self-tests.
        set_property(TEST timing_naming_lint timing_naming_lint_selftest
                          no_plan_refs_lint check_comment_only
                          history_vocab_lint comment_budget_lint comment_refs_lint
                          history_vocab_lint_selftest comment_budget_lint_selftest
                          comment_refs_lint_selftest sim_rtl_constants
                          sim_rtl_constants_selftest rtl_filelists rtl_filelists_selftest
                          rtl_style_lint rtl_style_lint_selftest
                     APPEND PROPERTY LABELS lint)
    endif()

    # RTL workload trace replay (ladder rung L2): the capture fixtures name the
    # workload bench targets as their test commands, so this is added AFTER
    # every tests/ subdirectory that provides one.
    add_subdirectory(rtl/tb/replay)

    # RTL random lockstep cosim (ladder rung L3). Added after rtl/tb/replay:
    # it links that harness's support library rather than duplicating the
    # seeded operand generator and the divergence report shape.
    add_subdirectory(rtl/tb/lockstep)

    # Labels for the tests registered in other directories: the simulator's
    # Catch2 suites and the RTL replay (L2) and lockstep (L3) rungs. Setting a
    # property on another directory's tests needs CMake 3.28.
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
        foreach(_dir_label IN ITEMS "sim/tests|sim_unit" "rtl/tb/replay|rtl_l2"
                                    "rtl/tb/lockstep|rtl_l3")
            string(REPLACE "|" ";" _dir_label "${_dir_label}")
            list(GET _dir_label 0 _dir)
            list(GET _dir_label 1 _label)
            get_property(_dir_tests DIRECTORY ${_dir} PROPERTY TESTS)
            if(_dir_tests)
                set_property(TEST ${_dir_tests} DIRECTORY ${_dir}
                             APPEND PROPERTY LABELS ${_label})
            endif()
        endforeach()
    endif()

    # `cmake --build build --target check` — the parallel test sweep. Every
    # test is one single-threaded simulator process and every number the suite
    # reports is a SIMULATED quantity (cycles, issued instructions, IPC), so
    # concurrency changes only how long the sweep takes, never what it
    # measures. The long real-weights GPT-2 benches dominate wall time and
    # each holds a ~0.5 GB memory map, so the level is capped rather than set
    # to the raw core count. Bare `ctest` stays serial (CTest has no
    # configure-time default); export CTEST_PARALLEL_LEVEL to change that for
    # direct invocations.
    #
    # Tests labeled real_long (the multi-minute Python-validated inference
    # sweeps: gpt2_generate_real_long, gpt2_prefill_real_ref_t200/t288) are
    # excluded from `check` — they multiply the sweep's wall clock by an order
    # of magnitude and one of them is RUN_SERIAL. They are NOT part of the
    # regression gate, and label filtering alone is not the enforcement:
    # each is wrapped in tests/common/long_test_guard.sh, which turns any
    # ctest invocation lacking GPU_RUN_LONG_TESTS=1 (bare `ctest`, `ctest -j`,
    # `ctest -R gpt2`, even `ctest -L real_long`) into an instant SKIP.
    # `check-long` is the one flow that sets the opt-in, and runs only on
    # explicit request — never as a default step of any validation flow.
    include(ProcessorCount)
    ProcessorCount(GPU_HOST_CPUS)
    if(GPU_HOST_CPUS EQUAL 0)
        set(GPU_HOST_CPUS 1)
    endif()
    if(GPU_HOST_CPUS GREATER 8)
        set(GPU_TEST_PARALLEL_LEVEL 8)
    else()
        set(GPU_TEST_PARALLEL_LEVEL ${GPU_HOST_CPUS})
    endif()
    # GPU_SIM_THREADS=1: see SimConfig::sim_threads.
    add_custom_target(check
                      COMMAND ${CMAKE_COMMAND} -E env GPU_SIM_THREADS=1
                              ${CMAKE_CTEST_COMMAND} --output-on-failure
                              -j ${GPU_TEST_PARALLEL_LEVEL}
                              -LE real_long
                      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
                      COMMENT "Running GPU_SIM_THREADS=1 ctest -j${GPU_TEST_PARALLEL_LEVEL} -LE real_long"
                      USES_TERMINAL)
    add_custom_target(check-long
                      COMMAND ${CMAKE_COMMAND} -E env GPU_RUN_LONG_TESTS=1
                              GPU_SIM_THREADS=1
                              ${CMAKE_CTEST_COMMAND} --output-on-failure
                              -j ${GPU_TEST_PARALLEL_LEVEL}
                              -L real_long
                      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
                      COMMENT "Running GPU_RUN_LONG_TESTS=1 GPU_SIM_THREADS=1 ctest -j${GPU_TEST_PARALLEL_LEVEL} -L real_long"
                      USES_TERMINAL)
endif()
