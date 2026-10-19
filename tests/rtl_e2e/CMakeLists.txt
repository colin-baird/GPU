# RTL end-to-end differential collateral: tiny hand-written .S programs that
# both the perf_sim backend and (once it exists) the RTL backend run with
# byte-identical command lines, compared through the runner's --dump-mem
# capture by run_kernel_diff.sh. See kernels.manifest for what each program
# covers and how the entries are specified.

find_program(RISCV_CC
    NAMES riscv64-unknown-elf-gcc riscv32-unknown-elf-gcc riscv64-elf-gcc)

if(NOT RISCV_CC)
    message(STATUS "Skipping rtl_e2e programs: RISC-V cross-compiler not found")
    return()
endif()

set(RTL_E2E_PROGRAMS
    s2_store_stride
    s3_load_store
    s4_smem_roundtrip
    s5_divergence
    s6_muldiv_sfu
    s7_barrier
    s8_tensor_small
    s9_cpasync
    s10_tensor_warps8
    s11_tensor_two_tiles
    s12_tensor_stage_visibility
    s13_csr_partial_launch
    s14_cpasync_wbstall
    s15_csr_sm_identity
    s16_gbarrier)

set(RTL_E2E_ELFS "")
foreach(prog IN LISTS RTL_E2E_PROGRAMS)
    set(elf ${CMAKE_CURRENT_BINARY_DIR}/${prog}.elf)
    add_custom_command(
        OUTPUT ${elf}
        COMMAND ${RISCV_CC}
                -march=rv32im_zicsr
                -mabi=ilp32
                -nostdlib
                -nostartfiles
                # The .S sources are C-preprocessed; tests/common carries the
                # shared tensor/divergence/SHST .insn macros.
                -I ${CMAKE_SOURCE_DIR}/tests/common
                -T ${CMAKE_CURRENT_SOURCE_DIR}/link.ld
                -o ${elf}
                ${CMAKE_CURRENT_SOURCE_DIR}/programs/${prog}.S
        DEPENDS
            ${CMAKE_CURRENT_SOURCE_DIR}/link.ld
            ${CMAKE_CURRENT_SOURCE_DIR}/programs/${prog}.S
            ${CMAKE_SOURCE_DIR}/tests/common/tensor_isa_macros.inc
        VERBATIM)
    list(APPEND RTL_E2E_ELFS ${elf})
endforeach()

add_custom_target(rtl_e2e_programs ALL DEPENDS ${RTL_E2E_ELFS})

# Every memory-image differential runs through run_kernel_diff.sh against this
# build; the arguments after the test name pick the manifest and the backends.
function(add_kernel_diff_test name)
    add_test(NAME ${name}
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_kernel_diff.sh
                     --build-dir ${CMAKE_BINARY_DIR}
                     ${ARGN})
endfunction()

# Self-check mode: perf_sim on both sides of the differential. It proves the
# harness, the manifest and the programs themselves -- every entry runs clean
# and every dumped region is non-empty -- with no RTL backend present. The same
# driver takes --backend-b rtl once that backend lands.
add_kernel_diff_test(rtl_e2e_self_check
    --backend-a perf_sim
    --backend-b perf_sim)

# The issue-stream differential's self-check: perf_sim on both sides through
# run_issue_diff.sh and tools/issue_stream_diff.py must report zero divergence
# on every entry. It proves the driver, the comparator's parser/alignment/
# sequence matching and the trace's determinism; the cross-backend form
# (--backend-b rtl) is a DIAGNOSTIC for the sim-vs-RTL realignment work, not
# a gate, because the two schedules are not yet cycle-identical.
add_test(NAME rtl_e2e_issue_diff_self_check
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_issue_diff.sh
                 --build-dir ${CMAKE_BINARY_DIR}
                 --backend-a perf_sim
                 --backend-b perf_sim
                 --quiet)

# The cross-backend differential: perf_sim against the RTL backend, over the
# WHOLE manifest — every bring-up program byte-compared between the timing
# model and the Verilated SM. This is the gate the whole tree exists for.
if(TARGET sm_top_harness)
    add_kernel_diff_test(rtl_e2e_backend_diff
        --backend-a perf_sim
        --backend-b rtl)

    # The scratchpad-geometry refusal: the DUT elaborates §5.7's scratchpad
    # as a package constant, so a config naming another size (or bank count)
    # must be refused up front rather than run on a machine whose narrow
    # address fields would alias a larger staging map onto the low region.
    # PASS_REGULAR_EXPRESSION makes the refusal message the contract; the
    # exit code (LOAD_CONFIG) is checked by the shell wrapper.
    add_test(NAME rtl_e2e_smem_geometry_refused
             COMMAND bash -c
                 "$<TARGET_FILE:gpu_sim> --backend=rtl --shared-mem-size-words=10240 \
                  ${CMAKE_CURRENT_BINARY_DIR}/s2_store_stride.elf; test $? -eq 4")
    set_tests_properties(rtl_e2e_smem_geometry_refused PROPERTIES
        PASS_REGULAR_EXPRESSION "differs from the elaborated scratchpad")

    # The RISC-V compliance sweep on the RTL backend (rv32ui + rv32um, 46
    # ELFs, ~3 s wall): the fast RTL-backend gate subset of tier 1. Requires
    # the riscv-isa ELFs to have been built (that suite's Makefile); the
    # script reports the absence rather than silently passing.
    add_test(NAME rtl_e2e_compliance
             COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/../riscv-isa/run_tests.sh
                     --backend=rtl
                     --sim=$<TARGET_FILE:gpu_sim>)
endif()

# ---- the multi-SM differentials (multi_sm*.manifest, `sms=` entries) --------
# The kernels are kernel_cc (the target benchmark language), built through
# add_gpu_kernel; their ELFs land beside the .S programs' in this binary dir.
# One ELF per kernel serves every SM count: the shape is read from the
# sm_id / num_sms / num_warps CSRs, and the manifests pick it.
set(RTL_E2E_MULTI_SM_KERNELS
    multi_sm_partition
    multi_sm_gbar
    multi_sm_split
    multi_sm_exchange)

include(${CMAKE_SOURCE_DIR}/kernel_cc/cmake/AddGpuKernel.cmake OPTIONAL)
if(COMMAND add_gpu_kernel)
    foreach(kernel IN LISTS RTL_E2E_MULTI_SM_KERNELS)
        add_gpu_kernel(${kernel}_kernel
            SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kernels/${kernel}.c)
        # Built with the .S programs (add_gpu_kernel targets are not ALL).
        add_dependencies(rtl_e2e_programs ${kernel}_kernel)
    endforeach()

    set(_multi_sm2 ${CMAKE_CURRENT_SOURCE_DIR}/multi_sm.manifest)
    set(_multi_sm6 ${CMAKE_CURRENT_SOURCE_DIR}/multi_sm6.manifest)

    # The timing machine against the memory-image golden, 2 SMs, no
    # Verilator: perf_sim --functional-only runs the SMs as sequential
    # per-epoch slices (the golden), the other side the lockstep N-SM timing
    # machine behind its port splitters. The memory image is the functional
    # model's either way, but the lockstep machine interleaves the SMs'
    # functional execution by its own schedule, so an epoch the timing
    # machine released early (a store or a read on the wrong side of a grid
    # barrier) diverges here. Also proves the manifest and the kernels.
    add_kernel_diff_test(rtl_e2e_soc_self_check
        --manifest ${_multi_sm2}
        --backend-a perf_sim --extra-a --functional-only
        --backend-b perf_sim)

    # The same cross-check at the six-SM deployment shape, once over the
    # fixed-latency channels and once over the F2 HBM fabric (hbm_f2: the
    # shared 32-pseudo-channel engine and the bridge's read-after-write
    # holds, the timing that most reorders the SMs' traffic).
    add_kernel_diff_test(rtl_e2e_soc6_timing_diff
        --manifest ${_multi_sm6}
        --backend-a perf_sim --extra-a --functional-only
        --backend-b perf_sim)
    add_kernel_diff_test(rtl_e2e_soc6_hbm_diff
        --manifest ${_multi_sm6}
        --backend-a perf_sim --extra-a --functional-only
        --backend-b perf_sim --extra-b --memory-backend=hbm_f2)

    # The multi-SM cross-backend differentials — the multi-SM correctness
    # gates. At 2 SMs: perf_sim's lockstep timing machine against the
    # concurrent Verilated machine (whose RESULT lines also put the two
    # machines' cycle counts side by side). At the six-SM deployment shape:
    # the epoch-rotation golden against the six-SM Verilated machine.
    # rtl_e2e_soc6_timing_diff checks the six-SM lockstep machine against the
    # same golden, so the six-SM RTL is covered against it transitively.
    if(TARGET soc_top_harness)
        add_kernel_diff_test(rtl_e2e_soc_diff
            --manifest ${_multi_sm2}
            --backend-a perf_sim
            --backend-b rtl_soc)
    endif()
    if(TARGET soc_top6_harness)
        add_kernel_diff_test(rtl_e2e_soc6_diff
            --manifest ${_multi_sm6}
            --backend-a perf_sim --extra-a --functional-only
            --backend-b rtl_soc)
    endif()
endif()
