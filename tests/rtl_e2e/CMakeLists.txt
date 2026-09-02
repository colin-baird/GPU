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

# Self-check mode: perf_sim on both sides of the differential. It proves the
# harness, the manifest and the programs themselves -- every entry runs clean
# and every dumped region is non-empty -- with no RTL backend present. The same
# driver takes --backend-b rtl once that backend lands.
add_test(NAME rtl_e2e_self_check
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_kernel_diff.sh
                 --build-dir ${CMAKE_BINARY_DIR}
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
    add_test(NAME rtl_e2e_backend_diff
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_kernel_diff.sh
                     --build-dir ${CMAKE_BINARY_DIR}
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

# ---- the multi-SM differential (multi_sm.manifest, `sms=` entries) ----------
# The kernel is kernel_cc (the target benchmark language), built through
# add_gpu_kernel; its ELF lands beside the .S programs' in this binary dir.
include(${CMAKE_SOURCE_DIR}/kernel_cc/cmake/AddGpuKernel.cmake OPTIONAL)
if(COMMAND add_gpu_kernel)
    add_gpu_kernel(multi_sm_partition_kernel
        SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kernels/multi_sm_partition.c)
    add_gpu_kernel(multi_sm_gbar_kernel
        SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kernels/multi_sm_gbar.c)
    add_gpu_kernel(multi_sm_split_kernel
        SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kernels/multi_sm_split.c)
endif()

if(TARGET multi_sm_partition_kernel)
    # Built with the .S programs (add_gpu_kernel targets are not ALL).
    add_dependencies(rtl_e2e_programs multi_sm_partition_kernel)
    if(TARGET multi_sm_gbar_kernel)
        add_dependencies(rtl_e2e_programs multi_sm_gbar_kernel)
    endif()
    if(TARGET multi_sm_split_kernel)
        add_dependencies(rtl_e2e_programs multi_sm_split_kernel)
    endif()

    # Self-check: perf_sim's sequential per-SM slices against themselves —
    # proves the manifest, the kernel and the slice loop with no Verilator.
    add_test(NAME rtl_e2e_soc_self_check
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_kernel_diff.sh
                     --build-dir ${CMAKE_BINARY_DIR}
                     --manifest ${CMAKE_CURRENT_SOURCE_DIR}/multi_sm.manifest
                     --backend-a perf_sim
                     --backend-b perf_sim)

    # The multi-SM cross-backend differential: the sequential-slice functional
    # golden against the concurrent 2-SM Verilated machine — the multi-SM
    # correctness gate.
    if(TARGET soc_top_harness)
        add_test(NAME rtl_e2e_soc_diff
                 COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_kernel_diff.sh
                         --build-dir ${CMAKE_BINARY_DIR}
                         --manifest ${CMAKE_CURRENT_SOURCE_DIR}/multi_sm.manifest
                         --backend-a perf_sim
                         --backend-b rtl_soc)
    endif()
endif()
