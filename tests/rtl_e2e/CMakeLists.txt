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
    s9_cpasync)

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

# The cross-backend differential: perf_sim against the RTL backend, over the
# entries the RTL currently executes correctly end to end. This is the gate the
# whole tree exists for, so the exclusions below are deliberately narrow and
# each names the defect that keeps its entry out.
#
#   s6_muldiv_sfu, s8_tensor_small -- back-to-back multi-line stores drop the
#       final 32 B write beat of the earlier store (UNTESTED.md).
#   s7_barrier, s9_cpasync -- multi-warp memory traffic wedges the LSU.
#
# Restoring an entry is deleting its --test line, so the gate grows back one
# defect at a time.
if(TARGET sm_top_harness)
    add_test(NAME rtl_e2e_backend_diff
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_kernel_diff.sh
                     --build-dir ${CMAKE_BINARY_DIR}
                     --backend-a perf_sim
                     --backend-b rtl
                     --test s2_store_stride
                     --test s3_load_store
                     --test s4_smem_roundtrip
                     --test s5_divergence)
endif()
