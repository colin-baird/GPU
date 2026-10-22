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

# The memory flags of the CL core's HBM fabric arms, named identically on both
# sides: the simulator's hbm_f2 fabric under the CL harness elaboration's
# address map (SLICE_REMAP=0, CH_SEL_LSB=12), and one engine channel, since
# every access below 512 MB lands on pseudo-channel 0 under that map.
set(_cl_hbm_flags --memory-backend=hbm_f2 --hbm-slice-map=passthrough
                  --hbm-ch-sel-lsb=12 --hbm-dram-channels=1)
set(_cl_hbm_extra_a "")
set(_cl_hbm_extra_b "")
foreach(_flag IN LISTS _cl_hbm_flags)
    list(APPEND _cl_hbm_extra_a --extra-a ${_flag})
    list(APPEND _cl_hbm_extra_b --extra-b ${_flag})
endforeach()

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
    # The run must exit LOAD_CONFIG (4) AND print the refusal; both are
    # checked in the shell, since a PASS_REGULAR_EXPRESSION property alone
    # would ignore the exit code.
    add_test(NAME rtl_e2e_smem_geometry_refused
             COMMAND bash -c
                 "out=$($<TARGET_FILE:gpu_sim> --backend=rtl --shared-mem-size-words=10240 \
                  ${CMAKE_CURRENT_BINARY_DIR}/s2_store_stride.elf 2>&1); rc=$?; \
                  printf '%s\\n' \"$out\"; \
                  test $rc -eq 4 && grep -qF -- 'differs from the elaborated scratchpad' <<< \"$out\"")

    # The bring-up programs on the 1-SM F2 CL core with the simulator's HBM
    # fabric behind its bridges (`--backend=rtl_cl --memory-backend=hbm_f2`,
    # the elaboration's address map named on both sides; see rtl_e2e_cl_*
    # below): the HBM fabric mode's smoke, every program byte-compared.
    if(TARGET cl_core_harness_sms2 AND GPU_SIM_USE_DRAMSIM3)
        add_kernel_diff_test(rtl_e2e_cl_hbm_smoke
            --backend-a perf_sim ${_cl_hbm_extra_a}
            --backend-b rtl_cl ${_cl_hbm_extra_b})

        # The HBM fabric mode's address-map refusal: the elaboration's bridges
        # are SLICE_REMAP=0 and its splitters CH_SEL_LSB=12, so a config naming
        # another map would time every access on pseudo-channels the RTL never
        # addresses. Each arm must exit LOAD_CONFIG (4) AND name the flags to
        # pass; both are checked in the shell, since a PASS_REGULAR_EXPRESSION
        # property alone would ignore the exit code.
        set(_cl_hbm_refusals
            "default_map|--memory-backend=hbm_f2|--hbm-slice-map=passthrough --hbm-ch-sel-lsb=12"
            "deploy_lsb|--memory-backend=hbm_f2 --hbm-slice-map=passthrough|--hbm-slice-map=passthrough --hbm-ch-sel-lsb=12"
            "identity_map|--memory-backend=hbm_f2 --hbm-slice-map=identity --hbm-ch-sel-lsb=12|--hbm-slice-map=passthrough --hbm-ch-sel-lsb=12"
            "channels|--memory-backend=hbm_f2 --hbm-slice-map=passthrough --hbm-ch-sel-lsb=12 --hbm-channels-per-sm=2|--hbm-channels-per-sm=4")
        foreach(_refusal IN LISTS _cl_hbm_refusals)
            string(REPLACE "|" ";" _parts "${_refusal}")
            list(GET _parts 0 _name)
            list(GET _parts 1 _flags)
            list(GET _parts 2 _named)
            add_test(NAME rtl_e2e_cl_hbm_refused_${_name}
                     COMMAND bash -c
                         "out=$($<TARGET_FILE:gpu_sim> --backend=rtl_cl ${_flags} \
                          ${CMAKE_CURRENT_BINARY_DIR}/s2_store_stride.elf 2>&1); rc=$?; \
                          printf '%s\\n' \"$out\"; \
                          test $rc -eq 4 && grep -qF -- '${_named}' <<< \"$out\"")
        endforeach()
    endif()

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

    # The simulation thread count is a wall-time knob only. Each entry of the
    # six-SM manifest runs on perf_sim at --sim-threads=1 and again at N,
    # under the same memory flags on both sides; --compare-output requires
    # the whole runner output byte-identical (every cycle count and Stats
    # line, and stderr) on top of the result regions. Over the fixed,
    # dramsim3 and hbm_f2 backends at N = 4 and 32; hbm_f2 again under an
    # identity map striped at bit 12 over eight channels per SM, which puts
    # the traffic on eight pseudo-channels at once (the default map keeps it
    # on pseudo-channel 0, saturated), so several channels' completions share
    # the DRAM engine's threaded ticks; and the per-cycle text trace, which
    # every SM writes to stderr from inside its tick, at N = 4.
    # FLAGS go on both sides' command lines; TESTS, when given, narrows the
    # run to those manifest entries.
    function(add_sim_threads_identity_test name threads)
        cmake_parse_arguments(_id "" "" "FLAGS;TESTS" ${ARGN})
        set(_extra --extra-a --sim-threads=1 --extra-b --sim-threads=${threads})
        foreach(_flag IN LISTS _id_FLAGS
                ITEMS --dramsim3-output-dir=${CMAKE_CURRENT_BINARY_DIR}/${name}.dram)
            list(APPEND _extra --extra-a ${_flag} --extra-b ${_flag})
        endforeach()
        foreach(_entry IN LISTS _id_TESTS)
            list(APPEND _extra --test ${_entry})
        endforeach()
        add_kernel_diff_test(${name}
            --manifest ${_multi_sm6}
            --backend-a perf_sim --backend-b perf_sim --compare-output
            ${_extra})
    endfunction()
    foreach(_n 4 32)
        add_sim_threads_identity_test(rtl_e2e_soc6_sim_threads_fixed_t${_n} ${_n}
            FLAGS --memory-backend=fixed)
    endforeach()
    add_sim_threads_identity_test(rtl_e2e_soc6_sim_threads_trace_fixed_t4 4
        FLAGS --memory-backend=fixed --trace)
    if(GPU_SIM_USE_DRAMSIM3)
        set(_dram_ini --dramsim3-config-path=${CMAKE_SOURCE_DIR}/sim/configs/dram/DDR3_4Gb_x16_800.ini)
        # multi_sm6_exchange_w4 is left out on dramsim3: there it never
        # reaches its first release (every SM parked with its ready plane
        # up), at any thread count.
        set(_dram_entries multi_sm6_partition multi_sm6_gbar multi_sm6_gbar_w4
                          multi_sm6_split multi_sm6_exchange)
        foreach(_n 4 32)
            add_sim_threads_identity_test(rtl_e2e_soc6_sim_threads_dramsim3_t${_n} ${_n}
                FLAGS --memory-backend=dramsim3 ${_dram_ini}
                TESTS ${_dram_entries})
            add_sim_threads_identity_test(rtl_e2e_soc6_sim_threads_hbm_t${_n} ${_n}
                FLAGS --memory-backend=hbm_f2)
        endforeach()
        add_sim_threads_identity_test(rtl_e2e_soc6_sim_threads_hbm_spread_t4 4
            FLAGS --memory-backend=hbm_f2 --hbm-slice-map=identity --hbm-ch-sel-lsb=12
                  --hbm-channels-per-sm=8)
        add_sim_threads_identity_test(rtl_e2e_soc6_sim_threads_trace_hbm_t4 4
            FLAGS --memory-backend=hbm_f2 --trace)
    endif()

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

    # The same golden against the 2-SM F2 CL core (`--backend=rtl_cl`): the
    # concurrent machine behind its control plane, the real Avalon->AXI3
    # bridges and their clock crossings — once over the harness's own
    # fixed-latency slaves, once over the simulator's HBM fabric (switch,
    # controller latencies, DRAMSim3 pseudo-channels) behind the bridges' AXI
    # faces. The fabric arm names the elaboration's address map on both sides,
    # and one engine channel: every access below 512 MB lands on
    # pseudo-channel 0 under that map.
    if(TARGET cl_core_harness_sms2)
        add_kernel_diff_test(rtl_e2e_cl_diff
            --manifest ${_multi_sm2}
            --backend-a perf_sim
            --backend-b rtl_cl)
        if(GPU_SIM_USE_DRAMSIM3)
            add_kernel_diff_test(rtl_e2e_cl_hbm_diff
                --manifest ${_multi_sm2}
                --backend-a perf_sim ${_cl_hbm_extra_a}
                --backend-b rtl_cl ${_cl_hbm_extra_b})
        endif()
    endif()
endif()
