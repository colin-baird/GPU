# Workload trace replay (ladder rung L2, rtl/CLAUDE.md): the sim runs real
# benchmarks with the TENSOR boundary capture on, and these executables drive
# the captured stimulus into the shipped RTL units and compare every output at
# every clock edge.
#
# This lives in its own subdirectory, added from the root AFTER tests/, because
# the capture fixtures name the workload bench targets as their test commands.

find_program(VERILATOR_BIN verilator HINTS /opt/oss-cad-suite/bin)
if(NOT VERILATOR_BIN)
    message(WARNING "verilator not found - RTL replay harness not built")
    return()
endif()
find_package(verilator HINTS /opt/oss-cad-suite/share/verilator /opt/oss-cad-suite)
if(NOT verilator_FOUND)
    message(WARNING "verilator CMake package not found - RTL replay harness not built")
    return()
endif()

set(RTL_ROOT ${CMAKE_SOURCE_DIR}/rtl)

# The schema parser, time base, seeded operand generator, and schedule
# derivation — shared by both replay executables and by the self-test, so the
# thing the self-test pins is the thing the replays run.
add_library(rtl_replay_support STATIC
            boundary_trace.cpp
            replay_support.cpp
            replay_schedule.cpp)
target_include_directories(rtl_replay_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(rtl_replay_support PUBLIC gpu_sim_lib)

# Directed self-test: the section 2.2 swizzle round-trip against the sim's own
# tile-staging helper, the strict-parse contract, and the logical/real time
# base. Runs before any workload replay is meaningful.
add_executable(tb_rtl_replay_selftest tb_replay_selftest.cpp)
target_link_libraries(tb_rtl_replay_selftest PRIVATE rtl_replay_support catch_main)
target_compile_definitions(tb_rtl_replay_selftest PRIVATE
    TENSOR_BOUNDARY_GOLDEN_PATH="${CMAKE_SOURCE_DIR}/sim/tests/data/tensor_boundary_golden.trace")
add_test(NAME rtl_replay_selftest COMMAND tb_rtl_replay_selftest)

# rtl/CMakeLists.txt's reader resolves .f entries against its own directory,
# so this subdirectory needs its own copy anchored at the RTL root.
function(rtl_replay_read_filelist out_var flist_path)
    file(STRINGS ${flist_path} _lines ENCODING UTF-8)
    set(_files "")
    foreach(_line IN LISTS _lines)
        string(STRIP "${_line}" _line)
        if(_line STREQUAL "" OR _line MATCHES "^#")
            continue()
        endif()
        list(APPEND _files ${RTL_ROOT}/${_line})
    endforeach()
    set(${out_var} "${_files}" PARENT_SCOPE)
endfunction()

function(add_rtl_replay_exe name source flist top prefix)
    cmake_parse_arguments(ARG "" "" "EXTRA_SOURCES" ${ARGN})
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE rtl_replay_support)
    rtl_replay_read_filelist(_files ${RTL_ROOT}/${flist})
    verilate(${name}
             SOURCES ${_files} ${ARG_EXTRA_SOURCES}
             TOP_MODULE ${top}
             PREFIX ${prefix}
             VERILATOR_ARGS -Wall)
endfunction()

add_rtl_replay_exe(rtl_replay_tensor_array replay_tensor_array.cpp
                   tensor_array.f tensor_array Vtensor_array)
add_rtl_replay_exe(rtl_replay_tensor_mem replay_tensor_mem.cpp
                   tensor_mem.f tensor_mem Vtensor_mem)
add_rtl_replay_exe(rtl_replay_tensor_cmd_fe replay_tensor_cmd_fe.cpp
                   tensor_cmd_fe.f tensor_cmd_fe Vtensor_cmd_fe)
add_rtl_replay_exe(rtl_replay_tensor_stage replay_tensor_stage.cpp
                   tensor_stage.f tensor_stage Vtensor_stage)
add_rtl_replay_exe(rtl_replay_tensor_seq replay_tensor_seq.cpp
                   tensor_seq.f tensor_seq Vtensor_seq)
add_rtl_replay_exe(rtl_replay_tensor_drain replay_tensor_drain.cpp
                   tensor_drain.f tensor_drain Vtensor_drain)
# The cluster: the same corpus driven at the hierarchy node's OUTER edges, with
# every internal handoff the six rounds above supplied as stimulus now the
# cluster's own.
add_rtl_replay_exe(rtl_replay_tensor_cluster replay_tensor_cluster.cpp
                   tensor_core_cluster.f tensor_core_cluster
                   Vtensor_core_cluster)
# The composed node: the same corpus again, with the scratchpad-side streamer
# signals closed INSIDE the DUT. The operand bytes now come out of real banks
# the harness preloaded, and the capture's busy-delayed grant acquisitions are
# reproduced through the real SIMT push edge. The .vlt makes the three
# handshake-only signals of the closed edge readable in this build alone —
# nothing under rtl/core/ changes (see the file's own header).
add_rtl_replay_exe(rtl_replay_tensor_smem_cluster
                   replay_tensor_smem_cluster.cpp
                   tensor_smem_cluster.f tensor_smem_cluster
                   Vtensor_smem_cluster
                   EXTRA_SOURCES
                   ${CMAKE_CURRENT_SOURCE_DIR}/tensor_smem_cluster_probe.vlt)

# The external-memory transport, driven from the MEMORY capture stream
# (schema §4.6) rather than the TENSOR one. Its bus face is the shared Avalon
# slave model in FIXED mode, calibrated from the capture's own CONFIG line.
add_rtl_replay_exe(rtl_replay_lsu_mem_if replay_lsu_mem_if.cpp
                   lsu_mem_cluster.f lsu_mem_cluster Vlsu_mem_cluster)
target_include_directories(rtl_replay_lsu_mem_if PRIVATE ${RTL_ROOT}/tb/mem_common)

# ---- capture fixtures + retro-fill replays --------------------------------
#
# Each fixture runs one workload bench with the capture enabled, pinned to the
# single launch its replays consume (tests/common/tensor_boundary_capture.h).
# The pinned launch index and the bench arguments together are what keep tier 1
# in seconds: a bench that sweeps a verification matrix would otherwise dump
# every point.
set(RTL_REPLAY_TRACE_DIR ${CMAKE_BINARY_DIR}/rtl_replay_traces)
file(MAKE_DIRECTORY ${RTL_REPLAY_TRACE_DIR})

# The MEMORY capture's peer of the function below: same fixture shape, same
# per-launch pinning, a different environment switch and a different stream
# (schema §4.6). The two captures are independent channels, so a bench may be
# registered for either or both.
function(add_rtl_memory_replay_capture)
    cmake_parse_arguments(ARG "" "NAME;LAUNCH;BENCH" "ARGS" ${ARGN})
    if(NOT TARGET ${ARG_BENCH})
        message(STATUS "rtl replay: ${ARG_BENCH} not built - skipping ${ARG_NAME} memory capture")
        return()
    endif()
    set(_prefix ${RTL_REPLAY_TRACE_DIR}/mem_${ARG_NAME})
    add_test(NAME rtl_replay_memory_capture_${ARG_NAME}
             COMMAND ${ARG_BENCH} ${ARG_ARGS})
    set_tests_properties(rtl_replay_memory_capture_${ARG_NAME} PROPERTIES
        FIXTURES_SETUP rtl_replay_memory_trace_${ARG_NAME}
        ENVIRONMENT
            "GPU_SIM_MEM_BOUNDARY_TRACE=${_prefix};GPU_SIM_MEM_BOUNDARY_TRACE_LAUNCH=${ARG_LAUNCH}")
    set(rtl_replay_memory_trace_${ARG_NAME}
        ${_prefix}.${ARG_LAUNCH}.trace PARENT_SCOPE)
endfunction()

# capture_test: the CTest that produces the trace; launch: which launch of that
# bench carries the tensor traffic; the remaining arguments are the bench
# command line.
function(add_rtl_replay_capture)
    cmake_parse_arguments(ARG "" "NAME;LAUNCH;BENCH" "ARGS" ${ARGN})
    if(NOT TARGET ${ARG_BENCH})
        message(STATUS "rtl replay: ${ARG_BENCH} not built - skipping ${ARG_NAME} capture")
        return()
    endif()
    set(_prefix ${RTL_REPLAY_TRACE_DIR}/${ARG_NAME})
    add_test(NAME rtl_replay_capture_${ARG_NAME}
             COMMAND ${ARG_BENCH} ${ARG_ARGS})
    set_tests_properties(rtl_replay_capture_${ARG_NAME} PROPERTIES
        FIXTURES_SETUP rtl_replay_trace_${ARG_NAME}
        ENVIRONMENT
            "GPU_SIM_TENSOR_BOUNDARY_TRACE=${_prefix};GPU_SIM_TENSOR_BOUNDARY_TRACE_LAUNCH=${ARG_LAUNCH}")
    set(rtl_replay_trace_${ARG_NAME}
        ${_prefix}.${ARG_LAUNCH}.trace PARENT_SCOPE)
endfunction()

# One replay of one capture against one DUT, plus the two mutation gates.
function(add_rtl_replay_test)
    cmake_parse_arguments(ARG "" "NAME;WORKLOAD;EXE;TRACE;MAX_RECORDS" "" ${ARGN})
    if(NOT ARG_TRACE)
        return()
    endif()
    set(_cmd $<TARGET_FILE:${ARG_EXE}> --trace=${ARG_TRACE})
    if(ARG_MAX_RECORDS)
        list(APPEND _cmd --max-records=${ARG_MAX_RECORDS})
    endif()
    add_test(NAME ${ARG_NAME} COMMAND ${_cmd})
    set_tests_properties(${ARG_NAME} PROPERTIES
        FIXTURES_REQUIRED rtl_replay_trace_${ARG_WORKLOAD})
    # The mutation gate: a deliberately perturbed drive must be REPORTED as a
    # divergence, not merely fail. Without it a replay that silently checked
    # nothing would look identical to one that checked everything.
    foreach(mutation operand-bit beat-shift)
        add_test(NAME ${ARG_NAME}_mutate_${mutation}
                 COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/expect_divergence.sh
                         ${_cmd} --mutate=${mutation})
        set_tests_properties(${ARG_NAME}_mutate_${mutation} PROPERTIES
            FIXTURES_REQUIRED rtl_replay_trace_${ARG_WORKLOAD})
    endforeach()
endfunction()

# matmul_shared_cc at a small shape: the densest back-to-back TMMA cadence in
# the corpus, single launch.
add_rtl_replay_capture(NAME matmul LAUNCH 0 BENCH matmul_shared_cc_bench
                       ARGS --m=32 --n=128 --k=128 --num-warps=4)
# attention_decode_cc, tensor-core decode attention (the ten-12h point of the
# verification matrix): TMEMZ/TMMA interleaving the matmul kernel never emits.
add_rtl_replay_capture(NAME attention LAUNCH 4 BENCH attention_decode_cc_bench
                       ARGS --t-cur=33 --num-warps=3 --n-stream=1)
# The synthetic GPT-2 prefill chain: multi-launch, multi-warp, with the
# writeback-stall freezes the single-kernel captures barely produce.
add_rtl_replay_capture(NAME gpt2 LAUNCH 12 BENCH gpt2_prefill_cc_bench
                       ARGS --seq-len=40)

foreach(workload matmul attention gpt2)
    add_rtl_replay_test(NAME rtl_replay_tensor_array_${workload}
                        WORKLOAD ${workload} EXE rtl_replay_tensor_array
                        TRACE ${rtl_replay_trace_${workload}})
    add_rtl_replay_test(NAME rtl_replay_tensor_mem_${workload}
                        WORKLOAD ${workload} EXE rtl_replay_tensor_mem
                        TRACE ${rtl_replay_trace_${workload}})
    add_rtl_replay_test(NAME rtl_replay_tensor_cmd_fe_${workload}
                        WORKLOAD ${workload} EXE rtl_replay_tensor_cmd_fe
                        TRACE ${rtl_replay_trace_${workload}})
    add_rtl_replay_test(NAME rtl_replay_tensor_stage_${workload}
                        WORKLOAD ${workload} EXE rtl_replay_tensor_stage
                        TRACE ${rtl_replay_trace_${workload}})
    add_rtl_replay_test(NAME rtl_replay_tensor_seq_${workload}
                        WORKLOAD ${workload} EXE rtl_replay_tensor_seq
                        TRACE ${rtl_replay_trace_${workload}})
    add_rtl_replay_test(NAME rtl_replay_tensor_drain_${workload}
                        WORKLOAD ${workload} EXE rtl_replay_tensor_drain
                        TRACE ${rtl_replay_trace_${workload}})
    add_rtl_replay_test(NAME rtl_replay_tensor_cluster_${workload}
                        WORKLOAD ${workload} EXE rtl_replay_tensor_cluster
                        TRACE ${rtl_replay_trace_${workload}})
    add_rtl_replay_test(NAME rtl_replay_tensor_smem_cluster_${workload}
                        WORKLOAD ${workload} EXE rtl_replay_tensor_smem_cluster
                        TRACE ${rtl_replay_trace_${workload}})
endforeach()

# ---- the MEMORY boundary replay -------------------------------------------
#
# Two fixtures, for the two things this replay has to show.
#
# The GOLDEN capture (sim/tests/data/) is tiny and fully uncontended -- three
# reads 24 cycles apart and one write -- so every recorded completion lands on
# the RTL's head at exactly the calibrated cycle. It is the conformance
# fixture: any census entry other than the write-ack one is a regression, and
# because it is a checked-in file it needs no bench fixture and runs first.
#
# The matmul_shared_cc capture is the workload fixture: dense L1 miss traffic
# from a real kernel, which is where the fixed backend's missing port model
# shows up as the D2/D3 censuses. Its numbers are the realignment evidence.
add_test(NAME rtl_replay_lsu_mem_if_golden
         COMMAND rtl_replay_lsu_mem_if
                 --trace=${CMAKE_SOURCE_DIR}/sim/tests/data/memory_boundary_golden.trace)

foreach(mutation operand-bit beat-shift)
    add_test(NAME rtl_replay_lsu_mem_if_golden_mutate_${mutation}
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/expect_divergence.sh
                     $<TARGET_FILE:rtl_replay_lsu_mem_if>
                     --trace=${CMAKE_SOURCE_DIR}/sim/tests/data/memory_boundary_golden.trace
                     --mutate=${mutation})
endforeach()

add_rtl_memory_replay_capture(NAME matmul LAUNCH 0 BENCH matmul_shared_cc_bench
                              ARGS --m=32 --n=128 --k=128 --num-warps=4)
if(rtl_replay_memory_trace_matmul)
    add_test(NAME rtl_replay_lsu_mem_if_matmul
             COMMAND rtl_replay_lsu_mem_if
                     --trace=${rtl_replay_memory_trace_matmul})
    set_tests_properties(rtl_replay_lsu_mem_if_matmul PROPERTIES
        FIXTURES_REQUIRED rtl_replay_memory_trace_matmul)
    # The workload fixture carries many writes, so it also runs the write-path
    # ordering arm the two read arms structurally cannot reach: the golden
    # capture has a single write and could not apply it.
    foreach(mutation operand-bit beat-shift write-swap)
        add_test(NAME rtl_replay_lsu_mem_if_matmul_mutate_${mutation}
                 COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/expect_divergence.sh
                         $<TARGET_FILE:rtl_replay_lsu_mem_if>
                         --trace=${rtl_replay_memory_trace_matmul}
                         --mutate=${mutation})
        set_tests_properties(rtl_replay_lsu_mem_if_matmul_mutate_${mutation}
            PROPERTIES FIXTURES_REQUIRED rtl_replay_memory_trace_matmul)
    endforeach()
endif()
