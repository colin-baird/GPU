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
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE rtl_replay_support)
    rtl_replay_read_filelist(_files ${RTL_ROOT}/${flist})
    verilate(${name}
             SOURCES ${_files}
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

# ---- capture fixtures + retro-fill replays --------------------------------
#
# Each fixture runs one workload bench with the capture enabled, pinned to the
# single launch its replays consume (tests/common/tensor_boundary_capture.h).
# The pinned launch index and the bench arguments together are what keep tier 1
# in seconds: a bench that sweeps a verification matrix would otherwise dump
# every point.
set(RTL_REPLAY_TRACE_DIR ${CMAKE_BINARY_DIR}/rtl_replay_traces)
file(MAKE_DIRECTORY ${RTL_REPLAY_TRACE_DIR})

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
    # The drain tracker's own gate, on top of the two shared perturbations: the
    # documented move write-present shim REMOVED, i.e. the timing model's
    # completion cycle expected instead of the RTL's. It must fail, which is what
    # keeps the divergence in tensor_drain.sv's header a pinned quantity rather
    # than a drifting one. The cluster carries the same gate at its own
    # boundary, where the shim is visible on the completion PORT rather than on
    # the overwrite drive.
    if(rtl_replay_trace_${workload})
        foreach(exe rtl_replay_tensor_drain rtl_replay_tensor_cluster)
            add_test(NAME ${exe}_${workload}_mutate_no-move-shift
                     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/expect_divergence.sh
                             $<TARGET_FILE:${exe}>
                             --trace=${rtl_replay_trace_${workload}}
                             --mutate=no-move-shift)
            set_tests_properties(${exe}_${workload}_mutate_no-move-shift
                PROPERTIES FIXTURES_REQUIRED rtl_replay_trace_${workload})
        endforeach()
    endif()
endforeach()
