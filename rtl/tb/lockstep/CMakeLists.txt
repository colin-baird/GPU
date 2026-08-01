# Random lockstep cosim (ladder rung L3, rtl/CLAUDE.md): one process holds the
# Verilated unit AND a C++ reference side, drives both with identical
# constrained-random legal stimulus, and compares every declared output every
# cycle.
#
# Added after rtl/tb/replay because the support library the replay half already
# ships -- the seeded operand generator, the tile reconstruction, and the
# first-divergence report shape -- is reused here rather than rewritten.
#
# The bound SVA files are deliberately NOT in these builds, unlike the L1 TBs'.
# The mutation gate below drives the DUT off-contract on purpose, and a bound
# driver ASSUMPTION would abort the process instead of letting the comparator
# report the divergence it exists to report. Assumption policing stays L1's job;
# here the generators enforce and self-check their own legality.

find_program(VERILATOR_BIN verilator HINTS /opt/oss-cad-suite/bin)
if(NOT VERILATOR_BIN)
    message(WARNING "verilator not found - RTL lockstep harness not built")
    return()
endif()
find_package(verilator HINTS /opt/oss-cad-suite/share/verilator /opt/oss-cad-suite)
if(NOT verilator_FOUND)
    message(WARNING "verilator CMake package not found - RTL lockstep harness not built")
    return()
endif()
if(NOT TARGET rtl_replay_support)
    message(WARNING "rtl_replay_support not built - RTL lockstep harness not built")
    return()
endif()

set(RTL_ROOT ${CMAKE_SOURCE_DIR}/rtl)

# The signal/expectation vocabulary, the shared command line, and the storm
# generators. The harness itself is a template and lives in the header.
add_library(rtl_lockstep_support STATIC
            lockstep_support.cpp
            lockstep_storms.cpp)
target_include_directories(rtl_lockstep_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(rtl_lockstep_support PUBLIC rtl_replay_support)

# rtl/CMakeLists.txt's .f reader resolves entries against its own directory, so
# this subdirectory needs its own copy anchored at the RTL root.
function(rtl_lockstep_read_filelist out_var flist_path)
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

# One lockstep executable per (unit, x-assign mode). The rule-5 X-discipline
# double-run is a build-level property (the mode is a Verilator flag), so each
# arm is its own target, exactly as the L1 TBs do it.
function(add_rtl_lockstep_exe name source flist top prefix xmode)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE rtl_lockstep_support)
    rtl_lockstep_read_filelist(_files ${RTL_ROOT}/${flist})
    verilate(${name}
             SOURCES ${_files}
             TOP_MODULE ${top}
             PREFIX ${prefix}
             VERILATOR_ARGS -Wall --x-assign ${xmode} --x-initial ${xmode})
endfunction()

# Tier-1 iteration counts, sized so each arm runs in single-digit seconds and
# the whole lockstep set stays well inside the per-commit budget. The two units
# get different counts because their per-iteration cost differs by roughly an
# order of magnitude (a 256-PE grid versus 64 RAM slices), so a single count
# would either starve one or overrun the other. Every executable takes
# --iterations, and RTL_LOCKSTEP_SCALE multiplies both: a tier-2 or nightly
# sweep cranks the same binaries rather than building different ones.
set(RTL_LOCKSTEP_SCALE 1 CACHE STRING
    "Multiplier on the RTL lockstep tier-1 iteration counts (raise for nightly)")
math(EXPR RTL_LOCKSTEP_ARRAY_ITERATIONS "200 * ${RTL_LOCKSTEP_SCALE}")
math(EXPR RTL_LOCKSTEP_MEM_ITERATIONS "1200 * ${RTL_LOCKSTEP_SCALE}")
math(EXPR RTL_LOCKSTEP_CMD_FE_ITERATIONS "300 * ${RTL_LOCKSTEP_SCALE}")
math(EXPR RTL_LOCKSTEP_STAGE_ITERATIONS "24 * ${RTL_LOCKSTEP_SCALE}")
math(EXPR RTL_LOCKSTEP_SEQ_ITERATIONS "250 * ${RTL_LOCKSTEP_SCALE}")
math(EXPR RTL_LOCKSTEP_DRAIN_ITERATIONS "250 * ${RTL_LOCKSTEP_SCALE}")
math(EXPR RTL_LOCKSTEP_CLUSTER_ITERATIONS "20 * ${RTL_LOCKSTEP_SCALE}")
math(EXPR RTL_LOCKSTEP_SMEM_UNIT_ITERATIONS "60 * ${RTL_LOCKSTEP_SCALE}")
# The scenario the cluster's mutation gates run: one arm with tiles, both move
# classes, clamped rows, freezes and TMEMRD traffic all live at once.
set(RTL_LOCKSTEP_CLUSTER_GATE_SCENARIO "mixed/dense-stall")

foreach(xmode IN ITEMS 0 unique)
    add_rtl_lockstep_exe(rtl_lockstep_tensor_array_x${xmode}
                         lockstep_tensor_array.cpp
                         tensor_array.f tensor_array Vtensor_array ${xmode})
    add_test(NAME rtl_lockstep_tensor_array_x${xmode}
             COMMAND rtl_lockstep_tensor_array_x${xmode}
                     --iterations=${RTL_LOCKSTEP_ARRAY_ITERATIONS})

    add_rtl_lockstep_exe(rtl_lockstep_tensor_mem_x${xmode}
                         lockstep_tensor_mem.cpp
                         tensor_mem.f tensor_mem Vtensor_mem ${xmode})
    add_test(NAME rtl_lockstep_tensor_mem_x${xmode}
             COMMAND rtl_lockstep_tensor_mem_x${xmode}
                     --iterations=${RTL_LOCKSTEP_MEM_ITERATIONS})

    add_rtl_lockstep_exe(rtl_lockstep_tensor_cmd_fe_x${xmode}
                         lockstep_tensor_cmd_fe.cpp
                         tensor_cmd_fe.f tensor_cmd_fe Vtensor_cmd_fe ${xmode})
    # The reference is the two-queue contract model the unit's L1 suite also
    # uses; one statement of the contract, checked from two directions.
    target_include_directories(rtl_lockstep_tensor_cmd_fe_x${xmode} PRIVATE
                               ${RTL_ROOT}/tb/tensor_cmd_fe)
    add_test(NAME rtl_lockstep_tensor_cmd_fe_x${xmode}
             COMMAND rtl_lockstep_tensor_cmd_fe_x${xmode}
                     --iterations=${RTL_LOCKSTEP_CMD_FE_ITERATIONS})

    add_rtl_lockstep_exe(rtl_lockstep_tensor_stage_x${xmode}
                         lockstep_tensor_stage.cpp
                         tensor_stage.f tensor_stage Vtensor_stage ${xmode})
    # The reference is the contract model the unit's L1 suite also uses; one
    # statement of the contract, checked from two directions.
    target_include_directories(rtl_lockstep_tensor_stage_x${xmode} PRIVATE
                               ${RTL_ROOT}/tb/tensor_cmd_fe
                               ${RTL_ROOT}/tb/tensor_stage)
    add_test(NAME rtl_lockstep_tensor_stage_x${xmode}
             COMMAND rtl_lockstep_tensor_stage_x${xmode}
                     --iterations=${RTL_LOCKSTEP_STAGE_ITERATIONS})

    add_rtl_lockstep_exe(rtl_lockstep_tensor_seq_x${xmode}
                         lockstep_tensor_seq.cpp
                         tensor_seq.f tensor_seq Vtensor_seq ${xmode})
    # The reference is the absolute-cycle schedule model the unit's L1 suite
    # also uses; one statement of the contract, checked from two directions.
    target_include_directories(rtl_lockstep_tensor_seq_x${xmode} PRIVATE
                               ${RTL_ROOT}/tb/tensor_cmd_fe
                               ${RTL_ROOT}/tb/tensor_seq)
    add_test(NAME rtl_lockstep_tensor_seq_x${xmode}
             COMMAND rtl_lockstep_tensor_seq_x${xmode}
                     --iterations=${RTL_LOCKSTEP_SEQ_ITERATIONS})

    add_rtl_lockstep_exe(rtl_lockstep_tensor_drain_x${xmode}
                         lockstep_tensor_drain.cpp
                         tensor_drain.f tensor_drain Vtensor_drain ${xmode})
    # Two references: the absolute-cycle contract model the unit's L1 suite also
    # uses, and -- for the spec 4.3 status alone -- a port of the sim's own
    # accumulate_read_parity() predicate, so the signal the scheduler consults is
    # compared against the derivation the scheduler's own model uses.
    target_include_directories(rtl_lockstep_tensor_drain_x${xmode} PRIVATE
                               ${RTL_ROOT}/tb/tensor_drain)
    add_test(NAME rtl_lockstep_tensor_drain_x${xmode}
             COMMAND rtl_lockstep_tensor_drain_x${xmode}
                     --iterations=${RTL_LOCKSTEP_DRAIN_ITERATIONS})

    # The cluster. Its reference is not a contract model but the sim's own
    # TensorUnit object, stepped one logical cycle at a time -- the only rung at
    # which that object has a counterpart, because it mirrors the whole
    # orchestrator plus the array plus TMEM.
    add_rtl_lockstep_exe(rtl_lockstep_tensor_cluster_x${xmode}
                         lockstep_tensor_cluster.cpp
                         tensor_core_cluster.f tensor_core_cluster
                         Vtensor_core_cluster ${xmode})
    add_test(NAME rtl_lockstep_tensor_cluster_x${xmode}
             COMMAND rtl_lockstep_tensor_cluster_x${xmode}
                     --iterations=${RTL_LOCKSTEP_CLUSTER_ITERATIONS})

    # The scratchpad. Its reference is the sim's own SharedMemoryUnit object,
    # and its two grant partners are the sim's real TensorUnit and CopyEngine --
    # the units that OWN the requester half of the §5.7 handshakes, so the one
    # grant stream both sides see is produced rather than agreed.
    add_rtl_lockstep_exe(rtl_lockstep_smem_unit_x${xmode}
                         lockstep_smem_unit.cpp
                         smem_unit.f smem_unit Vsmem_unit ${xmode})
    add_test(NAME rtl_lockstep_smem_unit_x${xmode}
             COMMAND rtl_lockstep_smem_unit_x${xmode}
                     --iterations=${RTL_LOCKSTEP_SMEM_UNIT_ITERATIONS})
endforeach()

# The cluster's overwrite-data mux on its TMEMLD leg -- the one architectural
# path the captured workload corpus cannot reach, because every TMEM_OVW in it
# is a TMEMZ. Registered separately so the coverage it adds is visible rather
# than buried in the sweep.
add_test(NAME rtl_lockstep_tensor_cluster_tmemld_payload
         COMMAND rtl_lockstep_tensor_cluster_x0 --iterations=4
                 --scenario=tmemld-payload/no-stall)

# The minimal directed repro of the TMEMLD ownership-request divergence the
# cluster round exposes (lockstep_tensor_cluster.cpp's header states its
# cycle-by-cycle shape). Registered on its own so the finding has a one-line
# identity instead of surfacing only as a random arm's first divergence.
add_test(NAME rtl_lockstep_tensor_cluster_tmemld_after_blocked_move
         COMMAND rtl_lockstep_tensor_cluster_x0 --iterations=1
                 --scenario=tmemld-after-blocked-move)

# The violating control for the standing "gate-obeying TMEMRD traffic never
# sees rd_stall" invariant: the modelled §4.3 gate INVERTED, so only colliding
# candidates reach the port. The run fails unless rd_stall actually fires --
# without it, a DUT that tied the wire low would satisfy the invariant
# unconditionally. It is a positive test (exit 0 on success), not a mutation
# gate, because what it asserts is that the denial path is reachable.
#
# Scoped to the tile-only arm for the same reason the mutation gates below are:
# a control that ran an arm which diverges on its own would report a status it
# did not earn.
add_test(NAME rtl_lockstep_tensor_cluster_rd_stall_control
         COMMAND rtl_lockstep_tensor_cluster_x0 --iterations=2
                 --scenario=tmma-storm/no-stall --invert-tmemrd-gate)

# The comparator's self-check. Each mutation breaks exactly one thing -- and
# never both sides the same way -- so a harness that is actually comparing must
# report a divergence. Without these, a comparator that checked nothing would
# look identical to one that checked everything. One x-assign arm is enough:
# what is under test here is the harness, not the DUT's X behavior.
#
# expect_divergence.sh is the replay half's, unchanged: it requires BOTH a
# nonzero exit status AND a DIVERGENCE line, so a crash or an argument typo
# cannot be mistaken for a caught mutation.
foreach(unit tensor_array tensor_mem tensor_cmd_fe tensor_stage tensor_seq
             tensor_drain)
    foreach(mutation ref-shift ref-value dut-input-drop freeze-skew)
        add_test(NAME rtl_lockstep_${unit}_mutate_${mutation}
                 COMMAND ${CMAKE_SOURCE_DIR}/rtl/tb/replay/expect_divergence.sh
                         $<TARGET_FILE:rtl_lockstep_${unit}_x0>
                         --iterations=1 --mutate=${mutation})
    endforeach()
endforeach()

# The cluster's mutation gates are scoped to one named scenario rather than run
# over the whole sweep. A gate whose run also contains an arm that diverges on
# its own would report a caught mutation it did not catch -- expect_divergence.sh
# cannot tell one DIVERGENCE line from another. The chosen arm carries tiles,
# both move classes, clamped rows, freezes and TMEMRD traffic, so every
# perturbation the harness can apply is observable inside it.
foreach(mutation ref-shift ref-value dut-input-drop freeze-skew)
    add_test(NAME rtl_lockstep_tensor_cluster_mutate_${mutation}
             COMMAND ${CMAKE_SOURCE_DIR}/rtl/tb/replay/expect_divergence.sh
                     $<TARGET_FILE:rtl_lockstep_tensor_cluster_x0>
                     --iterations=1
                     --scenario=${RTL_LOCKSTEP_CLUSTER_GATE_SCENARIO}
                     --mutate=${mutation})
endforeach()

# The scratchpad's mutation gates, scoped to its all-axes-live scenario for the
# same reason the cluster's are: expect_divergence.sh cannot tell one DIVERGENCE
# line from another, so a gate whose run also contained a scenario that diverged
# on its own would report a catch it did not make.
#
# freeze-skew is absent by construction, not by omission: smem_unit has NO
# `stall` port (its header's exemption section), so the sweep never freezes a
# cycle and there is no freeze to skew. The executable rejects the flag rather
# than passing a gate it did not run.
set(RTL_LOCKSTEP_SMEM_GATE_SCENARIO "mixed/all-live")
foreach(mutation ref-shift ref-value dut-input-drop)
    add_test(NAME rtl_lockstep_smem_unit_mutate_${mutation}
             COMMAND ${CMAKE_SOURCE_DIR}/rtl/tb/replay/expect_divergence.sh
                     $<TARGET_FILE:rtl_lockstep_smem_unit_x0>
                     --iterations=1
                     --scenario=${RTL_LOCKSTEP_SMEM_GATE_SCENARIO}
                     --mutate=${mutation})
endforeach()
