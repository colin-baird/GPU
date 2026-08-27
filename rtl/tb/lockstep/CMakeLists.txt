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
#
# Any trailing arguments are appended to the Verilator SOURCES after the file
# list, which is how an arm adds a build-only configuration file (a .vlt that
# widens what the harness may read) without a second copy of this block.
function(add_rtl_lockstep_exe name source flist top prefix xmode)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE rtl_lockstep_support)
    rtl_lockstep_read_filelist(_files ${RTL_ROOT}/${flist})
    verilate(${name}
             SOURCES ${_files} ${ARGN}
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
math(EXPR RTL_LOCKSTEP_LSU_MEM_ITERATIONS "60 * ${RTL_LOCKSTEP_SCALE}")
math(EXPR RTL_LOCKSTEP_FETCH_ITERATIONS "8 * ${RTL_LOCKSTEP_SCALE}")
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

    # The external-memory transport. Its reference is the sim's own
    # FixedLatencyMemory object, and its bus face is the shared Avalon slave
    # model in FIXED mode -- the deterministic mode that exists so a composed
    # RTL latency can be compared against a reference that has exactly one
    # latency constant. The sweep carries both arm classes: the
    # legality-bounded arms are an exact cycle-for-cycle lockstep, and the
    # unconstrained arms measure the three registered divergences the file's
    # header states (write-ack latency, write throughput, read return
    # bandwidth), all three rooted in the fixed backend having no port model.
    add_rtl_lockstep_exe(rtl_lockstep_lsu_mem_if_x${xmode}
                         lockstep_lsu_mem_if.cpp
                         lsu_mem_cluster.f lsu_mem_cluster Vlsu_mem_cluster
                         ${xmode})
    target_include_directories(rtl_lockstep_lsu_mem_if_x${xmode} PRIVATE
                               ${RTL_ROOT}/tb/mem_common)
    add_test(NAME rtl_lockstep_lsu_mem_if_x${xmode}
             COMMAND rtl_lockstep_lsu_mem_if_x${xmode}
                     --iterations=${RTL_LOCKSTEP_LSU_MEM_ITERATIONS})

    # The fetch stage. Its reference is the sim's own FetchStage object, which
    # rtl_lockstep_support already reaches: it links rtl_replay_support PUBLIC,
    # and that links gpu_sim_lib PUBLIC. Like the memory arm, it does not use
    # LockstepHarness -- fetch_unit has no `stall` pin, and its absence is
    # architectural (spec 4.2's front end is not frozen by the writeback
    # stall) -- but the command line, the divergence report and the iteration
    # knob are the shared ones.
    #
    # The .vlt is a build-only configuration file that makes the per-warp PC
    # file readable to this harness alone; no RTL is edited and the synthesized
    # design is untouched. The bound SVA is deliberately absent, matching this
    # directory's standing rule: a bound checker would abort the process
    # instead of letting the comparator report the divergence it exists to
    # report.
    add_rtl_lockstep_exe(rtl_lockstep_fetch_unit_x${xmode}
                         lockstep_fetch_unit.cpp
                         fetch_unit.f fetch_unit Vfetch_unit ${xmode}
                         ${CMAKE_CURRENT_SOURCE_DIR}/fetch_unit_probe.vlt)
    target_include_directories(rtl_lockstep_fetch_unit_x${xmode} PRIVATE
                               ${RTL_ROOT}/tb/fetch_common)
    add_test(NAME rtl_lockstep_fetch_unit_x${xmode}
             COMMAND rtl_lockstep_fetch_unit_x${xmode}
                     --iterations=${RTL_LOCKSTEP_FETCH_ITERATIONS})
    # PARKED: the fetch stage's registered divergences from FetchStage (the
    # sequential-prefetch PC file and the arrival-rank verdict; the decode
    # rank's extra in-flight stage) are ledger entries awaiting the one-time
    # sim realignment, so this comparison is red by construction until then.
    # The arm still builds -- so it cannot rot -- and stays registered so the
    # realignment un-parks it by deleting these two lines; UNTESTED.md carries
    # the entry.
    set_tests_properties(rtl_lockstep_fetch_unit_x${xmode} PROPERTIES DISABLED TRUE)
endforeach()

# The two arm classes, registered separately so what each one carries is visible
# rather than buried in the sweep: the bounded arm is the exact lockstep, the
# unconstrained arm is the divergence measurement whose census line is the
# realignment-time evidence.
add_test(NAME rtl_lockstep_lsu_mem_if_bounded
         COMMAND rtl_lockstep_lsu_mem_if_x0 --iterations=4
                 --scenario=bounded/mixed)
add_test(NAME rtl_lockstep_lsu_mem_if_write_storm
         COMMAND rtl_lockstep_lsu_mem_if_x0 --iterations=4
                 --scenario=unconstrained/write-storm)

# This boundary's comparator self-check. The two freeze-keyed arms the other
# lockstep rounds carry (ref-shift, freeze-skew) do not apply -- the memory
# ordering unit has no stall pin on either side -- so the gate is the two that
# do: one that withholds a staged read from the DUT alone, and one that
# corrupts a single reference expectation. Both run the BOUNDED arm, where the
# comparison is exact, and are scoped to one named scenario so the DIVERGENCE
# line names the arm that produced it.
foreach(mutation dut-input-drop ref-value)
    add_test(NAME rtl_lockstep_lsu_mem_if_mutate_${mutation}
             COMMAND ${CMAKE_SOURCE_DIR}/rtl/tb/replay/expect_divergence.sh
                     $<TARGET_FILE:rtl_lockstep_lsu_mem_if_x0>
                     --iterations=1 --scenario=bounded/mixed
                     --mutate=${mutation})
endforeach()

# The fetch boundary's comparator self-check, on the same two mutations and for
# the same reason: the freeze-keyed arms have no stall pin to key on here. One
# seed is enough -- both perturbations fire on the first cycle that offers them.
foreach(mutation dut-input-drop ref-value)
    add_test(NAME rtl_lockstep_fetch_unit_mutate_${mutation}
             COMMAND ${CMAKE_SOURCE_DIR}/rtl/tb/replay/expect_divergence.sh
                     $<TARGET_FILE:rtl_lockstep_fetch_unit_x0>
                     --iterations=1 --mutate=${mutation})
    # Parked with the comparison itself (above): while the fetch stage's
    # registered divergences stand, every run reports a divergence, so a
    # mutation arm would pass without testing the comparator.
    set_tests_properties(rtl_lockstep_fetch_unit_mutate_${mutation} PROPERTIES DISABLED TRUE)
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

# The scratchpad registers no lockstep round: it is at prototype (L0 + smoke)
# scope, and UNTESTED.md tracks the owed L3 rung.
