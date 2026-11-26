# RTL tier-1 gates (rtl/CLAUDE.md, "Validation tiers"): Verilator lint, the
# yosys parse smoke and slang-tidy (L0), and the Verilated unit testbenches
# and mutation gates (L1). Replay (L2) and lockstep (L3) are registered in
# tb/replay and tb/lockstep, the harness smokes in harness/. Fit and timing
# (L4) run on the remote Vivado worker (synth/vivado/), never here. The
# helpers are in cmake/RtlGates.cmake; the unit tables in cmake/*.cmake.

find_program(VERILATOR_BIN verilator HINTS /opt/oss-cad-suite/bin)
find_program(YOSYS_BIN yosys HINTS /opt/oss-cad-suite/bin)
if(NOT VERILATOR_BIN)
    message(WARNING "verilator not found - RTL lint and TB tests not registered")
endif()
if(NOT YOSYS_BIN)
    message(WARNING "yosys not found - RTL parse-smoke tests not registered")
endif()
find_program(SLANG_TIDY_BIN slang-tidy HINTS /opt/oss-cad-suite/bin)
if(NOT SLANG_TIDY_BIN)
    message(WARNING "slang-tidy not found - RTL slang lint tests not registered")
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/RtlGates.cmake)

if(NOT BUILD_TESTS)
    return()
endif()

find_package(Python3 COMPONENTS Interpreter)
set(RTL_TBS OFF)
if(VERILATOR_BIN)
    find_package(verilator HINTS /opt/oss-cad-suite/share/verilator /opt/oss-cad-suite)
    if(verilator_FOUND)
        set(RTL_TBS ON)
    else()
        message(WARNING "verilator CMake package not found - RTL TBs not built")
    endif()
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/prim_common.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/tensor_smem.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/memory.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/sm_core.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/soc_f2.cmake)

# Probe tops for the fit flows under synth/: L0 only. synth_probe_alu_unit,
# synth_probe_tensor_array and synth_probe_tensor_cluster feed the Vivado
# flow; the others are the shelved Quartus flow's, labeled shelved.
set(_probe_tops
    synth_probe_mult_pack synth_probe_pe_pack synth_probe_mult18x2
    synth_probe_mul_dsp_pressure synth_probe_dsp_pressure3
    synth_probe_ram_sdp synth_probe_ram_sdp_be synth_probe_ram_mlab
    synth_probe_fifo_ram synth_probe_avalon_attach
    synth_probe_tensor_array synth_probe_tensor_cmd_fe synth_probe_tensor_stage
    synth_probe_tensor_cluster
    synth_probe_smem synth_probe_tensor_smem_cluster
    synth_probe_l1_data_array synth_probe_l1_tag_array synth_probe_l1_mshr
    synth_probe_l1_fill_skid synth_probe_mem_cluster synth_probe_lsu_l1
    synth_probe_l1_cluster synth_probe_lsu_agen_fifo synth_probe_lsu_coalescer
    synth_probe_lsu_gather_file synth_probe_lsu_cluster
    synth_probe_copy_engine synth_probe_copy_mem_smem_cluster
    synth_probe_gprf_opcol synth_probe_wb_arbiter synth_probe_opcol_wb_cluster
    synth_probe_alu_unit synth_probe_multiply_unit synth_probe_divide_unit
    synth_probe_sfu_unit synth_probe_reconv_stack synth_probe_warp_scheduler
    synth_probe_issue_cluster synth_probe_decode_cluster
    synth_probe_frontend_cluster)
rtl_units(${_probe_tops})
rtl_unit_variant(synth_probe_smem_eng_dedicated synth_probe_smem -GENG_WRITE_CLIENT=0)
list(REMOVE_ITEM _probe_tops synth_probe_alu_unit synth_probe_tensor_array
                             synth_probe_tensor_cluster)
foreach(_probe IN LISTS _probe_tops ITEMS synth_probe_smem_eng_dedicated)
    foreach(_test IN ITEMS rtl_lint_${_probe} rtl_yosys_smoke_${_probe} rtl_slang_${_probe})
        if(TEST ${_test})
            rtl_label(shelved ${_test})
        endif()
    endforeach()
endforeach()

# Mutant-copy drift guards: each mutation gate's copy, with every `ifdef MUT_*
# construct collapsed to its `else arm, must equal core/<unit>.sv character for
# character, so an arm that fails is failing for the defect it injects.
if(Python3_Interpreter_FOUND)
    foreach(_unit IN ITEMS tensor_array tensor_cmd_fe tensor_stage tensor_seq tensor_drain
                          tensor_core_cluster mem_bus_wrapper lsu_mem_if mem_port_splitter)
        add_test(NAME rtl_mutant_drift_${_unit}
                 COMMAND ${Python3_EXECUTABLE} ${RTL_ROOT}/tb/mutant_drift_guard.py
                         --unit ${_unit}
                         --core ${RTL_ROOT}/core/${_unit}.sv
                         --mutant ${RTL_ROOT}/tb/${_unit}/mutants/${_unit}_mut.sv)
        rtl_label(rtl_mut rtl_mutant_drift_${_unit})
    endforeach()
else()
    message(WARNING "python3 not found - mutant drift guards not registered")
endif()
