add_library(catch_main OBJECT catch_main.cpp)
target_include_directories(catch_main PUBLIC vendor)

function(add_gpu_test TEST_NAME TEST_SRC)
    add_executable(${TEST_NAME} ${TEST_SRC})
    target_link_libraries(${TEST_NAME} PRIVATE gpu_sim_lib catch_main)
    target_include_directories(${TEST_NAME} PRIVATE vendor)
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
endfunction()

add_gpu_test(test_reg test_reg.cpp)
add_gpu_test(test_decoder test_decoder.cpp)
add_gpu_test(test_divergence_functional test_divergence_functional.cpp)
add_gpu_test(test_store_byte_collision test_store_byte_collision.cpp)
add_gpu_test(test_tensor_memory test_tensor_memory.cpp)
add_gpu_test(test_tmembase test_tmembase.cpp)
add_gpu_test(test_copy_functional test_copy_functional.cpp)
add_gpu_test(test_alu test_alu.cpp)
add_gpu_test(test_functional test_functional.cpp)
add_gpu_test(test_scoreboard test_scoreboard.cpp)
add_gpu_test(test_set_pending_rule test_set_pending_rule.cpp)
add_gpu_test(test_scoreboard_ungated_commit test_scoreboard_ungated_commit.cpp)
add_gpu_test(test_cache test_cache.cpp)
add_gpu_test(test_coalescing test_coalescing.cpp)
add_gpu_test(test_warp_scheduler test_warp_scheduler.cpp)
add_gpu_test(test_branch test_branch.cpp)
add_gpu_test(test_panic test_panic.cpp)
add_gpu_test(test_panic_fault_registration test_panic_fault_registration.cpp)
add_gpu_test(test_panic_fault_registration_bounds test_panic_fault_registration_bounds.cpp)
add_gpu_test(test_panic_fault_registration_align test_panic_fault_registration_align.cpp)
add_gpu_test(test_panic_drain_timeout test_panic_drain_timeout.cpp)
add_gpu_test(test_panic_done_visibility test_panic_done_visibility.cpp)
add_gpu_test(test_panic_arbitration test_panic_arbitration.cpp)
add_gpu_test(test_integration test_integration.cpp)
add_gpu_test(test_cycle_snapshot test_cycle_snapshot.cpp)
add_gpu_test(test_timing_components test_timing_components.cpp)
add_gpu_test(test_fetch_decode_enroll_once test_fetch_decode_enroll_once.cpp)
add_gpu_test(test_frontend_realigned test_frontend_realigned.cpp)
add_gpu_test(test_issue_ranks test_issue_ranks.cpp)
add_gpu_test(test_instruction_latency test_instruction_latency.cpp)
add_gpu_test(test_load_gather_buffer test_load_gather_buffer.cpp)
add_gpu_test(test_cache_mshr_merging test_cache_mshr_merging.cpp)
add_gpu_test(test_cache_write_around test_cache_write_around.cpp)
add_gpu_test(test_line_port_beats test_line_port_beats.cpp)
add_gpu_test(test_memory_path_composed_timing test_memory_path_composed_timing.cpp)
add_gpu_test(test_l1_client_face test_l1_client_face.cpp)
add_gpu_test(test_coalescer_two_slot test_coalescer_two_slot.cpp)
add_gpu_test(test_l1_bank_cost test_l1_bank_cost.cpp)
add_gpu_test(test_config test_config.cpp)
add_gpu_test(test_elf_loader test_elf_loader.cpp)
add_gpu_test(test_reference_traces test_reference_traces.cpp)
add_gpu_test(test_reference_memory_traces test_reference_memory_traces.cpp)
add_gpu_test(test_variable_latency_divide test_variable_latency_divide.cpp)
add_gpu_test(test_divide_structural_hazard test_divide_structural_hazard.cpp)
add_gpu_test(test_divide_completion_slot test_divide_completion_slot.cpp)
add_gpu_test(test_x0_no_writeback test_x0_no_writeback.cpp)
add_gpu_test(test_shared_memory_unit test_shared_memory_unit.cpp)
add_gpu_test(test_shared_memory_integration test_shared_memory_integration.cpp)
add_gpu_test(test_barrier_integration test_barrier_integration.cpp)
add_gpu_test(test_gbar_sync_node test_gbar_sync_node.cpp)
add_gpu_test(test_mem_port_splitter test_mem_port_splitter.cpp)
add_gpu_test(test_multi_sm_machine test_multi_sm_machine.cpp)
add_gpu_test(test_multi_sm_soc_seam test_multi_sm_soc_seam.cpp)
target_compile_definitions(test_multi_sm_soc_seam PRIVATE
    DRAMSIM3_TEST_INI_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../configs/dram/DDR3_4Gb_x16_800.ini")
add_gpu_test(test_sim_thread_pool test_sim_thread_pool.cpp)
# The binary's own watchdog ends a hung pool at 240 s; this bounds the rest.
set_tests_properties(test_sim_thread_pool PROPERTIES TIMEOUT 400)
add_gpu_test(test_multi_sm_threads test_multi_sm_threads.cpp)
add_gpu_test(test_mem_port_link test_mem_port_link.cpp)
add_gpu_test(test_ctrl_pipe test_ctrl_pipe.cpp)
add_gpu_test(test_gbarrier_single_sm test_gbarrier_single_sm.cpp)
add_gpu_test(test_fixed_memory_port test_fixed_memory_port.cpp)
add_gpu_test(test_hbm_f2 test_hbm_f2.cpp)
# The HBM fabric's AXI faces, and the shared AXI3 slave model's external
# timing that the CL-core harness pairs with them (a header-only model over a
# plain port-view struct, so no Verilated build is involved).
add_gpu_test(test_hbm_axi_faces test_hbm_axi_faces.cpp)
target_include_directories(test_hbm_axi_faces PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../rtl/tb/mem_common")
add_gpu_test(test_writeback_arbiter_dual_ldst test_writeback_arbiter_dual_ldst.cpp)
add_gpu_test(test_writeback_skid test_writeback_skid.cpp)
add_gpu_test(test_tensor_orchestrator test_tensor_orchestrator.cpp)
add_gpu_test(test_tensor_backpressure test_tensor_backpressure.cpp)
add_gpu_test(test_twait_interlock test_twait_interlock.cpp)
add_gpu_test(test_tmem_hazard_tracker test_tmem_hazard_tracker.cpp)
add_gpu_test(test_tmem_parity_gate test_tmem_parity_gate.cpp)
add_gpu_test(test_twait_wait_group test_twait_wait_group.cpp)
add_gpu_test(test_smem_stream_arbitration test_smem_stream_arbitration.cpp)
add_gpu_test(test_tensor_stream_banks test_tensor_stream_banks.cpp)
add_gpu_test(test_tensor_stage_buffer test_tensor_stage_buffer.cpp)
add_gpu_test(test_tensor_stall_coincidence test_tensor_stall_coincidence.cpp)

# Golden-dump test for the TENSOR boundary-capture trace. The committed
# snapshot lives next to the test (the SFU golden-vector precedent above); its
# path is passed as a compile definition so the test binary can be run from any
# working directory.
add_gpu_test(test_tensor_boundary_trace test_tensor_boundary_trace.cpp)
target_compile_definitions(test_tensor_boundary_trace PRIVATE
    TENSOR_BOUNDARY_GOLDEN_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/tensor_boundary_golden.trace")

# Golden-dump test for the MEMORY boundary-capture trace. Same convention as
# the tensor golden above.
add_gpu_test(test_memory_boundary_trace test_memory_boundary_trace.cpp)
target_compile_definitions(test_memory_boundary_trace PRIVATE
    MEMORY_BOUNDARY_GOLDEN_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/memory_boundary_golden.trace")

add_gpu_test(test_tensor_mixed_contention test_tensor_mixed_contention.cpp)
add_gpu_test(test_copy_engine test_copy_engine.cpp)
add_gpu_test(test_copy_write_arbitration test_copy_write_arbitration.cpp)
add_gpu_test(test_copy_backpressure_wait test_copy_backpressure_wait.cpp)
# The copy engine's shared-transport test also exercises the DRAMSim3 backend's
# per-id read-assembly sizing (spec sec 5.6), which needs the DRAM .ini path.
add_gpu_test(test_copy_memory_path test_copy_memory_path.cpp)
target_compile_definitions(test_copy_memory_path PRIVATE
    DRAMSIM3_TEST_INI_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../configs/dram/DDR3_4Gb_x16_800.ini")
add_gpu_test(test_sfu_timing test_sfu_timing.cpp)

# SFU functional / golden-vector parity tests. The fixture paths (image +
# golden vectors, both generated by tools/sfu_tablegen.py and checked into
# tests/common/) are passed as compile definitions, mirroring the DRAMSim3
# INI-path pattern below.
add_gpu_test(test_sfu test_sfu.cpp)
target_compile_definitions(test_sfu PRIVATE
    SFU_BRINGUP_IMAGE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../tests/common/sfu_bringup_image.bin"
    SFU_GOLDEN_VECTORS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../tests/common/sfu_golden_vectors.bin")

# SFU full-pipeline integration tests (fetch->decode->issue->operand-collect->
# SfuUnit->writeback), plus the gpu.h SFU function-ID constant parity guard.
add_gpu_test(test_sfu_integration test_sfu_integration.cpp)
target_compile_definitions(test_sfu_integration PRIVATE
    SFU_BRINGUP_IMAGE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../tests/common/sfu_bringup_image.bin")

add_gpu_test(test_sfu_fid_constants test_sfu_fid_constants.cpp)
target_include_directories(test_sfu_fid_constants PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../kernel_cc/include")
target_compile_definitions(test_sfu_fid_constants PRIVATE
    SFU_BRINGUP_IMAGE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../tests/common/sfu_bringup_image.bin")

if(GPU_SIM_USE_DRAMSIM3)
    add_gpu_test(test_dramsim3_memory test_dramsim3_memory.cpp)
    target_compile_definitions(test_dramsim3_memory PRIVATE
        DRAMSIM3_TEST_INI_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../configs/dram/DDR3_4Gb_x16_800.ini")
    # The hbm_f2 DRAM engine against DRAMSim3's own MemorySystem (reads the
    # pseudo-channel ini through SimConfig's compiled-in hbm_config_path).
    add_gpu_test(test_hbm_dram_engine test_hbm_dram_engine.cpp)
endif()

# Reset-versus-launch state (spec sec 6.6). Drives the host-side launch
# sequencer (tests/common/launch_sequencer.h) and the perf_sim backend's
# multi-SM epoch rotation and lockstep machine (runner_perf_sim: the backend
# without the Verilated harnesses).
add_gpu_test(test_launch_state test_launch_state.cpp)
target_link_libraries(test_launch_state PRIVATE runner_perf_sim)
target_include_directories(test_launch_state PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/common)
