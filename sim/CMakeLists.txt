cmake_minimum_required(VERSION 3.16)

# When built standalone (not as a subdirectory), set up the project.
if(NOT CMAKE_PROJECT_NAME OR CMAKE_PROJECT_NAME STREQUAL "gpu_sim")
    project(gpu_sim VERSION 0.1.0 LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# Simulator library
add_library(gpu_sim_lib
    src/config.cpp
    src/decoder.cpp
    src/elf_loader.cpp
    src/sim_thread_pool.cpp
    src/stats.cpp
    src/functional/alu.cpp
    src/functional/functional_model.cpp
    src/functional/sfu_eval.cpp
    src/timing/branch_predictor.cpp
    src/timing/fetch_stage.cpp
    src/timing/decode_stage.cpp
    src/timing/warp_scheduler.cpp
    src/timing/operand_collector.cpp
    src/timing/alu_unit.cpp
    src/timing/multiply_unit.cpp
    src/timing/tensor_unit.cpp
    src/timing/tmem_hazard_tracker.cpp
    src/timing/copy_boundary_trace.cpp
    src/timing/issue_boundary_trace.cpp
    src/timing/copy_engine.cpp
    src/timing/divide_unit.cpp
    src/timing/sfu_unit.cpp
    src/timing/ldst_unit.cpp
    src/timing/shared_memory_unit.cpp
    src/timing/writeback_arbiter.cpp
    src/timing/mshr.cpp
    src/timing/cache.cpp
    src/timing/coalescing_unit.cpp
    src/timing/ideal_ldst_path.cpp
    src/timing/load_gather_buffer.cpp
    src/timing/memory_boundary_trace.cpp
    src/timing/memory_interface.cpp
    src/timing/mem_port_splitter.cpp
    src/timing/mem_port_link.cpp
    src/timing/hbm_f2.cpp
    src/timing/gbar_sync_node.cpp
    src/timing/multi_sm_machine.cpp
    src/timing/panic_controller.cpp
    src/timing/tensor_boundary_trace.cpp
    src/timing/timing_trace.cpp
    src/timing/timing_model.cpp
    src/timing/reg_stats.cpp
)

target_include_directories(gpu_sim_lib PUBLIC include)
# SimThreadPool (src/sim_thread_pool.cpp).
find_package(Threads REQUIRED)
target_link_libraries(gpu_sim_lib PUBLIC Threads::Threads)
target_compile_definitions(gpu_sim_lib PUBLIC GPU_MAX_WARPS=${GPU_MAX_WARPS})
target_compile_definitions(gpu_sim_lib PUBLIC GPU_INSTR_MEM_BYTES=${GPU_INSTR_MEM_BYTES})

# Measurement-only census of the Reg<T> double-buffer copies (see
# sim/include/gpu_sim/timing/reg_stats.h). OFF by default: with the option off
# Reg<T> compiles to exactly the shipping type and reg_stats.cpp to an empty
# translation unit. Configure a scratch build with -DGPU_SIM_REG_STATS=ON to
# get the per-Reg<T> armed/spurious/bytes table on stderr at exit.
option(GPU_SIM_REG_STATS "Instrument Reg<T> seed/commit copies (measurement builds only)" OFF)
if(GPU_SIM_REG_STATS)
    target_compile_definitions(gpu_sim_lib PUBLIC GPU_SIM_REG_STATS=1)
endif()

# Paranoid check of the Reg<T> dirty-flag invariant (`!dirty_` implies the
# staged and committed slots are equal), asserted on every clean seed/commit.
# OFF by default -- it costs a full value comparison per clean call. Enable it
# in a scratch build and run the regression suite to re-license the skip after
# touching Reg<T> or any staging call site. Needs assertions, i.e. a build type
# that does not define NDEBUG (or -UNDEBUG).
option(GPU_SIM_REG_VERIFY "Assert the Reg<T> dirty-flag invariant every cycle (measurement builds only)" OFF)
if(GPU_SIM_REG_VERIFY)
    target_compile_definitions(gpu_sim_lib PUBLIC GPU_SIM_REG_VERIFY=1)
endif()

# DRAMSim3 (vendored via FetchContent). When the option is OFF the source file
# that depends on DRAMSim3 is not compiled and the GPU_SIM_USE_DRAMSIM3 macro
# is not defined; timing_model.cpp / config.cpp gate the dramsim3 backend on
# the macro and reject memory_backend=dramsim3 with a clear error.
option(GPU_SIM_USE_DRAMSIM3 "Build and link DRAMSim3 as the external DRAM model" ON)
if(GPU_SIM_USE_DRAMSIM3)
    include(FetchContent)
    FetchContent_Declare(
        dramsim3
        GIT_REPOSITORY https://github.com/umd-memsys/DRAMsim3.git
        GIT_TAG        29817593b3389f1337235d63cac515024ab8fd6e
    )
    FetchContent_GetProperties(dramsim3)
    if(NOT dramsim3_POPULATED)
        FetchContent_Populate(dramsim3)
        add_subdirectory(${dramsim3_SOURCE_DIR} ${dramsim3_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
    target_sources(gpu_sim_lib PRIVATE src/timing/dramsim3_memory.cpp
                                       src/timing/hbm_dram_engine.cpp)
    # hbm_dram_engine.cpp builds on DRAMSim3's internal controller headers,
    # which pull in its vendored ini and format headers.
    target_link_libraries(gpu_sim_lib PRIVATE inih format)
    target_link_libraries(gpu_sim_lib PUBLIC dramsim3)
    target_compile_definitions(gpu_sim_lib PUBLIC GPU_SIM_USE_DRAMSIM3=1)
endif()
# The F2 HBM path's pseudo-channel ini: the compiled-in default for
# SimConfig::hbm_config_path (the axi_fixed fabric model needs no engine, so
# the source itself builds with or without DRAMSim3).
target_compile_definitions(gpu_sim_lib PUBLIC
    GPU_SIM_HBM_F2_INI_PATH="${CMAKE_CURRENT_SOURCE_DIR}/configs/dram/HBM2_F2_x64_pc.ini")

# Tests
option(BUILD_TESTS "Build tests" ON)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
