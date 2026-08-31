# The Verilated F2 CL-core harness: `ClCoreHarness`, the host-side driver for
# rtl/core/cl_core.sv — the third member of the harness family and the one
# whose DUT already HAS its control plane, so the class drives only the two
# host faces (ocl AXI4-Lite, dma_pcis load window) and the AXI3 memory planes.
# Built as a LIBRARY for the same two consumer shapes as its siblings: the
# smoke suite in rtl/tb/cl_core_harness/ and the launch-sequencer runner.
#
# Verilator is never a hard dependency of this repository: a tree without it
# simply does not get the harness.

find_program(VERILATOR_BIN verilator HINTS /opt/oss-cad-suite/bin)
if(NOT VERILATOR_BIN)
    message(WARNING "verilator not found - cl_core harness not built")
    return()
endif()
find_package(verilator HINTS /opt/oss-cad-suite/share/verilator /opt/oss-cad-suite)
if(NOT verilator_FOUND)
    message(WARNING "verilator CMake package not found - cl_core harness not built")
    return()
endif()

set(RTL_ROOT ${CMAKE_SOURCE_DIR}/rtl)

# .f entries resolve against the RTL root (the sibling harnesses' convention).
function(cl_core_harness_read_filelist out_var flist_path)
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

cl_core_harness_read_filelist(CL_CORE_FILES ${RTL_ROOT}/cl_core.f)

# One library per X mode (rtl/CLAUDE.md rule 5).
function(add_cl_core_harness_lib name xmode)
    add_library(${name} STATIC cl_core_harness.cpp)
    target_include_directories(${name} PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${RTL_ROOT}/harness/common
        ${RTL_ROOT}/tb/mem_common)
    target_link_libraries(${name} PUBLIC gpu_sim_lib)
    # Three parameter overrides, each with a reason:
    #
    # -GNUM_SMS=1 because CTRL.START launches EVERY SM with one shared PC and
    # warp mask, while the launch sequencer's chains are single-SM kernels — a
    # wider elaboration would run N copies of a one-SM kernel at N times the
    # simulation cost. This is the AWS ladder's 1-SM config.
    #
    # -GCH_SEL_LSB=12 is the soc-harness simulation-only override: the RTL
    # default (29, the deployment target's 512 MB channel slices) would put
    # every address an e2e kernel touches on channel 0, leaving the port
    # splitter's reorder core dead in every composed run. 4 KB stripes make
    # ordinary kernels span all four channels, and 12 is far above
    # $clog2(LINE_BYTES) so no burst straddles.
    #
    # -GSLICE_REMAP=0 makes the AXI address equal the SM byte address, so the
    # one shared store behind every port IS the flat SM address space with no
    # remapping in between. Lint and fit elaborations keep the RTL defaults.
    verilate(${name}
             SOURCES ${CL_CORE_FILES}
             TOP_MODULE cl_core
             PREFIX Vcl_core
             VERILATOR_ARGS -Wall --assert
                            -GNUM_SMS=1 -GCH_SEL_LSB=12 -GSLICE_REMAP=0
                            --x-assign ${xmode} --x-initial ${xmode})
endfunction()

add_cl_core_harness_lib(cl_core_harness 0)
add_cl_core_harness_lib(cl_core_harness_xunique unique)

# ---- the CL-core harness smoke (rtl/tb/cl_core_harness/) --------------------
# Registered here rather than from rtl/CMakeLists.txt because both library
# variants are in scope only in this directory. SMOKE tier only
# (rtl/CLAUDE.md's settle-first rule): every expectation is hand-derived from
# spec 2 / 6, never read off the DUT and never off the simulator.
if(BUILD_TESTS)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb tb_rtl_cl_core_harness_x${xmode})
        add_executable(${_tb} ${RTL_ROOT}/tb/cl_core_harness/tb_cl_core_harness.cpp)
        if(xmode STREQUAL "0")
            target_link_libraries(${_tb} PRIVATE cl_core_harness catch_main)
        else()
            target_link_libraries(${_tb} PRIVATE cl_core_harness_xunique catch_main)
        endif()
        add_test(NAME rtl_cl_harness_smoke_x${xmode} COMMAND ${_tb})
    endforeach()
endif()
