# The Verilated full-SM harness: `SmTopHarness`, the host-side driver that
# stands in for the absent CSR/DMA control plane (spec 6.1/6.7) around
# rtl/core/sm_top.sv. Built as a LIBRARY rather than a testbench so its two
# consumers -- the harness smoke suite in rtl/tb/sm_top_harness/ and a later
# runner RTL backend -- drive the same launch surface.
#
# Verilator is never a hard dependency of this repository (rtl/tb/replay's
# pattern): a tree without it simply does not get the harness.

find_program(VERILATOR_BIN verilator HINTS /opt/oss-cad-suite/bin)
if(NOT VERILATOR_BIN)
    message(WARNING "verilator not found - sm_top harness not built")
    return()
endif()
find_package(verilator HINTS /opt/oss-cad-suite/share/verilator /opt/oss-cad-suite)
if(NOT verilator_FOUND)
    message(WARNING "verilator CMake package not found - sm_top harness not built")
    return()
endif()

set(RTL_ROOT ${CMAKE_SOURCE_DIR}/rtl)

# rtl/CMakeLists.txt's reader resolves .f entries against its own directory, and
# this subdirectory is added from the ROOT (ahead of runner/, so a backend can
# link the harness), so it needs its own copy anchored at the RTL root.
function(sm_top_harness_read_filelist out_var flist_path)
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

sm_top_harness_read_filelist(SM_TOP_FILES ${RTL_ROOT}/sm_top.f)

# One library per X mode (rtl/CLAUDE.md rule 5: every unit TB is built and
# registered in both, and any behavioural difference between them is a bug).
# The two are independent Verilator builds of the same sources, so a consumer
# links exactly one.
function(add_sm_top_harness_lib name xmode)
    add_library(${name} STATIC sm_top_harness.cpp)
    target_include_directories(${name} PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${RTL_ROOT}/harness/common
        ${RTL_ROOT}/tb/mem_common)
    target_link_libraries(${name} PUBLIC gpu_sim_lib)
    verilate(${name}
             SOURCES ${SM_TOP_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/sm_top_probe.vlt
             TOP_MODULE sm_top
             PREFIX Vsm_top
             VERILATOR_ARGS -Wall --assert
                            --x-assign ${xmode} --x-initial ${xmode})
endfunction()

add_sm_top_harness_lib(sm_top_harness 0)
add_sm_top_harness_lib(sm_top_harness_xunique unique)

# ---- the S0-S3 harness smoke (rtl/tb/sm_top_harness/) -----------------------
#
# Registered here rather than from rtl/CMakeLists.txt because both library
# variants are in scope only in this directory, and the suite is one executable
# per variant. SMOKE tier only (rtl/CLAUDE.md's settle-first rule): every
# expectation is hand-derived from spec 2 / 5 / 6, never read off the DUT and
# never off the simulator.
if(BUILD_TESTS)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb tb_rtl_sm_top_harness_x${xmode})
        add_executable(${_tb} ${RTL_ROOT}/tb/sm_top_harness/tb_sm_top_harness.cpp)
        if(xmode STREQUAL "0")
            target_link_libraries(${_tb} PRIVATE sm_top_harness catch_main)
        else()
            target_link_libraries(${_tb} PRIVATE sm_top_harness_xunique catch_main)
        endif()
        add_test(NAME rtl_harness_smoke_x${xmode} COMMAND ${_tb})
    endforeach()
endif()
