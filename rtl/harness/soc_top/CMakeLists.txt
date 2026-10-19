# The Verilated multi-SM harness: `SocTopHarness`, the host-side driver that
# stands in for the absent control plane around rtl/core/soc_top.sv — the
# multi-SM peer of rtl/harness/sm_top/. Built as a LIBRARY for the same two
# consumer shapes: the smoke suite in rtl/tb/soc_top_harness/ and the runner's
# rtl_soc backend, at two elaborated SM counts — 2 (soc_top_harness, both X
# modes) and the six-SM deployment shape (soc_top6_harness).
#
# Verilator is never a hard dependency of this repository: a tree without it
# simply does not get the harness.

find_program(VERILATOR_BIN verilator HINTS /opt/oss-cad-suite/bin)
if(NOT VERILATOR_BIN)
    message(WARNING "verilator not found - soc_top harness not built")
    return()
endif()
find_package(verilator HINTS /opt/oss-cad-suite/share/verilator /opt/oss-cad-suite)
if(NOT verilator_FOUND)
    message(WARNING "verilator CMake package not found - soc_top harness not built")
    return()
endif()

set(RTL_ROOT ${CMAKE_SOURCE_DIR}/rtl)

# .f entries resolve against the RTL root (the sm_top harness convention).
function(soc_top_harness_read_filelist out_var flist_path)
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

soc_top_harness_read_filelist(SOC_TOP_FILES ${RTL_ROOT}/soc_top.f)

# One library per (SM count, X mode) elaboration (rtl/CLAUDE.md rule 5 for
# the X modes). Each elaboration is its own Verilated model under its own
# PREFIX, so several link into one runner; soc_top_harness.cpp instantiates
# the driver template for exactly the model, header and SM count named here.
function(add_soc_top_harness_lib name xmode num_sms prefix)
    add_library(${name} STATIC soc_top_harness.cpp)
    target_include_directories(${name} PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${RTL_ROOT}/harness/common
        ${RTL_ROOT}/tb/mem_common)
    target_link_libraries(${name} PUBLIC gpu_sim_lib)
    target_compile_definitions(${name} PRIVATE
        SOC_TOP_MODEL=${prefix}
        SOC_TOP_MODEL_HEADER="${prefix}.h"
        SOC_TOP_ELAB_NUM_SMS=${num_sms})
    # -GNUM_SMS pins the elaboration to the instantiated template's SM count
    # (the same argument feeds both); the impl's static_asserts hold
    # NUM_CHANNELS, which keeps soc_top's default.
    #
    # -GCH_SEL_LSB=12 is a SIMULATION-ONLY override: the RTL default (29, the
    # deployment target's 512 MB channel slices) would put every address an
    # e2e kernel touches on channel 0, leaving the splitter's reorder core
    # dead in every composed run. 4 KB stripes make ordinary kernels span all
    # four channels, and 12 is far above $clog2(LINE_BYTES) so no burst
    # straddles. Lint and fit elaborations keep the RTL defaults.
    verilate(${name}
             SOURCES ${SOC_TOP_FILES}
             TOP_MODULE soc_top
             PREFIX ${prefix}
             VERILATOR_ARGS -Wall --assert -GNUM_SMS=${num_sms} -GCH_SEL_LSB=12
                            --x-assign ${xmode} --x-initial ${xmode})
endfunction()

add_soc_top_harness_lib(soc_top_harness 0 2 Vsoc_top)
add_soc_top_harness_lib(soc_top_harness_xunique unique 2 Vsoc_top)
# The deployment shape (resources/aws_f2_target.md: six SMs) for the runner's
# rtl_soc backend at --num-sms=6 and the six-SM e2e differential. The
# --x-assign 0 variant only, as the runner links: the X-mode pair is the
# smoke suite's, which runs the 2-SM build.
add_soc_top_harness_lib(soc_top6_harness 0 6 Vsoc_top6)

# ---- the multi-SM harness smoke (rtl/tb/soc_top_harness/) -------------------
# SMOKE tier only (rtl/CLAUDE.md's settle-first rule): every expectation is
# hand-derived from spec 2 / 5 / 6, never read off the DUT and never off the
# simulator.
if(BUILD_TESTS)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb tb_rtl_soc_top_harness_x${xmode})
        add_executable(${_tb} ${RTL_ROOT}/tb/soc_top_harness/tb_soc_top_harness.cpp)
        if(xmode STREQUAL "0")
            target_link_libraries(${_tb} PRIVATE soc_top_harness catch_main)
        else()
            target_link_libraries(${_tb} PRIVATE soc_top_harness_xunique catch_main)
        endif()
        add_test(NAME rtl_soc_harness_smoke_x${xmode} COMMAND ${_tb})
    endforeach()
endif()
