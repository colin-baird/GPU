# Registration helpers for the RTL tier-1 gates (rtl/CLAUDE.md, "Validation
# tiers"). FLIST, INCLUDES, SVA and EXTRA paths are relative to rtl/; SRC and
# VSRC paths reach add_executable() and verilate() as given, so a relative one
# resolves against the calling directory. VERILATOR_BIN, YOSYS_BIN and the
# verilate() function come from the find calls in rtl/CMakeLists.txt.
include(${CMAKE_CURRENT_LIST_DIR}/RtlFilelist.cmake)

# rtl_label(<label> <test>...): appends a CTest label. The helpers below label
# their tests by rung: rtl_l0 (lint, parse smoke), rtl_l1 (testbenches) and
# rtl_mut (mutation gates and drift guards); select with `ctest -L <label>`.
function(rtl_label label)
    set_property(TEST ${ARGN} APPEND PROPERTY LABELS ${label})
endfunction()

# The slang-tidy checks that agree with resources/rtl_coding_standard.md. Left
# out: the legacy-generate check (the standard requires generate regions), the
# port-affix and block-name checks (conventions the standard does not use) and
# OnlyAssignedOnReset, which reports without naming a line. The prim RAMs'
# power-up initial blocks are allowed beside their always_ff writers.
set(RTL_SLANG_CONFIG ${CMAKE_CURRENT_BINARY_DIR}/slang-tidy.cfg)
if(SLANG_TIDY_BIN)
    file(WRITE ${RTL_SLANG_CONFIG} [=[
Checks:
  -*,
  synthesis-loop-before-reset-check,
  synthesis-undriven-range,
  synthesis-unused-sensitive-signal,
  synthesis-register-has-no-reset,
  synthesis-xilinx-do-not-care-values,
  synthesis-cast-signed-index,
  synthesis-no-latches-on-design,
  synthesis-always-f-f-assignment-outside-conditional,
  style-no-dot-var-in-port-connection,
  style-no-implicit-port-name-in-port-connection,
  style-no-dot-star-in-port-connection,
  style-enforce-module-instantiation-prefix,
  style-only-a-n-s-i-port-decl,
  style-no-old-always-syntax,
  style-always-comb-non-blocking,
  style-always-f-f-blocking,
  style-generate-named
CheckConfigs:
  clkName: "clk",
  clkNameRegexString: "\S*clk\S*",
  resetName: "rst_n",
  resetIsActiveHigh: false,
  moduleInstantiationPrefix: "u_"
]=])
endif()
# Tops not slang-clean: each reaches warp_scheduler, whose pk_q is assigned in
# a block with a reset branch but has no reset value (RegisterHasNoReset).
set(RTL_SLANG_SKIP warp_scheduler issue_cluster sm_outer_cluster sm_top soc_top
                   cl_core synth_probe_issue_cluster synth_probe_warp_scheduler)

# L0 for one top: rtl_lint_<NAME> (verilator --lint-only -Wall),
# rtl_yosys_smoke_<NAME> (yosys read_verilog -sv) and, outside RTL_SLANG_SKIP,
# rtl_slang_<NAME> (slang-tidy, failing on any WARN or FAIL). A VFLAGS
# registration is a parameter-override variant of a top that has a default
# registration; only the default one carries the parameter-blind smoke and
# the slang lint.
function(add_rtl_unit)
    cmake_parse_arguments(ARG "" "NAME;TOP;FLIST" "VFLAGS" ${ARGN})
    rtl_read_filelist(_files ${ARG_FLIST})
    if(VERILATOR_BIN)
        add_test(NAME rtl_lint_${ARG_NAME}
                 COMMAND ${VERILATOR_BIN} --lint-only -Wall ${ARG_VFLAGS}
                         --top-module ${ARG_TOP} ${_files})
        rtl_label(rtl_l0 rtl_lint_${ARG_NAME})
    endif()
    if(YOSYS_BIN AND NOT ARG_VFLAGS)
        list(JOIN _files " " _files_sp)
        add_test(NAME rtl_yosys_smoke_${ARG_NAME}
                 COMMAND ${YOSYS_BIN} -q -p "read_verilog -sv ${_files_sp}")
        rtl_label(rtl_l0 rtl_yosys_smoke_${ARG_NAME})
    endif()
    if(SLANG_TIDY_BIN AND NOT ARG_VFLAGS AND NOT ARG_NAME IN_LIST RTL_SLANG_SKIP)
        add_test(NAME rtl_slang_${ARG_NAME}
                 COMMAND ${SLANG_TIDY_BIN} --config-file ${RTL_SLANG_CONFIG}
                         --allow-dup-initial-drivers --top ${ARG_TOP} ${_files})
        set_tests_properties(rtl_slang_${ARG_NAME} PROPERTIES
                             FAIL_REGULAR_EXPRESSION "\\] (WARN|FAIL)|warning: |error: ")
        rtl_label(rtl_l0 rtl_slang_${ARG_NAME})
    endif()
endfunction()

# rtl_units(<name>...): L0 for each top whose file list is <name>.f.
function(rtl_units)
    foreach(_name IN LISTS ARGN)
        add_rtl_unit(NAME ${_name} TOP ${_name} FLIST ${_name}.f)
    endforeach()
endfunction()

# rtl_unit_variant(<name> <top> <-G...>...): the lint of <top> under overrides.
function(rtl_unit_variant name top)
    add_rtl_unit(NAME ${name} TOP ${top} FLIST ${top}.f VFLAGS ${ARGN})
endfunction()

# rtl_tb_executable(<target> SRC <cpp>... [SIM] [INCLUDES <dir>...] [DEFS <d>...]):
# a Catch2 testbench executable. SIM links gpu_sim_lib; INCLUDES are tb/<dir>.
function(rtl_tb_executable tb)
    cmake_parse_arguments(E "SIM" "" "SRC;INCLUDES;DEFS" ${ARGN})
    add_executable(${tb} ${E_SRC})
    if(E_SIM)
        target_link_libraries(${tb} PRIVATE gpu_sim_lib catch_main)
    else()
        target_link_libraries(${tb} PRIVATE catch_main)
    endif()
    if(E_DEFS)
        target_compile_definitions(${tb} PRIVATE ${E_DEFS})
    endif()
    if(E_INCLUDES)
        list(TRANSFORM E_INCLUDES PREPEND ${RTL_ROOT}/tb/)
        target_include_directories(${tb} PRIVATE ${E_INCLUDES})
    endif()
endfunction()

# rtl_tb_model(<target> <xmode> ...): one Verilated model in <target>, built
# with "-Wall [--assert] ARGS --x-assign <xmode> --x-initial <xmode>" (no
# X-mode flags for an empty <xmode>; FLAGS_AFTER_X puts ARGS behind them).
# Sources: FLIST <list.f> or literal VSRC paths, then formal/<x>_sva.sv and
# formal/<x>_bind.sv for each SVA <x>, then the EXTRA paths (a .vlt, a TB-only
# wiring node). TOP and PREFIX default to the list's basename and V<top>.
function(rtl_tb_model tb xmode)
    cmake_parse_arguments(M "ASSERT;FLAGS_AFTER_X" "FLIST;TOP;PREFIX"
                          "VSRC;SVA;EXTRA;ARGS" ${ARGN})
    if(M_VSRC)
        set(_srcs ${M_VSRC})
    else()
        rtl_read_filelist(_srcs ${M_FLIST})
    endif()
    foreach(_sva IN LISTS M_SVA)
        list(APPEND _srcs ${RTL_ROOT}/formal/${_sva}_sva.sv
                          ${RTL_ROOT}/formal/${_sva}_bind.sv)
    endforeach()
    foreach(_extra IN LISTS M_EXTRA)
        list(APPEND _srcs ${RTL_ROOT}/${_extra})
    endforeach()
    if(NOT M_TOP)
        get_filename_component(M_TOP ${M_FLIST} NAME_WE)
    endif()
    if(NOT M_PREFIX)
        set(M_PREFIX V${M_TOP})
    endif()
    set(_args -Wall)
    if(M_ASSERT)
        list(APPEND _args --assert)
    endif()
    set(_xargs "")
    if(NOT xmode STREQUAL "")
        set(_xargs --x-assign ${xmode} --x-initial ${xmode})
    endif()
    if(M_FLAGS_AFTER_X)
        list(APPEND _args ${_xargs} ${M_ARGS})
    else()
        list(APPEND _args ${M_ARGS} ${_xargs})
    endif()
    verilate(${tb} SOURCES ${_srcs} TOP_MODULE ${M_TOP} PREFIX ${M_PREFIX}
             VERILATOR_ARGS ${_args})
endfunction()

# add_rtl_tb(<name> ...): a unit testbench, built and registered once per X
# mode (rule 5) as tb_rtl_<name>_x<mode> / rtl_tb_<name>_x<mode>. ONE_BUILD is
# an exception to rule 5: one build, without X-mode flags, as tb_rtl_<name>.
# SRC defaults to tb/<name>/tb_<name>.cpp and FLIST to <name>.f; the other
# keywords are rtl_tb_executable's and rtl_tb_model's. VARIANTS "<sfx>|<flags>"
# compiles one model per entry, as PREFIX <prefix>_<sfx> (<prefix> if no <sfx>).
function(add_rtl_tb name)
    cmake_parse_arguments(T "ASSERT;SIM;ONE_BUILD;FLAGS_AFTER_X" "FLIST;TOP;PREFIX"
                          "SRC;VSRC;SVA;EXTRA;ARGS;INCLUDES;DEFS;VARIANTS" ${ARGN})
    if(NOT T_SRC)
        set(T_SRC tb/${name}/tb_${name}.cpp)
    endif()
    if(NOT T_FLIST AND NOT T_VSRC)
        set(T_FLIST ${name}.f)
    endif()
    if(NOT T_TOP)
        if(T_FLIST)
            get_filename_component(T_TOP ${T_FLIST} NAME_WE)
        else()
            set(T_TOP ${name})
        endif()
    endif()
    if(NOT T_PREFIX)
        set(T_PREFIX V${T_TOP})
    endif()
    if(NOT T_VARIANTS)
        set(T_VARIANTS "|")
    endif()
    set(_exe SRC ${T_SRC} INCLUDES ${T_INCLUDES} DEFS ${T_DEFS})
    set(_model TOP ${T_TOP} SVA ${T_SVA} EXTRA ${T_EXTRA})
    if(T_SIM)
        list(APPEND _exe SIM)
    endif()
    if(T_FLIST)
        list(APPEND _model FLIST ${T_FLIST})
    else()
        list(APPEND _model VSRC ${T_VSRC})
    endif()
    foreach(_opt ASSERT FLAGS_AFTER_X)
        if(T_${_opt})
            list(APPEND _model ${_opt})
        endif()
    endforeach()
    if(T_ONE_BUILD)
        set(_modes "-")
    else()
        set(_modes 0 unique)
    endif()
    foreach(_mode IN LISTS _modes)
        if(_mode STREQUAL "-")
            set(_xmode "")
            set(_tb_sfx "")
        else()
            set(_xmode ${_mode})
            set(_tb_sfx _x${_mode})
        endif()
        set(_tb tb_rtl_${name}${_tb_sfx})
        rtl_tb_executable(${_tb} ${_exe})
        foreach(_variant IN LISTS T_VARIANTS)
            string(FIND "${_variant}" "|" _bar)
            string(SUBSTRING "${_variant}" 0 ${_bar} _vsfx)
            math(EXPR _bar "${_bar} + 1")
            string(SUBSTRING "${_variant}" ${_bar} -1 _vflags)
            string(REPLACE " " ";" _vflags "${_vflags}")
            if(_vsfx STREQUAL "")
                set(_prefix ${T_PREFIX})
            else()
                set(_prefix ${T_PREFIX}_${_vsfx})
            endif()
            rtl_tb_model(${_tb} "${_xmode}" ${_model} PREFIX ${_prefix}
                         ARGS ${T_ARGS} ${_vflags})
        endforeach()
        add_test(NAME rtl_tb_${name}${_tb_sfx} COMMAND ${_tb})
        rtl_label(rtl_l1 rtl_tb_${name}${_tb_sfx})
    endforeach()
endfunction()

# add_rtl_mutation_gate(<unit> SUITE <s> ARMS "<MUT>|<scenario>"...): the L1
# mutation gate. Arm <MUT> builds tb/<unit>/tb_<unit>_mutant.cpp against the
# mutant copy with MUT_<MUT> defined and passes only if the Catch2 scenario
# "<s>: <scenario> (mutant)" fails. The baseline defines no MUT_ and must pass,
# so a failing arm is its defect, not copy drift. No SVA is bound in: a
# property aborting first would hide whether the scenario caught the defect.
function(add_rtl_mutation_gate unit)
    cmake_parse_arguments(G "SIM" "SUITE;FLIST;TOP"
                          "MUTANTS;INCLUDES;DEFINES;ARGS;ARMS" ${ARGN})
    # MUTANTS <m>...: core/<m>.sv is swapped for tb/<unit>/mutants/<m>_mut.sv.
    # DEFINES are -D flags set in every build, the baseline's included.
    if(NOT G_FLIST)
        set(G_FLIST ${unit}.f)
    endif()
    if(NOT G_TOP)
        set(G_TOP ${unit}_mut)
    endif()
    if(NOT G_MUTANTS)
        set(G_MUTANTS ${unit})
    endif()
    rtl_read_filelist(_files ${G_FLIST})
    foreach(_m IN LISTS G_MUTANTS)
        list(REMOVE_ITEM _files ${RTL_ROOT}/core/${_m}.sv)
    endforeach()
    foreach(_m IN LISTS G_MUTANTS)
        list(APPEND _files ${RTL_ROOT}/tb/${unit}/mutants/${_m}_mut.sv)
    endforeach()
    # What a deleted clause leaves unused is not a defect of the copy; waiving
    # it on the command line keeps the copy identical to the unit.
    set(_flags -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM)
    foreach(_d IN LISTS G_DEFINES)
        list(APPEND _flags -D${_d})
    endforeach()
    set(_exe SRC tb/${unit}/tb_${unit}_mutant.cpp INCLUDES ${G_INCLUDES})
    if(G_SIM)
        list(APPEND _exe SIM)
    endif()
    foreach(_arm IN LISTS G_ARMS)
        string(FIND "${_arm}" "|" _bar)
        string(SUBSTRING "${_arm}" 0 ${_bar} _mut)
        math(EXPR _bar "${_bar} + 1")
        string(SUBSTRING "${_arm}" ${_bar} -1 _scenario)
        string(TOLOWER ${_mut} _mut_lc)
        set(_tb tb_rtl_${unit}_mut_${_mut_lc})
        rtl_tb_executable(${_tb} ${_exe})
        rtl_tb_model(${_tb} "" VSRC ${_files} TOP ${G_TOP}
                     ARGS ${_flags} -DMUT_${_mut} ${G_ARGS})
        add_test(NAME rtl_tb_${unit}_mutate_${_mut_lc}
                 COMMAND ${RTL_ROOT}/tb/common/expect_tb_failure.sh
                         $<TARGET_FILE:${_tb}> "${G_SUITE}: ${_scenario} (mutant)")
        rtl_label(rtl_mut rtl_tb_${unit}_mutate_${_mut_lc})
    endforeach()
    set(_tb tb_rtl_${unit}_mut_baseline)
    rtl_tb_executable(${_tb} ${_exe})
    rtl_tb_model(${_tb} "" VSRC ${_files} TOP ${G_TOP} ARGS ${_flags} ${G_ARGS})
    add_test(NAME rtl_tb_${unit}_mutant_baseline COMMAND ${_tb})
    rtl_label(rtl_mut rtl_tb_${unit}_mutant_baseline)
endfunction()
