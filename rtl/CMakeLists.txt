# RTL tier-1 gates (rtl/CLAUDE.md): Verilator lint (L0), the yosys parse
# smoke (rtl_coding_standard.md's empirical multi-frontend subset check),
# and Verilated unit TBs (L1). Fit/STA (L4) runs asynchronously on the
# remote Quartus worker (rtl/synth/probes/), never here.

find_program(VERILATOR_BIN verilator HINTS /opt/oss-cad-suite/bin)
find_program(YOSYS_BIN yosys HINTS /opt/oss-cad-suite/bin)
if(NOT VERILATOR_BIN)
    message(WARNING "verilator not found - RTL lint and TB tests not registered")
endif()
if(NOT YOSYS_BIN)
    message(WARNING "yosys not found - RTL parse-smoke tests not registered")
endif()

# Read a canonical .f file list (the single source of truth for a unit's
# membership and compile order; paths relative to rtl/).
function(rtl_read_filelist out_var flist_path)
    # ENCODING UTF-8: without it, file(STRINGS) drops non-ASCII bytes and
    # splits lines at them, turning comment tails into phantom filenames.
    # .f comments stay ASCII-only regardless.
    file(STRINGS ${flist_path} _lines ENCODING UTF-8)
    set(_files "")
    foreach(_line IN LISTS _lines)
        string(STRIP "${_line}" _line)
        if(_line STREQUAL "" OR _line MATCHES "^#")
            continue()
        endif()
        list(APPEND _files ${CMAKE_CURRENT_SOURCE_DIR}/${_line})
    endforeach()
    set(${out_var} "${_files}" PARENT_SCOPE)
endfunction()

# Register the per-unit L0 gates: rtl_lint_<name> (verilator --lint-only
# -Wall) and rtl_yosys_smoke_<name> (read_verilog -sv parse).
function(add_rtl_unit)
    cmake_parse_arguments(ARG "" "NAME;TOP;FLIST" "VFLAGS" ${ARGN})
    rtl_read_filelist(_files ${CMAKE_CURRENT_SOURCE_DIR}/${ARG_FLIST})
    if(VERILATOR_BIN)
        add_test(NAME rtl_lint_${ARG_NAME}
                 COMMAND ${VERILATOR_BIN} --lint-only -Wall ${ARG_VFLAGS}
                         --top-module ${ARG_TOP} ${_files})
    endif()
    # VFLAGS registrations are parameter-override lint variants of a top that
    # already has a default registration; the yosys parse is parameter-blind,
    # so only the default registration carries it.
    if(YOSYS_BIN AND NOT ARG_VFLAGS)
        list(JOIN _files " " _files_sp)
        add_test(NAME rtl_yosys_smoke_${ARG_NAME}
                 COMMAND ${YOSYS_BIN} -q -p "read_verilog -sv ${_files_sp}")
    endif()
endfunction()

if(BUILD_TESTS)
    add_rtl_unit(NAME prim_mult8_s TOP prim_mult8_s FLIST prim_mult8_s.f)
    add_rtl_unit(NAME prim_mult8_s_p2 TOP prim_mult8_s_p2 FLIST prim_mult8_s_p2.f)
    add_rtl_unit(NAME prim_ram_sdp TOP prim_ram_sdp FLIST prim_ram_sdp.f)
    add_rtl_unit(NAME prim_ram_sdp_be TOP prim_ram_sdp_be FLIST prim_ram_sdp_be.f)
    # The output-register-bypassed form takes a different elaboration path and
    # is a shape the L1 data array may instantiate, so it must stay lint-clean
    # on its own (it is not fit-confirmed -- see the wrapper's AMBIGUITY 2).
    add_rtl_unit(NAME prim_ram_sdp_be_no_out_reg TOP prim_ram_sdp_be
                 FLIST prim_ram_sdp_be.f VFLAGS -GOUTPUT_REG=0)
    add_rtl_unit(NAME pipe_delay TOP pipe_delay FLIST pipe_delay.f)
    add_rtl_unit(NAME fifo_reg TOP fifo_reg FLIST fifo_reg.f)
    add_rtl_unit(NAME fifo_ram TOP fifo_ram FLIST fifo_ram.f)
    add_rtl_unit(NAME butterfly_net TOP butterfly_net FLIST butterfly_net.f)
    add_rtl_unit(NAME tensor_array TOP tensor_array FLIST tensor_array.f)
    add_rtl_unit(NAME tensor_mem TOP tensor_mem FLIST tensor_mem.f)
    add_rtl_unit(NAME tensor_cmd_fe TOP tensor_cmd_fe FLIST tensor_cmd_fe.f)
    add_rtl_unit(NAME tensor_stage TOP tensor_stage FLIST tensor_stage.f)
    add_rtl_unit(NAME tensor_seq TOP tensor_seq FLIST tensor_seq.f)
    add_rtl_unit(NAME tensor_drain TOP tensor_drain FLIST tensor_drain.f)
    add_rtl_unit(NAME tensor_core_cluster TOP tensor_core_cluster
                 FLIST tensor_core_cluster.f)
    add_rtl_unit(NAME smem_bank_array TOP smem_bank_array
                 FLIST smem_bank_array.f)
    add_rtl_unit(NAME smem_route_detect TOP smem_route_detect
                 FLIST smem_route_detect.f)
    add_rtl_unit(NAME smem_serial_drain TOP smem_serial_drain
                 FLIST smem_serial_drain.f)
    add_rtl_unit(NAME smem_unit TOP smem_unit FLIST smem_unit.f)
    # The dedicated-engine-write form is one parameter away from the default
    # client form and must stay lint-clean too (both are fit probes).
    add_rtl_unit(NAME smem_unit_eng_dedicated TOP smem_unit FLIST smem_unit.f
                 VFLAGS -GENG_WRITE_CLIENT=0)
    add_rtl_unit(NAME tensor_smem_cluster TOP tensor_smem_cluster
                 FLIST tensor_smem_cluster.f)
    add_rtl_unit(NAME mem_bus_wrapper TOP mem_bus_wrapper FLIST mem_bus_wrapper.f)
    add_rtl_unit(NAME lsu_mem_if TOP lsu_mem_if FLIST lsu_mem_if.f)
    add_rtl_unit(NAME lsu_mem_cluster TOP lsu_mem_cluster FLIST lsu_mem_cluster.f)
    add_rtl_unit(NAME l1_bank_array TOP l1_bank_array FLIST l1_bank_array.f)
    add_rtl_unit(NAME l1_data_array TOP l1_data_array FLIST l1_data_array.f)
    # The one-beat degenerate form (BEAT_LANES = LANES) is the sim's regression
    # anchor config and takes a different elaboration path -- a single-entry
    # beat one-hot and a zero-width replication in its increment constant -- so
    # it must stay lint-clean on its own.
    add_rtl_unit(NAME l1_data_array_one_beat TOP l1_data_array
                 FLIST l1_data_array.f VFLAGS -GBEAT_LANES=32)
    add_rtl_unit(NAME l1_tag_array TOP l1_tag_array FLIST l1_tag_array.f)
    add_rtl_unit(NAME l1_mshr TOP l1_mshr FLIST l1_mshr.f)
    # A wider file takes a different elaboration path -- a 3-bit index, a
    # NUM_MSHRS-wide successor one-hot and a wider transport id field -- so the
    # generic form must stay lint-clean on its own.
    add_rtl_unit(NAME l1_mshr_eight TOP l1_mshr FLIST l1_mshr.f
                 VFLAGS -GNUM_MSHRS=8)
    add_rtl_unit(NAME l1_fill_skid TOP l1_fill_skid FLIST l1_fill_skid.f)
    # A wider file changes the skid's index width AND its depth (the depth is
    # NUM_MSHRS x LINE_BEATS, the structural ceiling), so the generic form takes
    # a different elaboration path and must stay lint-clean on its own.
    add_rtl_unit(NAME l1_fill_skid_eight TOP l1_fill_skid FLIST l1_fill_skid.f
                 VFLAGS -GNUM_MSHRS=8)
    add_rtl_unit(NAME l1_pin_file TOP l1_pin_file FLIST l1_pin_file.f)
    # A smaller set count changes the pin vector's decoder/mux geometry, so
    # that elaboration path must stay lint-clean too.
    add_rtl_unit(NAME l1_pin_file_small TOP l1_pin_file FLIST l1_pin_file.f
                 VFLAGS -GLINES=64)
    add_rtl_unit(NAME lsu_l1 TOP lsu_l1 FLIST lsu_l1.f)
    # A wider MSHR file moves the controller's index width, its release and
    # entry-read decoders and the fill-receipt select, so the generic form must
    # stay lint-clean on its own.
    add_rtl_unit(NAME lsu_l1_eight TOP lsu_l1 FLIST lsu_l1.f
                 VFLAGS -GNUM_MSHRS=8)
    # A wider lane<->line beat halves the install run and the tap count, which
    # takes a different elaboration path (a 1-bit tap counter, a two-beat
    # install). BEAT_LANES and LINE_BEATS move together -- the controller's
    # elaboration guard requires the install run to be exactly one line of
    # transport beats.
    add_rtl_unit(NAME lsu_l1_wide_beat TOP lsu_l1 FLIST lsu_l1.f
                 VFLAGS -GBEAT_LANES=16 -GLINE_BEATS=2)
    add_rtl_unit(NAME l1_cluster TOP l1_cluster FLIST l1_cluster.f)
    # A wider MSHR file at composed scope moves the id space the skid and the
    # file share, so the whole node's elaboration path must stay clean too.
    add_rtl_unit(NAME l1_cluster_eight TOP l1_cluster FLIST l1_cluster.f
                 VFLAGS -GNUM_MSHRS=8)
    # A doubled set count moves the tag width, the pin vector and the banks'
    # depth together -- the one geometry knob the node leaves free (BEAT_LANES
    # is pinned by the transport's beat width, see l1_cluster's guards).
    add_rtl_unit(NAME l1_cluster_512 TOP l1_cluster FLIST l1_cluster.f
                 VFLAGS -GLINES=512)
    add_rtl_unit(NAME synth_probe_mult_pack TOP synth_probe_mult_pack
                 FLIST synth_probe_mult_pack.f)
    add_rtl_unit(NAME synth_probe_pe_pack TOP synth_probe_pe_pack
                 FLIST synth_probe_pe_pack.f)
    add_rtl_unit(NAME synth_probe_ram_sdp TOP synth_probe_ram_sdp
                 FLIST synth_probe_ram_sdp.f)
    add_rtl_unit(NAME synth_probe_ram_sdp_be TOP synth_probe_ram_sdp_be
                 FLIST synth_probe_ram_sdp_be.f)
    add_rtl_unit(NAME synth_probe_fifo_ram TOP synth_probe_fifo_ram
                 FLIST synth_probe_fifo_ram.f)
    add_rtl_unit(NAME synth_probe_tensor_cmd_fe TOP synth_probe_tensor_cmd_fe
                 FLIST synth_probe_tensor_cmd_fe.f)
    add_rtl_unit(NAME synth_probe_tensor_stage TOP synth_probe_tensor_stage
                 FLIST synth_probe_tensor_stage.f)
    add_rtl_unit(NAME synth_probe_tensor_cluster TOP synth_probe_tensor_cluster
                 FLIST synth_probe_tensor_cluster.f)
    add_rtl_unit(NAME synth_probe_smem TOP synth_probe_smem
                 FLIST synth_probe_smem.f)
    add_rtl_unit(NAME synth_probe_smem_eng_dedicated TOP synth_probe_smem
                 FLIST synth_probe_smem.f VFLAGS -GENG_WRITE_CLIENT=0)
    add_rtl_unit(NAME synth_probe_tensor_smem_cluster
                 TOP synth_probe_tensor_smem_cluster
                 FLIST synth_probe_tensor_smem_cluster.f)
    add_rtl_unit(NAME synth_probe_l1_data_array TOP synth_probe_l1_data_array
                 FLIST synth_probe_l1_data_array.f)
    add_rtl_unit(NAME synth_probe_l1_tag_array TOP synth_probe_l1_tag_array
                 FLIST synth_probe_l1_tag_array.f)
    add_rtl_unit(NAME synth_probe_l1_mshr TOP synth_probe_l1_mshr
                 FLIST synth_probe_l1_mshr.f)
    add_rtl_unit(NAME synth_probe_l1_fill_skid TOP synth_probe_l1_fill_skid
                 FLIST synth_probe_l1_fill_skid.f)
    add_rtl_unit(NAME synth_probe_mem_cluster TOP synth_probe_mem_cluster
                 FLIST synth_probe_mem_cluster.f)
    add_rtl_unit(NAME synth_probe_lsu_l1 TOP synth_probe_lsu_l1
                 FLIST synth_probe_lsu_l1.f)
    add_rtl_unit(NAME synth_probe_l1_cluster TOP synth_probe_l1_cluster
                 FLIST synth_probe_l1_cluster.f)
endif()

# ---- Mutant-copy drift guards ---------------------------------------------
# Every mutation gate below rests on the claim that its deliberately broken
# copy IS the unit outside its `ifdef MUT_* points. The mutant baseline CTest
# only checks that claim where the scenarios happen to look; this checks it
# mechanically, by collapsing every mutation construct to its `else arm and
# diffing the result against rtl/core/<unit>.sv character for character. A
# campaign that edits a unit without regenerating its copy goes red here
# instead of leaving arms that still fail, but for the wrong reason.
if(BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        foreach(_unit IN ITEMS tensor_cmd_fe tensor_stage tensor_seq tensor_drain
                              mem_bus_wrapper lsu_mem_if)
            add_test(NAME rtl_mutant_drift_${_unit}
                     COMMAND ${Python3_EXECUTABLE}
                             ${CMAKE_CURRENT_SOURCE_DIR}/tb/mutant_drift_guard.py
                             --unit ${_unit}
                             --core ${CMAKE_CURRENT_SOURCE_DIR}/core/${_unit}.sv
                             --mutant ${CMAKE_CURRENT_SOURCE_DIR}/tb/${_unit}/mutants/${_unit}_mut.sv)
        endforeach()
    else()
        message(WARNING "python3 not found - mutant drift guards not registered")
    endif()
endif()

# ---- Verilated unit TBs (L1) ----------------------------------------------
if(BUILD_TESTS AND VERILATOR_BIN)
    find_package(verilator HINTS /opt/oss-cad-suite/share/verilator /opt/oss-cad-suite)
    if(NOT verilator_FOUND)
        message(WARNING "verilator CMake package not found - RTL TBs not built")
    else()
        # prim_mult8_s: exhaustive 65536-product check (wrapper artifact 1
        # vs artifact 4).
        add_executable(tb_rtl_prim_mult8_s tb/prim_mult8_s/tb_prim_mult8_s.cpp)
        target_link_libraries(tb_rtl_prim_mult8_s PRIVATE catch_main)
        verilate(tb_rtl_prim_mult8_s
                 SOURCES prim/prim_mult8_s.sv
                 TOP_MODULE prim_mult8_s
                 PREFIX Vprim_mult8_s
                 VERILATOR_ARGS -Wall)
        add_test(NAME rtl_tb_prim_mult8_s COMMAND tb_rtl_prim_mult8_s)

        # prim_mult8_s_p2: exhaustive pipelined sweep + en-gating freeze
        # (wrapper artifact 1 vs artifact 4).
        add_executable(tb_rtl_prim_mult8_s_p2
                       tb/prim_mult8_s_p2/tb_prim_mult8_s_p2.cpp)
        target_link_libraries(tb_rtl_prim_mult8_s_p2 PRIVATE catch_main)
        verilate(tb_rtl_prim_mult8_s_p2
                 SOURCES prim/prim_mult8_s_p2.sv
                 TOP_MODULE prim_mult8_s_p2
                 PREFIX Vprim_mult8_s_p2
                 VERILATOR_ARGS -Wall)
        add_test(NAME rtl_tb_prim_mult8_s_p2 COMMAND tb_rtl_prim_mult8_s_p2)

        # prim_ram_sdp: model-vs-documented-M10K-semantics TB, built four
        # ways -- both OUTPUT_REG variants (the read-latency table is a
        # parameter, so each arm needs its own build; the TB learns which
        # one it is from TB_OUTPUT_REG) crossed with the rule-5 X-discipline
        # double-run. The wrapper's power-up `initial` block is what makes
        # --x-assign 0 and unique agree; the power-up test proves it.
        foreach(oreg IN ITEMS 0 1)
            foreach(xmode IN ITEMS 0 unique)
                set(_tb tb_rtl_prim_ram_sdp_or${oreg}_x${xmode})
                add_executable(${_tb} tb/prim_ram_sdp/tb_prim_ram_sdp.cpp)
                target_link_libraries(${_tb} PRIVATE catch_main)
                target_compile_definitions(${_tb} PRIVATE TB_OUTPUT_REG=${oreg})
                verilate(${_tb}
                         SOURCES prim/prim_ram_sdp.sv
                         TOP_MODULE prim_ram_sdp
                         PREFIX Vprim_ram_sdp
                         VERILATOR_ARGS -Wall -GOUTPUT_REG=${oreg}
                                        --x-assign ${xmode} --x-initial ${xmode})
                add_test(NAME rtl_tb_prim_ram_sdp_or${oreg}_x${xmode} COMMAND ${_tb})
            endforeach()
        endforeach()

        # prim_ram_sdp_be: the same model-vs-documented-M10K-semantics TB for
        # the byte-enabled wrapper, built the same four ways, and additionally
        # covering the lane-masking rule (enabled lanes take the data, masked
        # lanes retain) and the wen/wben interaction.
        foreach(oreg IN ITEMS 0 1)
            foreach(xmode IN ITEMS 0 unique)
                set(_tb tb_rtl_prim_ram_sdp_be_or${oreg}_x${xmode})
                add_executable(${_tb} tb/prim_ram_sdp_be/tb_prim_ram_sdp_be.cpp)
                target_link_libraries(${_tb} PRIVATE catch_main)
                target_compile_definitions(${_tb} PRIVATE TB_OUTPUT_REG=${oreg})
                verilate(${_tb}
                         SOURCES prim/prim_ram_sdp_be.sv
                         TOP_MODULE prim_ram_sdp_be
                         PREFIX Vprim_ram_sdp_be
                         VERILATOR_ARGS -Wall -GOUTPUT_REG=${oreg}
                                        --x-assign ${xmode} --x-initial ${xmode})
                add_test(NAME rtl_tb_prim_ram_sdp_be_or${oreg}_x${xmode} COMMAND ${_tb})
            endforeach()
        endforeach()

        # pipe_delay: directed/random TB at a representative parameterization.
        add_executable(tb_rtl_pipe_delay tb/pipe_delay/tb_pipe_delay.cpp)
        target_link_libraries(tb_rtl_pipe_delay PRIVATE catch_main)
        verilate(tb_rtl_pipe_delay
                 SOURCES common/pipe_delay.sv
                 TOP_MODULE pipe_delay
                 PREFIX Vpipe_delay
                 VERILATOR_ARGS -Wall -GWIDTH=8 -GDEPTH=4)
        add_test(NAME rtl_tb_pipe_delay COMMAND tb_rtl_pipe_delay)

        # fifo_ram / fifo_reg: the two show-ahead FIFOs in rtl/common/, checked
        # against the queue contract in their headers by one shared scenario
        # suite (tb/fifo_common/) plus their bound SVA. Each TB carries four
        # parameterizations as separate Verilated models -- DEPTH 4 (the
        # minimum), 5 (non-power-of-two), 16 and 128, at WIDTH 8/32/48 (48 =
        # tensor_pkg::TENSOR_CMD_W) -- crossed with the rule-5 X-discipline
        # double-run.
        set(FIFO_SFX   d4w32 d5w8 d16w48 d128w48)
        set(FIFO_DEPTH 4     5    16     128)
        set(FIFO_WIDTH 32    8    48     48)
        list(LENGTH FIFO_SFX _fifo_n)
        math(EXPR _fifo_last "${_fifo_n} - 1")
        rtl_read_filelist(FIFO_RAM_FILES fifo_ram.f)
        rtl_read_filelist(FIFO_REG_FILES fifo_reg.f)
        foreach(xmode IN ITEMS 0 unique)
            foreach(_kind IN ITEMS ram reg)
                set(_tb tb_rtl_fifo_${_kind}_x${xmode})
                add_executable(${_tb} tb/fifo_${_kind}/tb_fifo_${_kind}.cpp)
                target_link_libraries(${_tb} PRIVATE catch_main)
                target_include_directories(${_tb} PRIVATE
                                           ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common)
                if(_kind STREQUAL "ram")
                    set(_srcs ${FIFO_RAM_FILES})
                else()
                    set(_srcs ${FIFO_REG_FILES})
                endif()
                list(APPEND _srcs
                     ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_${_kind}_sva.sv
                     ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_${_kind}_bind.sv)
                foreach(_i RANGE ${_fifo_last})
                    list(GET FIFO_SFX ${_i} _sfx)
                    list(GET FIFO_DEPTH ${_i} _depth)
                    list(GET FIFO_WIDTH ${_i} _width)
                    verilate(${_tb}
                             SOURCES ${_srcs}
                             TOP_MODULE fifo_${_kind}
                             PREFIX Vfifo_${_kind}_${_sfx}
                             VERILATOR_ARGS -Wall --assert
                                            -GWIDTH=${_width} -GDEPTH=${_depth}
                                            --x-assign ${xmode} --x-initial ${xmode})
                endforeach()
                add_test(NAME rtl_tb_fifo_${_kind}_x${xmode} COMMAND ${_tb})
            endforeach()
        endforeach()

        # fifo_ram vs fifo_reg: the port-compatibility claim both headers make,
        # checked by driving one stimulus into both and comparing every output
        # every cycle.
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_fifo_equiv_x${xmode})
            add_executable(${_tb} tb/fifo_equiv/tb_fifo_equiv.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                                       ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common)
            verilate(${_tb}
                     SOURCES ${FIFO_RAM_FILES}
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_ram_sva.sv
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_ram_bind.sv
                     TOP_MODULE fifo_ram
                     PREFIX Vfifo_ram_eq
                     VERILATOR_ARGS -Wall --assert -GWIDTH=48 -GDEPTH=16
                                    --x-assign ${xmode} --x-initial ${xmode})
            verilate(${_tb}
                     SOURCES ${FIFO_REG_FILES}
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_sva.sv
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_bind.sv
                     TOP_MODULE fifo_reg
                     PREFIX Vfifo_reg_eq
                     VERILATOR_ARGS -Wall --assert -GWIDTH=48 -GDEPTH=16
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_fifo_equiv_x${xmode} COMMAND ${_tb})
        endforeach()

        # tensor_array: oracle TB (gpu_sim execute_tmma_tile) + bound SVA,
        # built twice for the rule-5 X-discipline double-run: any behavioral
        # difference between --x-assign 0 and --x-assign unique is a bug.
        rtl_read_filelist(TENSOR_ARRAY_FILES tensor_array.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_tensor_array_x${xmode})
            add_executable(${_tb} tb/tensor_array/tb_tensor_array.cpp)
            target_link_libraries(${_tb} PRIVATE gpu_sim_lib catch_main)
            verilate(${_tb}
                     SOURCES ${TENSOR_ARRAY_FILES}
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_array_sva.sv
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_array_bind.sv
                     TOP_MODULE tensor_array
                     PREFIX Vtensor_array
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_tensor_array_x${xmode} COMMAND ${_tb})
        endforeach()

        # tensor_mem: oracle TB (gpu_sim FunctionalTensorMemory + the pinned
        # RMW/read port timing) + bound SVA, in both X modes.
        rtl_read_filelist(TENSOR_MEM_FILES tensor_mem.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_tensor_mem_x${xmode})
            add_executable(${_tb} tb/tensor_mem/tb_tensor_mem.cpp)
            target_link_libraries(${_tb} PRIVATE gpu_sim_lib catch_main)
            verilate(${_tb}
                     SOURCES ${TENSOR_MEM_FILES}
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_mem_sva.sv
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_mem_bind.sv
                     TOP_MODULE tensor_mem
                     PREFIX Vtensor_mem
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_tensor_mem_x${xmode} COMMAND ${_tb})
        endforeach()

        # tensor_cmd_fe: the orchestrator's command front-end, checked against
        # its port contract restated as two queues (tb/tensor_cmd_fe/) plus its
        # bound SVA and the two sub-FIFOs' own bound checkers. Two
        # parameterizations as separate Verilated models -- the shipped
        # defaults, and a non-power-of-two arrival queue at the minimum
        # in-flight depth so both capacity boundaries are reached in a handful
        # of cycles -- crossed with the rule-5 X-discipline double-run.
        rtl_read_filelist(TENSOR_CMD_FE_FILES tensor_cmd_fe.f)
        set(CMDFE_SFX      d128i8 d5i4)
        set(CMDFE_DEPTH    128    5)
        set(CMDFE_INFLIGHT 8      4)
        list(LENGTH CMDFE_SFX _cmdfe_n)
        math(EXPR _cmdfe_last "${_cmdfe_n} - 1")
        set(CMDFE_SVA
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_cmd_fe_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_cmd_fe_bind.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_ram_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_ram_bind.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_bind.sv)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_tensor_cmd_fe_x${xmode})
            add_executable(${_tb} tb/tensor_cmd_fe/tb_tensor_cmd_fe.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe)
            foreach(_i RANGE ${_cmdfe_last})
                list(GET CMDFE_SFX ${_i} _sfx)
                list(GET CMDFE_DEPTH ${_i} _depth)
                list(GET CMDFE_INFLIGHT ${_i} _infl)
                verilate(${_tb}
                         SOURCES ${TENSOR_CMD_FE_FILES} ${CMDFE_SVA}
                         TOP_MODULE tensor_cmd_fe
                         PREFIX Vtensor_cmd_fe_${_sfx}
                         VERILATOR_ARGS -Wall --assert
                                        -GDEPTH=${_depth}
                                        -GINFLIGHT_DEPTH=${_infl}
                                        --x-assign ${xmode} --x-initial ${xmode})
            endforeach()
            add_test(NAME rtl_tb_tensor_cmd_fe_x${xmode} COMMAND ${_tb})
        endforeach()

        # The L1 mutation gate. Each arm builds a deliberately broken copy of
        # the unit (tb/tensor_cmd_fe/mutants/) against the SAME scenarios and
        # requires the named one to FAIL -- without these, a suite that checked
        # nothing would look exactly like a suite that checked everything. No
        # SVA is bound in: the question is whether the scenario catches the
        # defect, and a bound property aborting first would not answer it.
        #
        # RTL_MUT_WAIVERS: an arm that deletes a clause leaves whatever that
        # clause read behind, so UNUSEDSIGNAL / UNUSEDPARAM are properties of
        # the injection rather than defects in the copy. They are waived on the
        # command line rather than with pragmas in the copy, which is what lets
        # the copy stay character-for-character the unit (rtl_mutant_drift_*).
        set(RTL_MUT_WAIVERS -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM)
        set(TENSOR_CMD_FE_MUT_FILES ${TENSOR_CMD_FE_FILES})
        list(REMOVE_ITEM TENSOR_CMD_FE_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/core/tensor_cmd_fe.sv)
        list(APPEND TENSOR_CMD_FE_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe/mutants/tensor_cmd_fe_mut.sv)
        set(CMDFE_MUTATIONS TMEMZ_FASTPATH COMP_IDENTITY_AT_TAKE COMP_NO_FREEZE
                            COMP_REGISTERED SIZE_ON_TAKE)
        set(CMDFE_MUT_SCENARIOS
            "TensorCmdFe: completions leave in arrival order (mutant)"
            "TensorCmdFe: completions leave in arrival order (mutant)"
            "TensorCmdFe: a frozen cycle neither accepts nor retires (mutant)"
            "TensorCmdFe: completions leave in arrival order (mutant)"
            "TensorCmdFe: occupancy accessors span both queues (mutant)")
        list(LENGTH CMDFE_MUTATIONS _cmdfe_mut_n)
        math(EXPR _cmdfe_mut_last "${_cmdfe_mut_n} - 1")
        foreach(_i RANGE ${_cmdfe_mut_last})
            list(GET CMDFE_MUTATIONS ${_i} _mut)
            list(GET CMDFE_MUT_SCENARIOS ${_i} _scenario)
            string(TOLOWER ${_mut} _mut_lc)
            set(_tb tb_rtl_tensor_cmd_fe_mut_${_mut_lc})
            add_executable(${_tb} tb/tensor_cmd_fe/tb_tensor_cmd_fe_mutant.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe)
            verilate(${_tb}
                     SOURCES ${TENSOR_CMD_FE_MUT_FILES}
                     TOP_MODULE tensor_cmd_fe_mut
                     PREFIX Vtensor_cmd_fe_mut
                     VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -DMUT_${_mut}
                                    -GDEPTH=128 -GINFLIGHT_DEPTH=8)
            add_test(NAME rtl_tb_tensor_cmd_fe_mutate_${_mut_lc}
                     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe/expect_tb_failure.sh
                             $<TARGET_FILE:${_tb}> ${_scenario})
        endforeach()

        # The mutants' baseline: the same copy with NO mutation define, which is
        # behaviorally the unit. It must PASS the same scenarios -- otherwise a
        # mutation arm's failure could be copy drift rather than the defect the
        # arm exists to inject, and every expect-fail above would be vacuous.
        add_executable(tb_rtl_tensor_cmd_fe_mut_baseline
                       tb/tensor_cmd_fe/tb_tensor_cmd_fe_mutant.cpp)
        target_link_libraries(tb_rtl_tensor_cmd_fe_mut_baseline PRIVATE catch_main)
        target_include_directories(tb_rtl_tensor_cmd_fe_mut_baseline PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe)
        verilate(tb_rtl_tensor_cmd_fe_mut_baseline
                 SOURCES ${TENSOR_CMD_FE_MUT_FILES}
                 TOP_MODULE tensor_cmd_fe_mut
                 PREFIX Vtensor_cmd_fe_mut
                 VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -GDEPTH=128 -GINFLIGHT_DEPTH=8)
        add_test(NAME rtl_tb_tensor_cmd_fe_mutant_baseline
                 COMMAND tb_rtl_tensor_cmd_fe_mut_baseline)

        # tensor_stage: the orchestrator's operand staging buffer and SMEM
        # streamer, checked against its contract restated as a fill engine, a
        # slot ledger, an admit queue and a swizzled read-out
        # (tb/tensor_stage/) plus its bound SVA and the admit queue's own
        # checker. Two parameterizations as separate Verilated models -- the
        # shipped defaults, and a wider slot pool at the MINIMUM admit depth
        # the header's sizing note permits (FILL_READS + 2) -- crossed
        # with the rule-5 X-discipline double-run.
        rtl_read_filelist(TENSOR_STAGE_FILES tensor_stage.f)
        set(STAGE_SFX   s2a12 s4a10)
        set(STAGE_SLOTS 2     4)
        set(STAGE_ADMIT 12    10)
        list(LENGTH STAGE_SFX _stage_n)
        math(EXPR _stage_last "${_stage_n} - 1")
        set(STAGE_SVA
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_stage_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_stage_bind.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_bind.sv)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_tensor_stage_x${xmode})
            add_executable(${_tb} tb/tensor_stage/tb_tensor_stage.cpp)
            target_link_libraries(${_tb} PRIVATE gpu_sim_lib catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_stage)
            foreach(_i RANGE ${_stage_last})
                list(GET STAGE_SFX ${_i} _sfx)
                list(GET STAGE_SLOTS ${_i} _slots)
                list(GET STAGE_ADMIT ${_i} _admit)
                verilate(${_tb}
                         SOURCES ${TENSOR_STAGE_FILES} ${STAGE_SVA}
                         TOP_MODULE tensor_stage
                         PREFIX Vtensor_stage_${_sfx}
                         VERILATOR_ARGS -Wall --assert
                                        -GSLOTS=${_slots}
                                        -GADMIT_DEPTH=${_admit}
                                        --x-assign ${xmode} --x-initial ${xmode})
            endforeach()
            add_test(NAME rtl_tb_tensor_stage_x${xmode} COMMAND ${_tb})
        endforeach()

        # The L1 mutation gate, as for tensor_cmd_fe: each arm builds a
        # deliberately broken copy against the SAME scenarios and requires the
        # named one to FAIL. No SVA is bound in -- the question is whether the
        # scenario catches the defect, and a bound property aborting first would
        # not answer it.
        set(TENSOR_STAGE_MUT_FILES ${TENSOR_STAGE_FILES})
        list(REMOVE_ITEM TENSOR_STAGE_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/core/tensor_stage.sv)
        list(APPEND TENSOR_STAGE_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_stage/mutants/tensor_stage_mut.sv)
        set(STAGE_MUTATIONS FILL_A_FIRST FILL_DESCENDING
                            FIRST_READ_ON_DECIDE DECIDE_ON_IDLE
                            SWIZZLE_IDENTITY KEY_NOT_STAGED
                            READY_EARLY LOOKAHEAD_ONE
                            FILL_DURING_BURST NO_HEAD_BYPASS
                            ACQUIRE_NO_FREEZE REQ_START_GAP_INVERTED
                            SELECT_ON_PORT_WIRES)
        set(STAGE_MUT_SCENARIOS
            "TensorStage: a fill walks B then A ascending (mutant)"
            "TensorStage: a fill walks B then A ascending (mutant)"
            "TensorStage: a fill walks B then A ascending (mutant)"
            "TensorStage: mixed traffic under backpressure and freezes (mutant)"
            "TensorStage: read-out undoes the intra-tile row swizzle (mutant)"
            "TensorStage: read-out undoes the intra-tile row swizzle (mutant)"
            "TensorStage: the start gate opens at fill start plus fetch cycles (mutant)"
            "TensorStage: the start gate opens at fill start plus fetch cycles (mutant)"
            "TensorStage: a TMEMLD burst never overlaps a fill (mutant)"
            "TensorStage: each op class is taken when its contract says (mutant)"
            "TensorStage: the read-port grant is held for a fill and released between (mutant)"
            "TensorStage: each op class is taken when its contract says (mutant)"
            "TensorStage: the read-out serves a run begun at the tightest lead (mutant)")
        list(LENGTH STAGE_MUTATIONS _stage_mut_n)
        math(EXPR _stage_mut_last "${_stage_mut_n} - 1")
        foreach(_i RANGE ${_stage_mut_last})
            list(GET STAGE_MUTATIONS ${_i} _mut)
            list(GET STAGE_MUT_SCENARIOS ${_i} _scenario)
            string(TOLOWER ${_mut} _mut_lc)
            set(_tb tb_rtl_tensor_stage_mut_${_mut_lc})
            add_executable(${_tb} tb/tensor_stage/tb_tensor_stage_mutant.cpp)
            target_link_libraries(${_tb} PRIVATE gpu_sim_lib catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_stage)
            verilate(${_tb}
                     SOURCES ${TENSOR_STAGE_MUT_FILES}
                     TOP_MODULE tensor_stage_mut
                     PREFIX Vtensor_stage_mut
                     VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -DMUT_${_mut}
                                    -GSLOTS=2 -GADMIT_DEPTH=12)
            add_test(NAME rtl_tb_tensor_stage_mutate_${_mut_lc}
                     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe/expect_tb_failure.sh
                             $<TARGET_FILE:${_tb}> ${_scenario})
        endforeach()

        # The mutants' baseline: the same copy with NO mutation define, which is
        # behaviorally the unit. It must PASS the same scenarios -- otherwise a
        # mutation arm's failure could be copy drift rather than the defect the
        # arm exists to inject, and every expect-fail above would be vacuous.
        add_executable(tb_rtl_tensor_stage_mut_baseline
                       tb/tensor_stage/tb_tensor_stage_mutant.cpp)
        target_link_libraries(tb_rtl_tensor_stage_mut_baseline
                              PRIVATE gpu_sim_lib catch_main)
        target_include_directories(tb_rtl_tensor_stage_mut_baseline PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_stage)
        verilate(tb_rtl_tensor_stage_mut_baseline
                 SOURCES ${TENSOR_STAGE_MUT_FILES}
                 TOP_MODULE tensor_stage_mut
                 PREFIX Vtensor_stage_mut
                 VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -GSLOTS=2 -GADMIT_DEPTH=12)
        add_test(NAME rtl_tb_tensor_stage_mutant_baseline
                 COMMAND tb_rtl_tensor_stage_mut_baseline)

        # tensor_seq: the orchestrator's stream sequencer, checked against its
        # contract restated as absolute-cycle schedule arithmetic
        # (tb/tensor_seq/) plus its bound SVA. Two parameterizations as separate
        # Verilated models -- the shipped slot count, and a wider slot pool so
        # the index port's slot leg is more than one bit -- crossed with the
        # rule-5 X-discipline double-run. DIM is not swept: spec 4.6.1 fixes
        # tensor_array_dim at 16 in v1 and tensor_pkg's completion constants are
        # derived from the package dimension, not from this module's parameter.
        rtl_read_filelist(TENSOR_SEQ_FILES tensor_seq.f)
        set(SEQ_SFX   s2 s4)
        set(SEQ_SLOTS 2  4)
        list(LENGTH SEQ_SFX _seq_n)
        math(EXPR _seq_last "${_seq_n} - 1")
        set(SEQ_SVA
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_seq_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_seq_bind.sv)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_tensor_seq_x${xmode})
            add_executable(${_tb} tb/tensor_seq/tb_tensor_seq.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_seq)
            foreach(_i RANGE ${_seq_last})
                list(GET SEQ_SFX ${_i} _sfx)
                list(GET SEQ_SLOTS ${_i} _slots)
                verilate(${_tb}
                         SOURCES ${TENSOR_SEQ_FILES} ${SEQ_SVA}
                         TOP_MODULE tensor_seq
                         PREFIX Vtensor_seq_${_sfx}
                         VERILATOR_ARGS -Wall --assert
                                        -GSLOTS=${_slots}
                                        --x-assign ${xmode} --x-initial ${xmode})
            endforeach()
            add_test(NAME rtl_tb_tensor_seq_x${xmode} COMMAND ${_tb})
        endforeach()

        # The L1 mutation gate, as for the other units: each arm builds a
        # deliberately broken copy against the SAME scenarios and requires the
        # named one to FAIL. No SVA is bound in -- the question is whether the
        # scenario catches the defect, and a bound property aborting first would
        # not answer it.
        set(TENSOR_SEQ_MUT_FILES ${TENSOR_SEQ_FILES})
        list(REMOVE_ITEM TENSOR_SEQ_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/core/tensor_seq.sv)
        list(APPEND TENSOR_SEQ_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_seq/mutants/tensor_seq_mut.sv)
        set(SEQ_MUTATIONS COMMIT_LEAD_TWO CADENCE_OFF_BY_ONE
                          MOVE_CHAINS_ON_CAD MOVE_GATE_TIGHT DONE_FIXED_LEAD
                          RUN_SHORT ACT_OFFSET_TWO TAKE_AT_COMMIT DESC_AT_TAKE
                          DESC_ON_COMMIT_CYCLE TMEMLD_NO_GRANT TAKE_NO_FREEZE
                          MOVE_COMP_DECREMENT MOVE_CHAIN_AT_S2)
        set(SEQ_MUT_SCENARIOS
            "TensorSeq: a tile's beat runs and take hang off its commit (mutant)"
            "TensorSeq: back-to-back tiles run at exactly the array dimension (mutant)"
            "TensorSeq: a TMEMZ executes on the prior completion cycle (mutant)"
            "TensorSeq: the head-visibility clamp delays the commit and not the start (mutant)"
            "TensorSeq: the head-visibility clamp delays the commit and not the start (mutant)"
            "TensorSeq: a tile's beat runs and take hang off its commit (mutant)"
            "TensorSeq: a tile's beat runs and take hang off its commit (mutant)"
            "TensorSeq: a tile's beat runs and take hang off its commit (mutant)"
            "TensorSeq: a tile's beat runs and take hang off its commit (mutant)"
            "TensorSeq: a tile's beat runs and take hang off its commit (mutant)"
            "TensorSeq: a TMEMLD is never taken without the committed grant (mutant)"
            "TensorSeq: a frozen cycle is not a cycle (mutant)"
            "TensorSeq: consecutive moves cost one cycle each (mutant)"
            "TensorSeq: consecutive moves cost one cycle each (mutant)")
        list(LENGTH SEQ_MUTATIONS _seq_mut_n)
        math(EXPR _seq_mut_last "${_seq_mut_n} - 1")
        foreach(_i RANGE ${_seq_mut_last})
            list(GET SEQ_MUTATIONS ${_i} _mut)
            list(GET SEQ_MUT_SCENARIOS ${_i} _scenario)
            string(TOLOWER ${_mut} _mut_lc)
            set(_tb tb_rtl_tensor_seq_mut_${_mut_lc})
            add_executable(${_tb} tb/tensor_seq/tb_tensor_seq_mutant.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_seq)
            verilate(${_tb}
                     SOURCES ${TENSOR_SEQ_MUT_FILES}
                     TOP_MODULE tensor_seq_mut
                     PREFIX Vtensor_seq_mut
                     VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -DMUT_${_mut} -GSLOTS=2)
            add_test(NAME rtl_tb_tensor_seq_mutate_${_mut_lc}
                     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe/expect_tb_failure.sh
                             $<TARGET_FILE:${_tb}> ${_scenario})
        endforeach()

        # The mutants' baseline: the same copy with NO mutation define, which is
        # behaviorally the unit. It must PASS the same scenarios -- otherwise a
        # mutation arm's failure could be copy drift rather than the defect the
        # arm exists to inject, and every expect-fail above would be vacuous.
        add_executable(tb_rtl_tensor_seq_mut_baseline
                       tb/tensor_seq/tb_tensor_seq_mutant.cpp)
        target_link_libraries(tb_rtl_tensor_seq_mut_baseline PRIVATE catch_main)
        target_include_directories(tb_rtl_tensor_seq_mut_baseline PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_seq)
        verilate(tb_rtl_tensor_seq_mut_baseline
                 SOURCES ${TENSOR_SEQ_MUT_FILES}
                 TOP_MODULE tensor_seq_mut
                 PREFIX Vtensor_seq_mut
                 VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -GSLOTS=2)
        add_test(NAME rtl_tb_tensor_seq_mutant_baseline
                 COMMAND tb_rtl_tensor_seq_mut_baseline)

        # tensor_drain: the orchestrator's drain tracker, checked against its
        # contract restated as an absolute-cycle event map (tb/tensor_drain/)
        # plus its bound SVA and the descriptor queue's own checker. Two
        # parameterizations as separate Verilated models -- the shipped
        # descriptor depth, and the header's stated bound at the shipped
        # geometry so the queue runs at its documented capacity -- crossed with
        # the rule-5 X-discipline double-run. DIM is not swept: spec 4.6.1 fixes
        # tensor_array_dim at 16 in v1 and tensor_pkg's latency constants are
        # derived from the package dimension, not from this module's parameter.
        rtl_read_filelist(TENSOR_DRAIN_FILES tensor_drain.f)
        set(DRAIN_SFX   d8 d4)
        set(DRAIN_DEPTH 8  4)
        list(LENGTH DRAIN_SFX _drain_n)
        math(EXPR _drain_last "${_drain_n} - 1")
        set(DRAIN_SVA
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_drain_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/tensor_drain_bind.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_bind.sv)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_tensor_drain_x${xmode})
            add_executable(${_tb} tb/tensor_drain/tb_tensor_drain.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_drain)
            foreach(_i RANGE ${_drain_last})
                list(GET DRAIN_SFX ${_i} _sfx)
                list(GET DRAIN_DEPTH ${_i} _depth)
                verilate(${_tb}
                         SOURCES ${TENSOR_DRAIN_FILES} ${DRAIN_SVA}
                         TOP_MODULE tensor_drain
                         PREFIX Vtensor_drain_${_sfx}
                         VERILATOR_ARGS -Wall --assert
                                        -GDESC_DEPTH=${_depth}
                                        --x-assign ${xmode} --x-initial ${xmode})
            endforeach()
            add_test(NAME rtl_tb_tensor_drain_x${xmode} COMMAND ${_tb})
        endforeach()

        # The L1 mutation gate, as for the other units: each arm builds a
        # deliberately broken copy against the SAME scenarios and requires the
        # named one to FAIL. No SVA is bound in -- the question is whether the
        # scenario catches the defect, and a bound property aborting first would
        # not answer it.
        set(TENSOR_DRAIN_MUT_FILES ${TENSOR_DRAIN_FILES})
        list(REMOVE_ITEM TENSOR_DRAIN_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/core/tensor_drain.sv)
        list(APPEND TENSOR_DRAIN_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_drain/mutants/tensor_drain_mut.sv)
        set(DRAIN_MUTATIONS WALK_OFF_BY_ONE ROW_NO_INCREMENT LAST_ON_WRONG_BEAT
                            SWEEP_12BIT MOVE_DONE_AT_C DONE_TMMA_LATE DONE_EARLY
                            PARITY_LOOKAHEAD_ONE PARITY_LOOKAHEAD_THREE
                            PARITY_FROM_FOLD NO_BYPASS WALK_NO_FREEZE)
        set(DRAIN_MUT_SCENARIOS
            "TensorDrain: a tile's accumulate walk lands one row per cycle (mutant)"
            "TensorDrain: a tile's accumulate walk lands one row per cycle (mutant)"
            "TensorDrain: a tile's accumulate walk lands one row per cycle (mutant)"
            "TensorDrain: a folded sweep never aliases onto a live row (mutant)"
            "TensorDrain: a TMEMZ drives the overwrite port on its completion cycle (mutant)"
            "TensorDrain: completions are serialized in arrival order (mutant)"
            "TensorDrain: a tile's accumulate walk lands one row per cycle (mutant)"
            "TensorDrain: a tile's accumulate walk lands one row per cycle (mutant)"
            "TensorDrain: a tile's accumulate walk lands one row per cycle (mutant)"
            "TensorDrain: the parity status is clamp-blind (mutant)"
            "TensorDrain: a zero-lead move is served off its own descriptor (mutant)"
            "TensorDrain: a frozen cycle is not a cycle (mutant)")
        list(LENGTH DRAIN_MUTATIONS _drain_mut_n)
        math(EXPR _drain_mut_last "${_drain_mut_n} - 1")
        foreach(_i RANGE ${_drain_mut_last})
            list(GET DRAIN_MUTATIONS ${_i} _mut)
            list(GET DRAIN_MUT_SCENARIOS ${_i} _scenario)
            string(TOLOWER ${_mut} _mut_lc)
            set(_tb tb_rtl_tensor_drain_mut_${_mut_lc})
            add_executable(${_tb} tb/tensor_drain/tb_tensor_drain_mutant.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_drain)
            verilate(${_tb}
                     SOURCES ${TENSOR_DRAIN_MUT_FILES}
                     TOP_MODULE tensor_drain_mut
                     PREFIX Vtensor_drain_mut
                     VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -DMUT_${_mut} -GDESC_DEPTH=8)
            add_test(NAME rtl_tb_tensor_drain_mutate_${_mut_lc}
                     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe/expect_tb_failure.sh
                             $<TARGET_FILE:${_tb}> ${_scenario})
        endforeach()

        # The mutants' baseline: the same copy with NO mutation define, which is
        # behaviorally the unit. It must PASS the same scenarios -- otherwise a
        # mutation arm's failure could be copy drift rather than the defect the
        # arm exists to inject, and every expect-fail above would be vacuous.
        add_executable(tb_rtl_tensor_drain_mut_baseline
                       tb/tensor_drain/tb_tensor_drain_mutant.cpp)
        target_link_libraries(tb_rtl_tensor_drain_mut_baseline PRIVATE catch_main)
        target_include_directories(tb_rtl_tensor_drain_mut_baseline PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_drain)
        verilate(tb_rtl_tensor_drain_mut_baseline
                 SOURCES ${TENSOR_DRAIN_MUT_FILES}
                 TOP_MODULE tensor_drain_mut
                 PREFIX Vtensor_drain_mut
                 VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -GDESC_DEPTH=8)
        add_test(NAME rtl_tb_tensor_drain_mutant_baseline
                 COMMAND tb_rtl_tensor_drain_mut_baseline)

        # smem_bank_array: the scratchpad's storage, checked against the
        # prim_ram_sdp contract carried up through the port flattening --
        # power-up zeros, the 1-cycle read and its per-cycle throughput, the
        # ren-low hold, and bank/row independence. No SVA: the module is pure
        # structure, and the wrapper's own semantics are gated by
        # tb/prim_ram_sdp/. Both X modes (rule 5); the wrapper's power-up
        # `initial` block is what makes them agree.
        rtl_read_filelist(SMEM_BANK_ARRAY_FILES smem_bank_array.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_smem_bank_array_x${xmode})
            add_executable(${_tb} tb/smem_bank_array/tb_smem_bank_array.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            verilate(${_tb}
                     SOURCES ${SMEM_BANK_ARRAY_FILES}
                     TOP_MODULE smem_bank_array
                     PREFIX Vsmem_bank_array
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_smem_bank_array_x${xmode} COMMAND ${_tb})
        endforeach()

        # butterfly_net, smem_route_detect, smem_serial_drain, smem_unit:
        # SMOKE coverage only. The scratchpad's fixed-mapping datapath is a
        # prototype pending its fit result; the full ladder (SVA, mutation
        # gates, lockstep, replay) is rebuilt against the fit-confirmed shape.
        # Both X modes throughout (rule 5).
        #
        # butterfly_net: directed vectors per mode against the routing rules in
        # its header -- XOR permutation, forced duplication, and the merge
        # steering whose stage order the winner rule depends on.
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_butterfly_net_x${xmode})
            add_executable(${_tb} tb/butterfly_net/tb_butterfly_net.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/smem_common)
            verilate(${_tb}
                     SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/common/butterfly_net.sv
                     TOP_MODULE butterfly_net
                     PREFIX Vbutterfly_net_read
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode}
                                    -GWIDTH=32 -GSTAGES=4 -GMERGE=0)
            verilate(${_tb}
                     SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/common/butterfly_net.sv
                     TOP_MODULE butterfly_net
                     PREFIX Vbutterfly_net_write
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode}
                                    -GWIDTH=42 -GSTAGES=4 -GMERGE=1
                                    -GVALID_BIT=41)
            # Both forms WITH the scratchpad's pipeline rows, so each
            # equivalence scenario has both sides of its claim in one binary.
            # The write form's rows are an INPUT rank plus one cut after
            # stage 2; the read form's is a single cut after stage 1.
            verilate(${_tb}
                     SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/common/butterfly_net.sv
                     TOP_MODULE butterfly_net
                     PREFIX Vbutterfly_net_write_p
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode}
                                    -GWIDTH=42 -GSTAGES=4 -GMERGE=1
                                    -GVALID_BIT=41 -GINPUT_REG=1 -GPIPE_MASK=4)
            verilate(${_tb}
                     SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/common/butterfly_net.sv
                     TOP_MODULE butterfly_net
                     PREFIX Vbutterfly_net_read_p
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode}
                                    -GWIDTH=32 -GSTAGES=4 -GMERGE=0
                                    -GPIPE_MASK=2)
            add_test(NAME rtl_tb_butterfly_net_x${xmode} COMMAND ${_tb})
        endforeach()

        # smem_route_detect: the verdict against the timing model's own
        # smem_fixed_mapping_fast_path(), linked in as the independent
        # statement of the predicate the two implementations share.
        rtl_read_filelist(SMEM_ROUTE_DETECT_FILES smem_route_detect.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_smem_route_detect_x${xmode})
            add_executable(${_tb} tb/smem_route_detect/tb_smem_route_detect.cpp)
            target_link_libraries(${_tb} PRIVATE gpu_sim_lib catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/smem_common)
            verilate(${_tb}
                     SOURCES ${SMEM_ROUTE_DETECT_FILES}
                     TOP_MODULE smem_route_detect
                     PREFIX Vsmem_route_detect
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_smem_route_detect_x${xmode} COMMAND ${_tb})
        endforeach()

        # smem_serial_drain: one step of the word-serial drain, with the timing
        # model's smem_distinct_word_count() linked in as the independent
        # statement of the step count an iterated drain must produce.
        rtl_read_filelist(SMEM_SERIAL_DRAIN_FILES smem_serial_drain.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_smem_serial_drain_x${xmode})
            add_executable(${_tb} tb/smem_serial_drain/tb_smem_serial_drain.cpp)
            target_link_libraries(${_tb} PRIVATE gpu_sim_lib catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/smem_common)
            verilate(${_tb}
                     SOURCES ${SMEM_SERIAL_DRAIN_FILES}
                     TOP_MODULE smem_serial_drain
                     PREFIX Vsmem_serial_drain
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_smem_serial_drain_x${xmode} COMMAND ${_tb})
        endforeach()

        # smem_unit: the composed scratchpad, smoke-checked on the schedule
        # (spec §5.7's shared_mem_bram_latency_cycles + n), the fast and slow
        # service paths, the x0 drop and the engine's write-network client
        # edge. The decoupling FIFO's own bound checker rides along; the unit's
        # own SVA returns with the ladder rebuild.
        rtl_read_filelist(SMEM_UNIT_FILES smem_unit.f)
        set(SMEM_UNIT_SVA
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_bind.sv)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_smem_unit_x${xmode})
            add_executable(${_tb} tb/smem_unit/tb_smem_unit.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/smem_common)
            verilate(${_tb}
                     SOURCES ${SMEM_UNIT_FILES} ${SMEM_UNIT_SVA}
                     TOP_MODULE smem_unit
                     PREFIX Vsmem_unit
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_smem_unit_x${xmode} COMMAND ${_tb})
        endforeach()

        # tensor_smem_cluster: the composition of the tensor cluster and the
        # real scratchpad. The suite (tb/tensor_smem_cluster/) carries ONLY
        # claims that are false of either half alone -- the read-port grant
        # excluding a SIMT load, a busy port deferring the acquisition by
        # exactly its own window, operands arriving out of real banks, and the
        # two bank ports running concurrently -- because both halves are
        # already fully gated on their own. Both X modes (rule 5).
        #
        # replay_support.cpp is compiled in rather than linked from
        # rtl_replay_support: that target is defined in a subdirectory the root
        # adds after this one, and the suite needs only its seeded operand
        # generator. The .vlt makes the three handshake-only signals of the
        # closed streamer edge readable in this build alone -- nothing under
        # rtl/core/ changes (see the file's own header).
        rtl_read_filelist(TENSOR_SMEM_CLUSTER_FILES tensor_smem_cluster.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_tensor_smem_cluster_x${xmode})
            add_executable(${_tb}
                           tb/tensor_smem_cluster/tb_tensor_smem_cluster.cpp
                           tb/replay/replay_support.cpp)
            target_link_libraries(${_tb} PRIVATE gpu_sim_lib catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/replay)
            verilate(${_tb}
                     SOURCES ${TENSOR_SMEM_CLUSTER_FILES}
                             ${CMAKE_CURRENT_SOURCE_DIR}/tb/replay/tensor_smem_cluster_probe.vlt
                     TOP_MODULE tensor_smem_cluster
                     PREFIX Vtensor_smem_cluster
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_tensor_smem_cluster_x${xmode} COMMAND ${_tb})
        endforeach()

        # mem_bus_wrapper: the bring-up smoke sweep, kept beside the directed
        # suite below as the streams-level check -- the unit has no sim
        # counterpart, so its reference is the spec 5.6.1 contract via the TB's
        # Avalon slave model (waitrequest storms, in-order returns with latency
        # and inter-beat gaps, hold-while-stalled and read/write-exclusion
        # monitors).
        rtl_read_filelist(MEM_BUS_WRAPPER_FILES mem_bus_wrapper.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_mem_bus_wrapper_x${xmode})
            add_executable(${_tb} tb/mem_bus_wrapper/tb_mem_bus_wrapper.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
            verilate(${_tb}
                     SOURCES ${MEM_BUS_WRAPPER_FILES}
                     TOP_MODULE mem_bus_wrapper
                     PREFIX Vmem_bus_wrapper
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_mem_bus_wrapper_x${xmode} COMMAND ${_tb})
        endforeach()

        # The directed L1 suite for the same unit, now that its shape is
        # settled (timing closed, P17 harvested, the D1/D2/D3 disposition
        # taken): the cycle relations the smoke sweep only checked as streams
        # -- the stall/command equality, `wr_beat_taken` as an equality with a
        # write beat's acceptance, the per-beat read presentation one cycle
        # after EACH readdatavalid with its own ascending index, the per-beat
        # byte enables a masked burst carries, and the pending queue at its
        # depth-12 boundary. Its bound SVA and the pending queue's own checker
        # ride along; both X modes (rule 5).
        set(MBW_SVA
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/mem_bus_wrapper_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/mem_bus_wrapper_bind.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_bind.sv)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_mem_bus_wrapper_directed_x${xmode})
            add_executable(${_tb}
                           tb/mem_bus_wrapper/tb_mem_bus_wrapper_directed.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_bus_wrapper)
            verilate(${_tb}
                     SOURCES ${MEM_BUS_WRAPPER_FILES} ${MBW_SVA}
                     TOP_MODULE mem_bus_wrapper
                     PREFIX Vmem_bus_wrapper
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_mem_bus_wrapper_directed_x${xmode}
                     COMMAND ${_tb})
        endforeach()

        # The L1 mutation gate, as for the tensor units: each arm builds a
        # deliberately broken copy against the SAME directed scenarios and
        # requires the named one to FAIL. No SVA is bound in -- the question is
        # whether the scenario catches the defect, and a bound property
        # aborting first would not answer it.
        set(MEM_BUS_WRAPPER_MUT_FILES ${MEM_BUS_WRAPPER_FILES})
        list(REMOVE_ITEM MEM_BUS_WRAPPER_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/core/mem_bus_wrapper.sv)
        list(APPEND MEM_BUS_WRAPPER_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_bus_wrapper/mutants/mem_bus_wrapper_mut.sv)
        # Each arm is paired with the scenario that expresses ITS OWN target
        # clause, so the CTest name says what the arm broke. Three genuinely
        # share one, and for the same structural reason: STALL_WRITE_ONLY,
        # ADDR_LIVE and WDATA_UNQUALIFIED are all invisible until something
        # moves while a command is still on the bus being refused -- a second
        # request captured on top of it, the live address input reaching the
        # bus, or the producer's beat register reaching it. That scenario is the
        # only one that holds a command under a permanent waitrequest and moves
        # things underneath it.
        set(MBW_MUTATIONS STALL_WRITE_ONLY ADDR_LIVE WDATA_UNQUALIFIED
                          BE_ALL_ONES BEAT_TAKEN_IGNORES_STALL RESP_LINE_ONLY
                          RESP_LEAD_ONE ID_AT_ISSUE)
        set(MBW_MUT_SCENARIOS
            "MemBusWrapper: a command in flight holds the engine and parks the write bus (mutant)"
            "MemBusWrapper: a command in flight holds the engine and parks the write bus (mutant)"
            "MemBusWrapper: a command in flight holds the engine and parks the write bus (mutant)"
            "MemBusWrapper: a write burst is four masked beats and no completion (mutant)"
            "MemBusWrapper: a refused write beat is held rather than lost (mutant)"
            "MemBusWrapper: each read beat is presented the cycle after it returns (mutant)"
            "MemBusWrapper: response timing counts beats rather than cycles (mutant)"
            "MemBusWrapper: twelve reads outstanding return in issue order (mutant)")
        list(LENGTH MBW_MUTATIONS _mbw_mut_n)
        math(EXPR _mbw_mut_last "${_mbw_mut_n} - 1")
        foreach(_i RANGE ${_mbw_mut_last})
            list(GET MBW_MUTATIONS ${_i} _mut)
            list(GET MBW_MUT_SCENARIOS ${_i} _scenario)
            string(TOLOWER ${_mut} _mut_lc)
            set(_tb tb_rtl_mem_bus_wrapper_mut_${_mut_lc})
            add_executable(${_tb} tb/mem_bus_wrapper/tb_mem_bus_wrapper_mutant.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_bus_wrapper)
            verilate(${_tb}
                     SOURCES ${MEM_BUS_WRAPPER_MUT_FILES}
                     TOP_MODULE mem_bus_wrapper_mut
                     PREFIX Vmem_bus_wrapper_mut
                     VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -DMUT_${_mut})
            add_test(NAME rtl_tb_mem_bus_wrapper_mutate_${_mut_lc}
                     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe/expect_tb_failure.sh
                             $<TARGET_FILE:${_tb}> ${_scenario})
        endforeach()

        # The mutants' baseline: the same copy with NO mutation define, which is
        # behaviorally the unit. It must PASS the same scenarios -- otherwise a
        # mutation arm's failure could be copy drift rather than the defect the
        # arm exists to inject, and every expect-fail above would be vacuous.
        add_executable(tb_rtl_mem_bus_wrapper_mut_baseline
                       tb/mem_bus_wrapper/tb_mem_bus_wrapper_mutant.cpp)
        target_link_libraries(tb_rtl_mem_bus_wrapper_mut_baseline
                              PRIVATE catch_main)
        target_include_directories(tb_rtl_mem_bus_wrapper_mut_baseline PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_bus_wrapper)
        verilate(tb_rtl_mem_bus_wrapper_mut_baseline
                 SOURCES ${MEM_BUS_WRAPPER_MUT_FILES}
                 TOP_MODULE mem_bus_wrapper_mut
                 PREFIX Vmem_bus_wrapper_mut
                 VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS})
        add_test(NAME rtl_tb_mem_bus_wrapper_mutant_baseline
                 COMMAND tb_rtl_mem_bus_wrapper_mut_baseline)

        # lsu_mem_if: the bring-up smoke sweep, kept beside the directed suite
        # below -- the DUT is the COMPOSED lsu_mem_cluster
        # (transport + bus wrapper), because the transport's client face only
        # means anything against a real bus: the response pairing and the
        # read-over-write arbitration are claims about what the Avalon face does
        # in response to what the client face was told, and a POSTED write is
        # only observable there at all. Shares the tb/mem_common/ Avalon slave
        # model with the wrapper's own TB.
        rtl_read_filelist(LSU_MEM_CLUSTER_FILES lsu_mem_cluster.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_lsu_mem_if_x${xmode})
            add_executable(${_tb} tb/lsu_mem_if/tb_lsu_mem_if.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
            verilate(${_tb}
                     SOURCES ${LSU_MEM_CLUSTER_FILES}
                     TOP_MODULE lsu_mem_cluster
                     PREFIX Vlsu_mem_cluster
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_lsu_mem_if_x${xmode} COMMAND ${_tb})
        endforeach()

        # The directed L1 suite for the settled transport: the claims the smoke
        # sweep only checked as streams -- twelve reads staged on consecutive
        # cycles all taken (the read slot has no backward wire), wr_req_stall as
        # the write queue's exact capacity and period at the head-hold pop
        # point, read-over-write with two contenders in ONE cycle and its
        # same-line mirror where the read-ordering screen makes the read yield,
        # no preemption of a burst in flight, the masked record's per-beat byte
        # enables at the bus, and the single-presentation fill BEATS against a
        # metadata head left standing. Both SVA checkers are bound in (the transport's and the bus
        # wrapper's) along with the fifo_reg checker their queues share; both X
        # modes (rule 5).
        set(LSU_SVA
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/lsu_mem_if_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/lsu_mem_if_bind.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/mem_bus_wrapper_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/mem_bus_wrapper_bind.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_sva.sv
            ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_bind.sv)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_lsu_mem_if_directed_x${xmode})
            add_executable(${_tb} tb/lsu_mem_if/tb_lsu_mem_if_directed.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/lsu_mem_if)
            verilate(${_tb}
                     SOURCES ${LSU_MEM_CLUSTER_FILES} ${LSU_SVA}
                     TOP_MODULE lsu_mem_cluster
                     PREFIX Vlsu_mem_cluster
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_lsu_mem_if_directed_x${xmode} COMMAND ${_tb})
        endforeach()

        # The L1 mutation gate for the transport. The DUT stays the composition
        # -- the client face is only meaningful against a real bus -- so the
        # mutant build swaps in a TB-only composition node
        # (tb/lsu_mem_if/mutants/lsu_mem_cluster_mut.sv) whose one `ifdef
        # selects the mutant transport under the REAL bus wrapper. Every mutant
        # build defines MUT_TRANSPORT; the baseline sets no mutation on top of
        # it and must pass.
        set(LSU_MUT_FILES ${LSU_MEM_CLUSTER_FILES})
        list(REMOVE_ITEM LSU_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/core/lsu_mem_cluster.sv
             ${CMAKE_CURRENT_SOURCE_DIR}/core/lsu_mem_if.sv)
        list(APPEND LSU_MUT_FILES
             ${CMAKE_CURRENT_SOURCE_DIR}/tb/lsu_mem_if/mutants/lsu_mem_if_mut.sv
             ${CMAKE_CURRENT_SOURCE_DIR}/tb/lsu_mem_if/mutants/lsu_mem_cluster_mut.sv)
        # As above, each arm names the scenario that expresses its own clause.
        # WR_PUSH_IGNORES_STALL and BEAT_STATIC share one: it is the only
        # scenario that streams many MASKED records through the queue under
        # back-pressure, which is what the admission gate and the beat source
        # respectively need in order to be observable at the far face.
        # WRITES_OVER_READS and VERDICT_SURVIVES_POP share the arbitration
        # scenario, one arm each: the different-line arm is the priority rule,
        # and the same-line arm is the only place consecutive read heads
        # disagree about a buffered write, which is what a verdict outliving its
        # own head corrupts.
        set(LSU_MUTATIONS WRITES_OVER_READS VERDICT_SURVIVES_POP
                          PREEMPT_IN_FLIGHT
                          WR_PUSH_IGNORES_STALL BEAT_STATIC META_ADDR_LIVE
                          SLOT_STAGED_LOW FILL_STICKY)
        set(LSU_MUT_SCENARIOS
            "LsuMemIf: a read staged with a write wins the command channel (mutant)"
            "LsuMemIf: a read staged with a write wins the command channel (mutant)"
            "LsuMemIf: a read never preempts a burst in flight (mutant)"
            "LsuMemIf: the write queue's capacity and each record's own beats at the bus (mutant)"
            "LsuMemIf: the write queue's capacity and each record's own beats at the bus (mutant)"
            "LsuMemIf: a mixed storm holds the completion pairing and the bus write order (mutant)"
            "LsuMemIf: twelve reads staged on consecutive cycles are all taken (mutant)"
            "LsuMemIf: fill beats are presented once while the metadata head waits (mutant)")
        list(LENGTH LSU_MUTATIONS _lsu_mut_n)
        math(EXPR _lsu_mut_last "${_lsu_mut_n} - 1")
        foreach(_i RANGE ${_lsu_mut_last})
            list(GET LSU_MUTATIONS ${_i} _mut)
            list(GET LSU_MUT_SCENARIOS ${_i} _scenario)
            string(TOLOWER ${_mut} _mut_lc)
            set(_tb tb_rtl_lsu_mem_if_mut_${_mut_lc})
            add_executable(${_tb} tb/lsu_mem_if/tb_lsu_mem_if_mutant.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/lsu_mem_if)
            verilate(${_tb}
                     SOURCES ${LSU_MUT_FILES}
                     TOP_MODULE lsu_mem_cluster_mut
                     PREFIX Vlsu_mem_cluster_mut
                     VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS}
                                    -DMUT_TRANSPORT -DMUT_${_mut})
            add_test(NAME rtl_tb_lsu_mem_if_mutate_${_mut_lc}
                     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe/expect_tb_failure.sh
                             $<TARGET_FILE:${_tb}> ${_scenario})
        endforeach()

        # The mutants' baseline: the same copies with no mutation define, which
        # is behaviorally the unit -- so a mutation arm's failure is the defect
        # it injects rather than copy drift.
        add_executable(tb_rtl_lsu_mem_if_mut_baseline
                       tb/lsu_mem_if/tb_lsu_mem_if_mutant.cpp)
        target_link_libraries(tb_rtl_lsu_mem_if_mut_baseline PRIVATE catch_main)
        target_include_directories(tb_rtl_lsu_mem_if_mut_baseline PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/lsu_mem_if)
        verilate(tb_rtl_lsu_mem_if_mut_baseline
                 SOURCES ${LSU_MUT_FILES}
                 TOP_MODULE lsu_mem_cluster_mut
                 PREFIX Vlsu_mem_cluster_mut
                 VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -DMUT_TRANSPORT)
        add_test(NAME rtl_tb_lsu_mem_if_mutant_baseline
                 COMMAND tb_rtl_lsu_mem_if_mut_baseline)

        # The composition node's own drift guard: the mutant cluster must stay
        # rtl/core/lsu_mem_cluster.sv outside its one transport selector.
        if(Python3_Interpreter_FOUND)
            add_test(NAME rtl_mutant_drift_lsu_mem_cluster
                     COMMAND ${Python3_EXECUTABLE}
                             ${CMAKE_CURRENT_SOURCE_DIR}/tb/mutant_drift_guard.py
                             --unit lsu_mem_cluster
                             --core ${CMAKE_CURRENT_SOURCE_DIR}/core/lsu_mem_cluster.sv
                             --mutant ${CMAKE_CURRENT_SOURCE_DIR}/tb/lsu_mem_if/mutants/lsu_mem_cluster_mut.sv)
        endif()

        # l1_data_array: SMOKE coverage only (rtl/CLAUDE.md's settle-first
        # test-authoring rule) -- the unit is in its exploration window pending
        # the P18 fit, so this is the mechanical smoke gate rather than a
        # directed L1 suite: a randomized sweep of all three operations
        # (gather / store / beat-sourced fill) against a self-contained C++
        # reference model that carries its own copy of the array (never the
        # DUT), plus the timing shape the module header states explicitly
        # (grant, BEATS + 3 latency, one-operation-per-BEATS throughput with
        # the regrant at the penultimate FABRIC-A beat, busy refusal, the
        # three-cycle writer -> same-row-reader turnaround with writer -> writer
        # handoffs bubble-free in either direction, and
        # the per-operation state that must ride the beat pipeline for the
        # overlapping regrant to be correct), plus the compose tap on every
        # scatter beat and the compose-only variant whose tap fires while the
        # array does not change. The adversarial
        # ladder -- SVA, mutation gates, lockstep against the sim's line-port
        # model -- is authored once the unit's shape settles. Both X modes
        # (rule 5): the storage wrapper's power-up `initial` block is what makes
        # them agree.
        # Two DUT shapes x two X modes: the shipped BEAT_LANES = 8 build and
        # the degenerate one-beat BEAT_LANES = LANES build (the sim's
        # regression anchor config), the one configuration where the SELECT
        # stage's store-pending term is load-bearing (sole guard on the
        # store's first post-grant cycle) — lint alone cannot exercise it.
        rtl_read_filelist(L1_DATA_ARRAY_FILES l1_data_array.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_l1_data_array_x${xmode})
            add_executable(${_tb} tb/l1_data_array/tb_l1_data_array.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            verilate(${_tb}
                     SOURCES ${L1_DATA_ARRAY_FILES}
                     TOP_MODULE l1_data_array
                     PREFIX Vl1_data_array
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_data_array_x${xmode} COMMAND ${_tb})

            set(_tb_ob tb_rtl_l1_data_array_one_beat_x${xmode})
            add_executable(${_tb_ob} tb/l1_data_array/tb_l1_data_array.cpp)
            target_link_libraries(${_tb_ob} PRIVATE catch_main)
            target_compile_definitions(${_tb_ob} PRIVATE L1_TB_ONE_BEAT=1)
            verilate(${_tb_ob}
                     SOURCES ${L1_DATA_ARRAY_FILES}
                     TOP_MODULE l1_data_array
                     PREFIX Vl1_data_array_ob
                     VERILATOR_ARGS -Wall -GBEAT_LANES=32
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_data_array_one_beat_x${xmode}
                     COMMAND ${_tb_ob})
        endforeach()

        # l1_tag_array: SMOKE coverage only (rtl/CLAUDE.md's settle-first
        # test-authoring rule) -- the unit is in its exploration window
        # pending the P19 fit, so this is the mechanical smoke gate rather
        # than a directed L1 suite: a randomized lookup/install sweep against
        # a self-contained C++ reference model that carries its own tag and
        # valid arrays (never the DUT), plus the schedule the module header
        # states explicitly (a verdict exactly two cycles after an accepted
        # lookup's presentation cycle, one per cycle in order, one-cycle
        # pulse) and the fill-priority refusal at EVERY cycle offset the
        # pipeline has (-1: the install is visible to the very next lookup;
        # 0: refused and retried against committed post-fill tags; +1/+2: an
        # in-flight lookup keeps its pre-install verdict), the different-set
        # concurrency the wrapper's independent ports allow, and reset
        # invalidation with the stored tags surviving. The adversarial ladder
        # -- SVA, mutation gates, lockstep against the sim's `L1Cache` tag
        # state -- is authored once the unit's shape settles. Both X modes
        # (rule 5): the storage wrapper's power-up `initial` block is what
        # makes them agree.
        rtl_read_filelist(L1_TAG_ARRAY_FILES l1_tag_array.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_tag tb_rtl_l1_tag_array_x${xmode})
            add_executable(${_tb_tag} tb/l1_tag_array/tb_l1_tag_array.cpp)
            target_link_libraries(${_tb_tag} PRIVATE catch_main)
            verilate(${_tb_tag}
                     SOURCES ${L1_TAG_ARRAY_FILES}
                     TOP_MODULE l1_tag_array
                     PREFIX Vl1_tag_array
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_tag_array_x${xmode} COMMAND ${_tb_tag})
        endforeach()

        # l1_mshr / l1_pin_file: SMOKE coverage only (rtl/CLAUDE.md's
        # settle-first test-authoring rule) -- both units are in their
        # exploration window pending the P20 fit, so these are the mechanical
        # smoke gates rather than directed L1 suites. Each is a randomized
        # command sweep against a self-contained C++ reference model that
        # carries its own copy of the state (never the DUT), plus directed
        # cases for the contracts the module headers state explicitly:
        #   l1_mshr -- the allocate / merge / chain / fill / release
        #     lifecycles, the registered-file rule at its tightest point (a
        #     slot freed this cycle is not reusable this cycle, so a miss
        #     arriving as the file becomes non-full stalls one extra cycle),
        #     the id-indexed fill capture INCLUDING a capture the controller
        #     ignores for many cycles, the copy-engine id range passing by
        #     untouched, the chain-head promotion one entry per cycle, and full
        #     occupancy with merges landing into the last slot.
        #   l1_pin_file -- the chain pin's whole lifecycle (a write-through
        #     pins nothing under write-around, so there is one pin reason and
        #     no write side at all): the N+2 publication schedule with its
        #     negative space, a query resolving against the ledger as of the
        #     START of its own cycle in both directions, back-to-back queries
        #     publishing one per cycle in order, the two query ports'
        #     independence on one cycle, a set and a clear for different sets
        #     on one cycle, the documented set-wins arbitration, and the
        #     one-cycle whole-vector reset with queries in flight.
        # The adversarial ladder -- SVA, mutation gates, lockstep against the
        # sim's MSHRFile and outstanding-write vectors -- is authored once the
        # units settle. Both X modes (rule 5): every payload register in these
        # units is no-reset state qualified by a valid bit, and the references
        # track the qualifier rather than assuming zeros.
        rtl_read_filelist(L1_MSHR_FILES l1_mshr.f)
        rtl_read_filelist(L1_PIN_FILE_FILES l1_pin_file.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_mshr tb_rtl_l1_mshr_x${xmode})
            add_executable(${_tb_mshr} tb/l1_mshr/tb_l1_mshr.cpp)
            target_link_libraries(${_tb_mshr} PRIVATE catch_main)
            verilate(${_tb_mshr}
                     SOURCES ${L1_MSHR_FILES}
                     TOP_MODULE l1_mshr
                     PREFIX Vl1_mshr
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_mshr_x${xmode} COMMAND ${_tb_mshr})

            set(_tb_pin tb_rtl_l1_pin_file_x${xmode})
            add_executable(${_tb_pin} tb/l1_pin_file/tb_l1_pin_file.cpp)
            target_link_libraries(${_tb_pin} PRIVATE catch_main)
            verilate(${_tb_pin}
                     SOURCES ${L1_PIN_FILE_FILES}
                     TOP_MODULE l1_pin_file
                     PREFIX Vl1_pin_file
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_pin_file_x${xmode} COMMAND ${_tb_pin})
        endforeach()

        # l1_fill_skid: SMOKE coverage only (rtl/CLAUDE.md's settle-first
        # test-authoring rule) -- the whole L1 fill path is in its exploration
        # window and the unit has not seen its fit probe, so this is the
        # mechanical smoke gate rather than a directed L1 suite. The reference
        # is a plain C++ deque with the 5.3.4 id screen applied at push (never
        # the DUT), checked against the head on EVERY cycle of every scenario:
        # the 5.3.4 range screen dropping copy-engine ids rather than delaying
        # them (interleaved with in-range beats, every out-of-range id) and the
        # narrowed MSHR index the screen buys; the show-ahead latency claim the
        # fill-path accounting rests on (a push onto an empty queue is the head
        # at N+1 and provably NOT at N -- the head is registered, not
        # combinational); `fifo_ram`'s pop-to-next-head promise as back-to-back
        # pops with no bubble, which is what lets the data array pop one beat
        # per cycle across an install run, plus the push-every-cycle /
        # pop-every-cycle steady state; the occupancy-1 edges (the last pop
        # clearing the head, and a simultaneous push+pop presenting the new
        # entry); a DEPTH-deep fill and drain in exact push order at the
        # structural ceiling NUM_MSHRS x LINE_BEATS; interleaved lines draining
        # in arrival order rather than grouped by id (5.6.1); the 5.3.3
        # head-of-line parking case; reset, including beats presented under
        # reset landing nowhere; and a randomized sweep with coverage floors.
        # The adversarial ladder -- SVA (the depth ceiling, no-loss/no-dup,
        # the in-order property), mutation arms, and L2/L3, which additionally
        # need a cache controller and a boundary capture at this edge -- is
        # authored once the unit settles. Both X modes (rule 5): the storage
        # wrapper's power-up `initial` block is what makes them agree.
        rtl_read_filelist(L1_FILL_SKID_FILES l1_fill_skid.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_skid tb_rtl_l1_fill_skid_x${xmode})
            add_executable(${_tb_skid} tb/l1_fill_skid/tb_l1_fill_skid.cpp)
            target_link_libraries(${_tb_skid} PRIVATE catch_main)
            verilate(${_tb_skid}
                     SOURCES ${L1_FILL_SKID_FILES}
                     TOP_MODULE l1_fill_skid
                     PREFIX Vl1_fill_skid
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_fill_skid_x${xmode} COMMAND ${_tb_skid})
        endforeach()

        # lsu_l1: SMOKE coverage only (rtl/CLAUDE.md's settle-first
        # test-authoring rule) -- the controller has not seen a fit and its
        # microarchitecture is the shape most likely to move on a timing round,
        # so this is the mechanical per-new-module gate rather than a directed
        # L1 suite. The DUT is the controller STANDALONE: it instantiates
        # nothing, so the TB stands in for all six sibling faces with stub
        # models that honor each sibling's PUBLISHED cycle contract (the tag
        # array's and pin file's N+2 verdicts, the MSHR's entry read at +1 and
        # its one-cycle candidate lag, the data array's out_valid at
        # G+BEATS+3 and its compose tap, the skid's head, the transport's
        # response metadata and write slot). What that buys is the ability to
        # drive each of spec 5.3's six flows in isolation and pin the
        # controller's own end-to-end timelines as EQUALITIES -- the header
        # states them as exact cycle counts, so a scheduling regression that
        # merely delays a flow would otherwise pass. Also covered: the two
        # bounce outcomes (LINE_PINNED / TAG_STALE) re-presenting against the
        # three wait-in-place stalls holding, and the 5.3.3 memoryless rule
        # that no command survives a cleared slot. SVA, mutation arms and
        # L2/L3 wait on the settled shape and on a coalescer-face capture.
        # Both X modes (rule 5).
        rtl_read_filelist(LSU_L1_FILES lsu_l1.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_l1c tb_rtl_lsu_l1_x${xmode})
            add_executable(${_tb_l1c} tb/lsu_l1/tb_lsu_l1.cpp)
            target_link_libraries(${_tb_l1c} PRIVATE catch_main)
            verilate(${_tb_l1c}
                     SOURCES ${LSU_L1_FILES}
                     TOP_MODULE lsu_l1
                     PREFIX Vlsu_l1
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_lsu_l1_x${xmode} COMMAND ${_tb_l1c})
        endforeach()

        # l1_cluster: SMOKE coverage only, and the FIRST rung at which data
        # correctness end to end is even checkable -- this is the whole cache
        # in one simulation, real units throughout, against the shared
        # tb/mem_common/ Avalon slave model. The reference is a flat byte-array
        # memory the TB keeps itself: every load must return what the reference
        # holds and every write burst must land on it, so a fill that installs
        # the wrong quarter, a store that composes into the wrong row or a
        # drain that replays the wrong metadata shows up as DATA, not as a
        # cycle count. Kept smoke-sized on purpose (the directed suite comes at
        # settle): one pass per spec 5.3 flow plus a small randomized mixed
        # sweep over an address pool sized to force set conflicts. Both X
        # modes (rule 5).
        rtl_read_filelist(L1_CLUSTER_FILES l1_cluster.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_clu tb_rtl_l1_cluster_x${xmode})
            add_executable(${_tb_clu} tb/l1_cluster/tb_l1_cluster.cpp)
            target_link_libraries(${_tb_clu} PRIVATE catch_main)
            target_include_directories(${_tb_clu} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
            verilate(${_tb_clu}
                     SOURCES ${L1_CLUSTER_FILES}
                     TOP_MODULE l1_cluster
                     PREFIX Vl1_cluster
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_cluster_x${xmode} COMMAND ${_tb_clu})
        endforeach()

    endif()
endif()
