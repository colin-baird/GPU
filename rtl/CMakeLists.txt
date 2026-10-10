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
    add_rtl_unit(NAME prim_ram_mlab TOP prim_ram_mlab FLIST prim_ram_mlab.f)
    # A wide-shallow consumer shape takes the same elaboration path but is the
    # geometry the wrapper exists for, so it must stay lint-clean at a width
    # above either shipped consumer's (1,299-bit metadata banks, 1,152-bit
    # write-queue ring).
    add_rtl_unit(NAME prim_ram_mlab_wide TOP prim_ram_mlab FLIST prim_ram_mlab.f
                 VFLAGS -GWIDTH=1300 -GDEPTH=4)
    add_rtl_unit(NAME pipe_delay TOP pipe_delay FLIST pipe_delay.f)
    add_rtl_unit(NAME fifo_reg TOP fifo_reg FLIST fifo_reg.f)
    add_rtl_unit(NAME fifo_ram TOP fifo_ram FLIST fifo_ram.f)
    add_rtl_unit(NAME fifo_mlab TOP fifo_mlab FLIST fifo_mlab.f)
    # The widest wide-shallow shape (the full 32-row MLAB bank, ~1 Kb
    # records) — a distinct elaboration point for the pointer/capture widths.
    # No current instantiation; the sibling stays gated for its next consumer.
    add_rtl_unit(NAME fifo_mlab_wide TOP fifo_mlab FLIST fifo_mlab.f
                 VFLAGS -GWIDTH=1064 -GDEPTH=32)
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
    # The one-beat degenerate form (BEAT_LANES = LANES) is a sim regression
    # anchor config and takes a different elaboration path -- a single-entry
    # phase one-hot and zero-width replications in its one-hot constants -- so
    # it must stay lint-clean on its own. It cannot satisfy the banked walk's
    # quarter-shape guard, so it is an unconditional-port shape by construction.
    add_rtl_unit(NAME l1_data_array_one_beat TOP l1_data_array
                 FLIST l1_data_array.f VFLAGS -GBEAT_LANES=32 -GBANKED=0)
    # The unconditional whole-line port at the DEFAULT geometry: the sim's
    # `l1_banked_line_port = false` anchor and the A/B baseline the banked walk
    # is measured against. It folds the presence matrix to the identity and
    # widens both datapath cones back to the whole line, so it is a distinct
    # elaboration path from every other variant here.
    add_rtl_unit(NAME l1_data_array_unbanked TOP l1_data_array
                 FLIST l1_data_array.f VFLAGS -GBANKED=0)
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
    add_rtl_unit(NAME synth_probe_ram_mlab TOP synth_probe_ram_mlab
                 FLIST synth_probe_ram_mlab.f)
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
    add_rtl_unit(NAME synth_probe_lsu_agen_fifo TOP synth_probe_lsu_agen_fifo
                 FLIST synth_probe_lsu_agen_fifo.f)
    add_rtl_unit(NAME synth_probe_lsu_coalescer TOP synth_probe_lsu_coalescer
                 FLIST synth_probe_lsu_coalescer.f)
    add_rtl_unit(NAME synth_probe_lsu_gather_file
                 TOP synth_probe_lsu_gather_file
                 FLIST synth_probe_lsu_gather_file.f)
    add_rtl_unit(NAME synth_probe_lsu_cluster TOP synth_probe_lsu_cluster
                 FLIST synth_probe_lsu_cluster.f)
    # Also the HDL of a Platform Designer component (P29's Avalon attach
    # probe), so it must stay lint-clean on its own before qsys ever sees it.
    add_rtl_unit(NAME synth_probe_avalon_attach TOP synth_probe_avalon_attach
                 FLIST synth_probe_avalon_attach.f)

    # --- LSU front end (spec 5.2.1): lsu_gather_file L0 gates ---
    add_rtl_unit(NAME lsu_gather_file TOP lsu_gather_file
                 FLIST lsu_gather_file.f)
    # A narrower file moves the round-robin pick width, the one-hot encode, the
    # tag's field placement and the value RAM's address width together, so that
    # elaboration path must stay lint-clean on its own. NUM_WARPS and WARP_W
    # move together -- the unit's elaboration guard requires WARP_W to be
    # exactly log2(NUM_WARPS) -- and ENTRIES moves independently of both.
    add_rtl_unit(NAME lsu_gather_file_four TOP lsu_gather_file
                 FLIST lsu_gather_file.f
                 VFLAGS -GNUM_WARPS=4 -GWARP_W=2 -GENTRIES=2)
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
                              mem_bus_wrapper lsu_mem_if mem_port_splitter)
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

        # prim_mult33_s_p3: corner + randomized pipelined sweep + en-gating
        # freeze (wrapper artifact 1 vs artifact 4).
        add_executable(tb_rtl_prim_mult33_s_p3
                       tb/prim_mult33_s_p3/tb_prim_mult33_s_p3.cpp)
        target_link_libraries(tb_rtl_prim_mult33_s_p3 PRIVATE catch_main)
        verilate(tb_rtl_prim_mult33_s_p3
                 SOURCES prim/prim_mult33_s_p3.sv
                 TOP_MODULE prim_mult33_s_p3
                 PREFIX Vprim_mult33_s_p3
                 VERILATOR_ARGS -Wall)
        add_test(NAME rtl_tb_prim_mult33_s_p3
                 COMMAND tb_rtl_prim_mult33_s_p3)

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

        # prim_ram_mlab: model-vs-documented-MLAB-semantics TB, built twice for
        # the rule-5 X-discipline double-run. There is no OUTPUT_REG axis --
        # this wrapper has no output register, which is the point of it -- so
        # the only cross is the X modes, and the wrapper's power-up `initial`
        # block is what makes them agree.
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_prim_ram_mlab_x${xmode})
            add_executable(${_tb} tb/prim_ram_mlab/tb_prim_ram_mlab.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            verilate(${_tb}
                     SOURCES prim/prim_ram_mlab.sv
                     TOP_MODULE prim_ram_mlab
                     PREFIX Vprim_ram_mlab
                     VERILATOR_ARGS -Wall -GWIDTH=32 -GDEPTH=8
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_prim_ram_mlab_x${xmode} COMMAND ${_tb})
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

        # fifo_mlab: the MLAB-ring sibling, same shared scenario suite + bound
        # SVA, at its own four parameterizations (DEPTH constrained to a power
        # of two of at most 32 — 4, 8, 16, and the full-bank 32), crossed
        # with the rule-5 X-discipline double-run.
        set(FIFO_MLAB_SFX   d4w32 d8w20 d16w48 d32w48)
        set(FIFO_MLAB_DEPTH 4     8     16     32)
        set(FIFO_MLAB_WIDTH 32    20    48     48)
        list(LENGTH FIFO_MLAB_SFX _fifo_mlab_n)
        math(EXPR _fifo_mlab_last "${_fifo_mlab_n} - 1")
        rtl_read_filelist(FIFO_MLAB_FILES fifo_mlab.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_fifo_mlab_x${xmode})
            add_executable(${_tb} tb/fifo_mlab/tb_fifo_mlab.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                                       ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common)
            set(_srcs ${FIFO_MLAB_FILES}
                 ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_mlab_sva.sv
                 ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_mlab_bind.sv)
            foreach(_i RANGE ${_fifo_mlab_last})
                list(GET FIFO_MLAB_SFX ${_i} _sfx)
                list(GET FIFO_MLAB_DEPTH ${_i} _depth)
                list(GET FIFO_MLAB_WIDTH ${_i} _width)
                verilate(${_tb}
                         SOURCES ${_srcs}
                         TOP_MODULE fifo_mlab
                         PREFIX Vfifo_mlab_${_sfx}
                         VERILATOR_ARGS -Wall --assert
                                        -GWIDTH=${_width} -GDEPTH=${_depth}
                                        --x-assign ${xmode} --x-initial ${xmode})
            endforeach()
            add_test(NAME rtl_tb_fifo_mlab_x${xmode} COMMAND ${_tb})
        endforeach()

        # fifo_ram vs fifo_reg vs fifo_mlab: the port-compatibility claim all
        # three headers make, checked by driving one stimulus into each and
        # comparing every output every cycle.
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
            verilate(${_tb}
                     SOURCES ${FIFO_MLAB_FILES}
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_mlab_sva.sv
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_mlab_bind.sv
                     TOP_MODULE fifo_mlab
                     PREFIX Vfifo_mlab_eq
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
            # tb/replay is the shared TB-support include root; this suite needs
            # only stall_pin.h from it (the array's freeze pin is a vector).
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/replay)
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
            # tb/replay is the shared TB-support include root; this suite needs
            # only stall_pin.h from it (the unit's freeze pin is a replica pair).
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/replay)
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
            # tb/replay is the shared TB-support include root; this suite
            # needs only stall_pin.h from it (the unit's freeze pin is a
            # replica vector).
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fifo_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_stage
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/replay)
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
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_stage
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/replay)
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
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_stage
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/replay)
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
                            PARITY_LOOKAHEAD_TWO PARITY_LOOKAHEAD_FOUR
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
        # (grant, N + 3 latency, one-operation-per-its-own-N throughput with
        # the regrant at the penultimate FABRIC-A beat, busy refusal, the
        # three-cycle writer -> same-row-reader turnaround with writer -> writer
        # handoffs bubble-free in either direction, and
        # the per-operation state that must ride the beat pipeline for the
        # overlapping regrant to be correct), plus the compose tap on every
        # scatter beat -- its enables confined to the beat's served quarter,
        # an empty phase's beat tapping with none of them set, and its run
        # delimited by tap_last rather than by a count -- and the
        # compose-only variant whose tap fires while the
        # array does not change. Named walk cases cover the four-beat floor
        # (single-lane and packed alike), a seven-beat mixed operation, the
        # sixteen-beat ceiling, mixed-length back-to-back regrants, and a
        # same-row turnaround behind an eight-beat writer. The adversarial
        # ladder -- SVA, mutation gates, lockstep against the sim's line-port
        # model -- is authored once the unit's shape settles. Both X modes
        # (rule 5): the storage wrapper's power-up `initial` block is what makes
        # them agree.
        # Three DUT shapes x two X modes, one TB source driving all of them
        # off a walk enumerator that mirrors §5.3's fixed phased walk:
        #   - the shipped BEAT_LANES = 8 BANKED build, where an operation's
        #     occupancy N = SUM_p max(1, quarters phase p touches) is a
        #     property of its own lanes and every schedule pin is a derivation
        #     off it;
        #   - the degenerate one-beat BEAT_LANES = LANES build (a sim
        #     regression anchor config), the one configuration where the SELECT
        #     stage's store-pending term is load-bearing (sole guard on the
        #     store's first post-grant cycle) — lint alone cannot exercise it.
        #     The one-beat shape cannot satisfy the banked walk's quarter-shape
        #     guard, so it elaborates the unconditional port;
        #   - the DEFAULT geometry at BANKED = 0, the unconditional
        #     one-beat-per-phase port and the other sim regression anchor. It
        #     is the SCHEDULE ANCHOR: every scenario in the file, the
        #     randomized sweeps included, must run there at exactly N = BEATS,
        #     so a walk that leaked into the unbanked datapath, or a schedule
        #     pin that stopped being load-bearing, shows up as a hard failure
        #     rather than as an unexercised path.
        rtl_read_filelist(L1_DATA_ARRAY_FILES l1_data_array.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb tb_rtl_l1_data_array_x${xmode})
            add_executable(${_tb} tb/l1_data_array/tb_l1_data_array.cpp)
            target_link_libraries(${_tb} PRIVATE catch_main)
            target_include_directories(${_tb} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/l1_common)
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
            target_include_directories(${_tb_ob} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/l1_common)
            verilate(${_tb_ob}
                     SOURCES ${L1_DATA_ARRAY_FILES}
                     TOP_MODULE l1_data_array
                     PREFIX Vl1_data_array_ob
                     VERILATOR_ARGS -Wall -GBEAT_LANES=32 -GBANKED=0
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_data_array_one_beat_x${xmode}
                     COMMAND ${_tb_ob})

            set(_tb_ub tb_rtl_l1_data_array_unbanked_x${xmode})
            add_executable(${_tb_ub} tb/l1_data_array/tb_l1_data_array.cpp)
            target_link_libraries(${_tb_ub} PRIVATE catch_main)
            target_compile_definitions(${_tb_ub} PRIVATE L1_TB_UNBANKED=1)
            target_include_directories(${_tb_ub} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/l1_common)
            verilate(${_tb_ub}
                     SOURCES ${L1_DATA_ARRAY_FILES}
                     TOP_MODULE l1_data_array
                     PREFIX Vl1_data_array_ub
                     VERILATOR_ARGS -Wall -GBANKED=0
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_data_array_unbanked_x${xmode}
                     COMMAND ${_tb_ub})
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
            target_include_directories(${_tb_l1c} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/l1_common)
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
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/l1_common)
            verilate(${_tb_clu}
                     SOURCES ${L1_CLUSTER_FILES}
                     TOP_MODULE l1_cluster
                     PREFIX Vl1_cluster
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_l1_cluster_x${xmode} COMMAND ${_tb_clu})
        endforeach()

        # --- LSU front end (spec 5.2.1): lsu_gather_file TB ---
        # lsu_gather_file: SMOKE coverage only (rtl/CLAUDE.md's settle-first
        # test-authoring rule) -- the LSU front end is in its exploration
        # window, the unit has not seen its fit probe, and its writeback face
        # is provisional (the 4.7 arbiter does not exist in RTL), so this is
        # the mechanical smoke gate rather than a directed L1 suite. The DUT is
        # standalone, so the TB stands in for BOTH absent neighbours -- the
        # coalescer at the claim face and the writeback arbiter at the request
        # face. The reference is a full cycle-accurate mirror written from
        # spec 5.2.1, the module header, and `prim_ram_sdp_be`'s artifact 4:
        # it models the per-buffer control state, the value RAM, the wrapper's
        # TWO READ-PATH REGISTERS (which is what makes the two-cycle latency
        # and the rdata-holds-while-ren-low clause checkable rather than
        # assumed), and the presentation sequencer -- never the DUT. Every
        # output is compared against it on every cycle of every scenario.
        # Covered: the fully-coalesced single-fill load with the
        # completion -> request latency pinned as an EQUALITY at +2 (the
        # registered divergence from the timing model, so a DUT that got there
        # faster or slower fails); slot accumulation across scrambled partial
        # fills with no early retirement; divergent expected masks including
        # single-lane and both-ends masks (2.6 -- completion is the latched
        # active mask, not 32); several warps assembling under interleaved
        # fills, checked for cross-row leakage; round-robin fairness proving
        # the pointer advances past the winner rather than picking the lowest
        # index; the 5.2.1 x0 DROP, pinned by ORDERING via a drop landing on
        # the same cycle as another buffer's accept (the only arrangement in
        # which a drop-advance is visible at all from the ports -- see the TB
        # header; the accept-yields form needs SVA on the pointer register and
        # is owed at settle) and by a whole-file run of x0 loads releasing one
        # cycle after completion without ever presenting;
        # a request held for tens of cycles with fills into other rows landing
        # underneath it, proving the value RAM's output register holds; the
        # accept-cycle race (a completion landing the same cycle another is
        # accepted is neither lost nor double-presented); re-claim on the first
        # cycle the busy bit clears; the mixed-address read-during-write
        # (a fill into one row on the exact cycle another row is read -- the
        # same-address case is unreachable by contract and is not driven); and
        # reset, including a reset over an in-flight load. Plus a randomized
        # sweep with coverage floors on the drop path, contended selection,
        # the accept race and the all-buffers-busy structural-hazard state.
        # The adversarial ladder -- SVA (no-loss/no-dup at the request face,
        # the mask-containment premise the equality completion rests on, the
        # pointer-advance property), mutation arms, and L2/L3, which
        # additionally need the coalescer and a boundary capture at this edge
        # -- is authored once the unit settles. Both X modes (rule 5): the
        # storage wrapper's power-up `initial` block is what makes them agree.
        rtl_read_filelist(LSU_GATHER_FILE_FILES lsu_gather_file.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_gath tb_rtl_lsu_gather_file_x${xmode})
            add_executable(${_tb_gath} tb/lsu_gather_file/tb_lsu_gather_file.cpp)
            target_link_libraries(${_tb_gath} PRIVATE catch_main)
            verilate(${_tb_gath}
                     SOURCES ${LSU_GATHER_FILE_FILES}
                     TOP_MODULE lsu_gather_file
                     PREFIX Vlsu_gather_file
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_lsu_gather_file_x${xmode} COMMAND ${_tb_gath})
        endforeach()

    endif()
endif()

# --- LSU front end (spec 5.1): lsu_agen / lsu_addr_fifo ---------------------
# Appended as its own top-level section rather than folded into the blocks
# above so parallel unit campaigns merge without touching each other's lines.
# VERILATOR_BIN / verilator_FOUND are directory-scope results of the
# find_program / find_package calls at the top of this file.
if(BUILD_TESTS)
    add_rtl_unit(NAME lsu_agen TOP lsu_agen FLIST lsu_agen.f)
    # A wider lane<->beat halves the walk, which changes the beat one-hot's
    # width, the operand-slice mux and the occupancy the producer spaces to, so
    # that elaboration path must stay lint-clean on its own.
    add_rtl_unit(NAME lsu_agen_wide_beat TOP lsu_agen FLIST lsu_agen.f
                 VFLAGS -GBEAT_LANES=16)
    add_rtl_unit(NAME lsu_addr_fifo TOP lsu_addr_fifo FLIST lsu_addr_fifo.f)
    # The beat queue's depth is ENTRIES x BEATS, so both knobs move the backing
    # RAM's geometry and each takes its own elaboration path.
    add_rtl_unit(NAME lsu_addr_fifo_wide_beat TOP lsu_addr_fifo
                 FLIST lsu_addr_fifo.f VFLAGS -GBEAT_LANES=16)
    add_rtl_unit(NAME lsu_addr_fifo_deep TOP lsu_addr_fifo FLIST lsu_addr_fifo.f
                 VFLAGS -GENTRIES=8)

    if(VERILATOR_BIN AND verilator_FOUND)
        rtl_read_filelist(LSU_AGEN_FILES lsu_agen.f)
        rtl_read_filelist(LSU_ADDR_FIFO_FILES lsu_addr_fifo.f)

        # lsu_agen: SMOKE coverage only (rtl/CLAUDE.md's settle-first
        # test-authoring rule) -- the LSU front end is in its exploration window
        # and neither unit has seen its fit probe, so this is the mechanical
        # smoke gate rather than a directed L1 suite. The reference is a
        # SCHEDULE written from the module header and spec 5.1 (accept on the
        # first free cycle, beats at A+1..A+BEATS, meta with the final beat,
        # busy_q across P+1..A+BEATS-1) plus the record arithmetic, checked on
        # every cycle of every scenario: the walk's cycle-exact shape and the
        # meta sharing the FINAL beat's cycle (the consumer's unload invariant);
        # negative and wrapping immediates; the store half passed through for
        # loads as well as stores; is_shared routing with the two faces gating
        # INDEPENDENTLY; the entry gate deferring a walk without pushing and
        # starting on a single free cycle; the BEATS-cycle back-to-back cadence
        # with no bubble; reset; and a randomized sweep under randomized
        # gating. The driver POISONS every op_* field on any cycle the unit is
        # neither presented to nor busy, so a unit that latched the operation or
        # read a lane late fails on the record. SVA, mutation arms and L2/L3
        # (which need a dispatch-face capture) are authored once the unit
        # settles. Both X modes (rule 5).
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_agen tb_rtl_lsu_agen_x${xmode})
            add_executable(${_tb_agen} tb/lsu_agen/tb_lsu_agen.cpp)
            target_link_libraries(${_tb_agen} PRIVATE catch_main)
            verilate(${_tb_agen}
                     SOURCES ${LSU_AGEN_FILES}
                     TOP_MODULE lsu_agen
                     PREFIX Vlsu_agen
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_lsu_agen_x${xmode} COMMAND ${_tb_agen})
        endforeach()

        # lsu_addr_fifo: SMOKE coverage only, same window. The generic queue
        # contract is NOT restated here -- fifo_ram and fifo_reg are proven
        # directly by tb/fifo_ram/ and tb/fifo_reg/ against the shared
        # tb/fifo_common/ scenarios -- so what this covers is what the unit adds
        # on top of the two queues: the META-LAST invariant (a visible meta head
        # implies its BEATS beats are queued, unloaded unconditionally as the
        # coalescer will), the meta NOT appearing before its entry's last beat,
        # the field unpacking against lsu_agen's packing table, and the entry
        # accounting -- which counts from an entry's FIRST beat push so a
        # producer that accepts on the cycle its previous meta lands cannot
        # overrun the queue. The TB additionally verilates lsu_agen and wires
        # the PAIR together in the harness (every crossing signal is registered
        # on both sides, so a per-cycle flop-to-flop copy is the wire): that
        # section is where the accounting is really tested, since the AGEN's
        # steady state IS the off-by-one case. Both X modes (rule 5).
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_afifo tb_rtl_lsu_addr_fifo_x${xmode})
            add_executable(${_tb_afifo} tb/lsu_addr_fifo/tb_lsu_addr_fifo.cpp)
            target_link_libraries(${_tb_afifo} PRIVATE catch_main)
            verilate(${_tb_afifo}
                     SOURCES ${LSU_ADDR_FIFO_FILES}
                     TOP_MODULE lsu_addr_fifo
                     PREFIX Vlsu_addr_fifo
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            verilate(${_tb_afifo}
                     SOURCES ${LSU_AGEN_FILES}
                     TOP_MODULE lsu_agen
                     PREFIX Vlsu_agen
                     VERILATOR_ARGS -Wall
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_lsu_addr_fifo_x${xmode} COMMAND ${_tb_afifo})
        endforeach()
    endif()
endif()

# --- LSU front end (spec 5.2): lsu_coalescer ------------------------------
# Registered as one self-contained appended block (L0 gates + the TB in both X
# modes) so parallel unit work merges without touching a shared list.
if(BUILD_TESTS)
    add_rtl_unit(NAME lsu_coalescer TOP lsu_coalescer FLIST lsu_coalescer.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # lsu_coalescer: SMOKE coverage only (rtl/CLAUDE.md's settle-first
    # test-authoring rule) -- the unit has not seen its fit probe and the
    # election cone is the shape most likely to move on a timing round, so
    # this is the mechanical per-new-module gate rather than a directed L1
    # suite. The DUT is standalone, so the TB stands in for both neighbors:
    # an address-FIFO model with two show-ahead heads (and the four-beats-
    # to-the-meta step invariant checked on the consumer side), and an L1
    # client-face stub built from lsu_l1's header -- acceptance at
    # `cmd_valid_q && !cmd_stall`, a randomized 2-10 cycle attempt window, a
    # randomized idle refusal standing in for the tag array's own
    # `tg_cmd_stall`, and scripted retry injection on the outcome pulse --
    # plus a scripted gather busy vector. The reference is 5.2's leader
    # election written longhand, never the DUT, and the expectation advances
    # ONLY on a non-retry outcome, which is the residual-advance rule as a
    # test. The scoreboard is TWO-SLOT and FIFO-ordered: a queue of at most
    # two in-flight entries whose FRONT (the senior) owns every cache-face
    # check and whose BACK (the filling slot) owns the 5.2.1 claim check,
    # with the legal-pull condition checked on each entry's first beat pop
    # as the start gate itself -- at most two in flight, no OCCUPIED slot
    # holding the pulled warp (a slot freeing on the gate's cycle is not
    # occupied), and no load pulled under its own gather busy bit. Covered:
    # fully coalesced (one request), fully scattered (32), strided partial
    # groups that defeat lane-index grouping, divergent masks whose inactive
    # lanes carry off-line stale addresses, the fully-inactive entry that
    # claims nothing and requests nothing, retry re-presentation, pre-
    # acceptance refusal holds, the duplicate-acceptance corner at the
    # tightest attempt window, the 5.2.1 claim gate (stall while busy, store
    # exemption, x0 still claims), blocking per warp, the warp-constant wide
    # pins across a warp's requests, reset, and the two-slot schedule --
    # distinct-warp accept-to-accept cadence 6, same-warp serialization at
    # 12 with no overlap, a retry taken while the junior is mid-unload or
    # parked, a parked junior held behind a multi-group senior, and the
    # claim/tag field split on a single cycle.
    # SVA, mutation arms and L2/L3 wait on the settled shape and on a
    # boundary capture at this edge. Both X modes (rule 5).
    rtl_read_filelist(LSU_COALESCER_FILES lsu_coalescer.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_coal tb_rtl_lsu_coalescer_x${xmode})
        add_executable(${_tb_coal} tb/lsu_coalescer/tb_lsu_coalescer.cpp)
        target_link_libraries(${_tb_coal} PRIVATE catch_main)
        verilate(${_tb_coal}
                 SOURCES ${LSU_COALESCER_FILES}
                 TOP_MODULE lsu_coalescer
                 PREFIX Vlsu_coalescer
                 VERILATOR_ARGS -Wall
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_lsu_coalescer_x${xmode} COMMAND ${_tb_coal})
    endforeach()
endif()

# --- LSU cluster (spec 5.1-5.3 composed): lsu_cluster ----------------------
# Registered as one self-contained appended block (L0 gates + the TB in both X
# modes) so parallel unit work merges without touching a shared list.
if(BUILD_TESTS)
    add_rtl_unit(NAME lsu_cluster TOP lsu_cluster FLIST lsu_cluster.f)
    # A four-warp file at composed scope moves the gather RAM's row count, the
    # coalescer's busy-vector index and the AGEN meta record's warp field
    # together, so the whole node's elaboration path must stay clean too.
    # NUM_WARPS and WARP_W move together -- the node's guard requires WARP_W to
    # be exactly log2(NUM_WARPS).
    add_rtl_unit(NAME lsu_cluster_four_warp TOP lsu_cluster FLIST lsu_cluster.f
                 VFLAGS -GNUM_WARPS=4 -GWARP_W=2)
    # A deeper decoupling FIFO widens the entry counter and the beat queue's
    # backing RAM, which is the one 5.1 knob this node leaves free.
    add_rtl_unit(NAME lsu_cluster_deep_fifo TOP lsu_cluster FLIST lsu_cluster.f
                 VFLAGS -GFIFO_ENTRIES=8)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # lsu_cluster: the END-TO-END composed smoke gate, and the first rung at
    # which data correctness across the whole global-memory datapath is
    # checkable at all -- a warp's operand vectors in at the dispatch face,
    # Avalon beats at the bus face, a 32-lane writeback packet back, real units
    # throughout, against the shared tb/mem_common/ Avalon slave model. The
    # reference is an ARCHITECTURAL machine written from spec 5.1 / 5.2 /
    # 5.2.1 / 5.3: per-lane base+imm, leader-elected line grouping longhand,
    # per-byte highest-lane store priority, sized/sign-extended load
    # extraction, all against a flat byte array -- never the DUT. Every
    # writeback packet is compared on every cycle it stands, every write burst
    # byte for byte under its own enables, and every scenario ends on
    # quiescence plus whole-image equality between the architectural and the
    # physical memory.
    #
    # Covered: coalesced load/store round trips on both the miss and the hit
    # path; fully scattered (32-request) loads and stores and partially grouped
    # warps at 4/8/16 groups; divergent masks including the fully inactive
    # operation (no request, no claim -- proved by a follow-on same-warp load
    # that would deadlock on a leaked claim) and single-lane masks with
    # inactive lanes carrying out-of-window addresses; LB/LBU/LH/LHU/LW and
    # SB/SH merges; same-byte lane collisions across line-port beats and
    # same-word different-byte lanes; the 5.2.1 x0 drop interleaved with real
    # releases; same-warp back-to-back loads serializing at the gather buffer
    # with the FIFO occupancy visible; same-line load/store interleavings in
    # program order; all eight warps assembling out of order under a delayed
    # writeback arbiter; the 5.1 entry gate reached at depth with the walk
    # deferred and nothing lost; the 2.4 shared-memory fork leaving by its own
    # face only; and a 400-operation randomized soak under a storming bus
    # (waitrequest, inter-beat gaps, latency jitter) with coverage floors.
    #
    # Four END-TO-END latencies are pinned as EQUALITIES (the realignment
    # table's candidate rows): accept -> first external fetch, accept ->
    # writeback for a hit and for a cold miss, and accept -> the store's write
    # burst. The gather file's own +3 (the 5.2.1 registered divergence:
    # completion -> writeback request) is pinned in tb/lsu_gather_file/ where
    # it is observable in isolation.
    #
    # SVA, mutation arms and the L2/L3 collateral wait on the settled shape and
    # on boundary captures at the dispatch and coalescer edges. Both X modes
    # (rule 5).
    rtl_read_filelist(LSU_CLUSTER_FILES lsu_cluster.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_lsuc tb_rtl_lsu_cluster_x${xmode})
        add_executable(${_tb_lsuc} tb/lsu_cluster/tb_lsu_cluster.cpp)
        target_link_libraries(${_tb_lsuc} PRIVATE catch_main)
        target_include_directories(${_tb_lsuc} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
        verilate(${_tb_lsuc}
                 SOURCES ${LSU_CLUSTER_FILES}
                 TOP_MODULE lsu_cluster
                 PREFIX Vlsu_cluster
                 VERILATOR_ARGS -Wall
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_lsu_cluster_x${xmode} COMMAND ${_tb_lsuc})
    endforeach()
endif()

# --- rtl/common: prio_lowest_oh --------------------------------------------
# Registered as one self-contained appended block (L0 gates at the widths the
# tree instantiates + the TB in both X modes) so parallel unit work merges
# without touching a shared list.
if(BUILD_TESTS)
    add_rtl_unit(NAME prio_lowest_oh TOP prio_lowest_oh FLIST prio_lowest_oh.f)
    # The instantiated widths, each its own elaboration of the prefix chain:
    # 32 (the default, the coalescer's three seed encodes and the meta head's),
    # 8 (the gather pick's band width at the shipped row count), 4 (its band
    # COUNT, and the coalescer's free-entry slice), 2 (the narrow gather
    # configuration's band count) and 1 (the degenerate chain: the g_first arm
    # alone, with no g_rest generated at all).
    foreach(_w IN ITEMS 8 4 2 1)
        add_rtl_unit(NAME prio_lowest_oh_w${_w} TOP prio_lowest_oh
                     FLIST prio_lowest_oh.f VFLAGS -GWIDTH=${_w})
    endforeach()
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # prio_lowest_oh: the mechanical per-new-module smoke gate. The reference is
    # the module's own contract as arithmetic (`v & -v`), which shares no
    # structure with the prefix-zero form under test; WIDTH 8 is exhaustive and
    # WIDTH 32 -- the widest instantiation in the tree -- takes every single-bit
    # and adjacent-pair vector plus a randomized sweep. Both widths in one
    # binary, since they are separate elaborations. Both X modes (rule 5): the
    # module holds no state, so the pair agreeing is a check rather than an
    # assumption.
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_ploh tb_rtl_prio_lowest_oh_x${xmode})
        add_executable(${_tb_ploh} tb/prio_lowest_oh/tb_prio_lowest_oh.cpp)
        target_link_libraries(${_tb_ploh} PRIVATE catch_main)
        foreach(_w IN ITEMS 8 32)
            verilate(${_tb_ploh}
                     SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/common/prio_lowest_oh.sv
                     TOP_MODULE prio_lowest_oh
                     PREFIX Vprio_lowest_oh_w${_w}
                     VERILATOR_ARGS -Wall -GWIDTH=${_w}
                                    --x-assign ${xmode} --x-initial ${xmode})
        endforeach()
        add_test(NAME rtl_tb_prio_lowest_oh_x${xmode} COMMAND ${_tb_ploh})
    endforeach()
endif()

# --- Copy engine (spec 2.7 / 4.6.2 / 5.3.4 / 5.7): copy_engine -------------
# Registered as one self-contained appended block (L0 gates + the TB in both X
# modes) so parallel unit work merges without touching a shared list.
if(BUILD_TESTS)
    add_rtl_unit(NAME copy_engine TOP copy_engine FLIST copy_engine.f)
    # The single-port scratchpad fallback (spec 5.7's shared_mem_dual_port =
    # false, streamer > engine > SIMT) takes a different elaboration path -- the
    # streamer's grant joins the acquire term instead of folding away -- so it
    # must stay lint-clean on its own.
    add_rtl_unit(NAME copy_engine_single_port TOP copy_engine
                 FLIST copy_engine.f VFLAGS -GSINGLE_PORT=1)
    # A shallower command queue is the smallest legal `fifo_ram` depth and moves
    # the occupancy widths the scheduler's gate reads, so that elaboration path
    # must stay clean too.
    add_rtl_unit(NAME copy_engine_shallow_fifo TOP copy_engine
                 FLIST copy_engine.f VFLAGS -GFIFO_DEPTH=4)
    add_rtl_unit(NAME synth_probe_copy_engine TOP synth_probe_copy_engine
                 FLIST synth_probe_copy_engine.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # copy_engine: SMOKE coverage only (rtl/CLAUDE.md's settle-first
    # test-authoring rule) -- the unit has not seen its fit probe and the
    # formatter's rotate and record-placement cones are the shapes most likely
    # to move on a timing round, so this is the mechanical per-new-module gate
    # rather than a directed L1 suite. The DUT is standalone, so the TB stands
    # in for every neighbor: a transport model built from lsu_mem_if's SM face
    # (unconditional read acceptance, four id- and index-tagged beats per line
    # in issue order, the metadata head standing on the SAME cycle as a read's
    # last beat -- what lsu_mem_if actually does), a
    # scratchpad write-port stub driving eng_wr_port_busy_q, and the provisional
    # dispatch/completion faces. The reference is the DESCRIPTOR expanded by
    # hand from spec 2.7.2 / 4.6.2 / 5.7 -- covering line reads per row with no
    # reuse, ceil(L/64) conflict-free groups per row, each word placed at the
    # source slot equal to its destination bank with row = (d >> 6) & 0x1FF,
    # out-of-range words dropped -- never the DUT and never the simulator.
    # Covered, 14 cases: a LINEAR descriptor whose rows start mid-line and
    # straddle two covering lines (so every group straddles two buffer entries),
    # a row spanning THREE covering lines whose entry walk crosses two slot
    # boundaries, the row-start/front-row-landing overlap cycle (a read-slot
    # gate pins the walker so the window holds one entry when the last response
    # pops; the first group must be presented three cycles later -- the acquire
    # path's read-during-write margin plus the two priming reads), a TILE
    # descriptor whose single group spreads over four swizzled tile rows, the
    # clamp-tolerant OOB drop with a partially valid group, FIFO-order
    # completion with warp tags across three descriptors from warps 1, 5 and 6,
    # command FIFO fill/backpressure, the in-flight budget capping line reads at
    # COPY_MAX_INFLIGHT, cache priority on the shared read slot, never
    # truncating a draining SHST, the top-of-unit freeze (no pop, no issue, no
    # presentation, no completion, grant held), the idle-engine inertness
    # property of spec 5.3.4, a SINGLE-COVERING-LINE row starting in its line's
    # UPPER half (the shape in which the formatter's first entry read names
    # exactly the entry that line's last beat writes), and reset. SVA, mutation
    # arms and L2/L3 wait on
    # the settled shape and on a boundary capture at these edges. Both X modes
    # (rule 5).
    rtl_read_filelist(COPY_ENGINE_FILES copy_engine.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_copy tb_rtl_copy_engine_x${xmode})
        add_executable(${_tb_copy} tb/copy_engine/tb_copy_engine.cpp)
        target_link_libraries(${_tb_copy} PRIVATE catch_main)
        target_include_directories(${_tb_copy} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/copy_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/smem_common)
        verilate(${_tb_copy}
                 SOURCES ${COPY_ENGINE_FILES}
                 TOP_MODULE copy_engine
                 PREFIX Vcopy_engine
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_copy_engine_x${xmode} COMMAND ${_tb_copy})
    endforeach()
endif()

# --- Copy path composed (spec 2.7 / 4.6.2 / 5.1-5.3 / 5.3.4 / 5.7):
# --- copy_mem_smem_cluster --------------------------------------------------
# Registered as one self-contained appended block (L0 gates + the TB in both X
# modes) so parallel unit work merges without touching a shared list.
if(BUILD_TESTS)
    add_rtl_unit(NAME copy_mem_smem_cluster TOP copy_mem_smem_cluster
                 FLIST copy_mem_smem_cluster.f)
    # A shallower copy command queue moves the occupancy widths this node
    # re-exports for the scheduler's 4.3 gate, so that elaboration path must
    # stay lint-clean at composed scope too.
    add_rtl_unit(NAME copy_mem_smem_cluster_shallow TOP copy_mem_smem_cluster
                 FLIST copy_mem_smem_cluster.f VFLAGS -GCOPY_FIFO_DEPTH=4)
    add_rtl_unit(NAME synth_probe_copy_mem_smem_cluster
                 TOP synth_probe_copy_mem_smem_cluster
                 FLIST synth_probe_copy_mem_smem_cluster.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # copy_mem_smem_cluster: the END-TO-END COMPOSED SMOKE for the copy path --
    # the copy engine, the whole LSU (and the L1 and its transport), and the
    # scratchpad in one simulation, real units throughout, against the shared
    # tb/mem_common/ Avalon slave model. This is the first rung at which the
    # 5.3.4 two-client read slot and the 5.7 engine write grant have real
    # producers on BOTH sides; every gate below this node drives one of them
    # from a stub.
    #
    # The reference is spec text: tb/copy_common/copy_ref.h restates 2.7.2's
    # address functions and 4.6.2's covering-line rule, external memory is a
    # flat byte array the bench holds, and the scratchpad is read back THROUGH
    # ITS OWN SIMT LOAD PORT -- so a copy word in the wrong bank, the wrong row
    # or nowhere is a wrong lane value rather than a cycle count. Four disjoint
    # address regions keep every comparison independent of an ordering 5.4
    # declines to guarantee.
    #
    # Covered: LINEAR and TILE end to end including a mid-line source offset,
    # a three-covering-line row and an OOB-clamped tail; copy traffic
    # CONCURRENT with sixteen cold SIMT load misses plus four SAME-LINE chaining
    # pairs on the shared read slot (the chained allocate is what makes the
    # yield term's merge factor live);
    # copy writes concurrent with a queued SHST stream (the engine takes the
    # port, never truncates a drain, and the blocked stores complete after the
    # release); a seed-swept randomized soak mixing both descriptor modes with
    # SIMT loads/stores and SHSTs under a STORMING bus; and reset mid-traffic.
    # Five handshake invariants run on EVERY cycle of every scenario: the
    # cache's request flop equalling last cycle's yield term (the drift guard on
    # l1_cluster's re-derivation of l1_mshr's staging expression), no
    # double-claim on the read slot, id-range disjointness on the response
    # pops, records only under the committed grant, and acquire only against an
    # idle write port.
    #
    # The soak's seed is overridable via COPY_CLUSTER_SWEEP_SEED (the
    # tb/l1_cluster/ precedent) so one shipped stream becomes a family. SVA,
    # mutation arms and the L2/L3 collateral wait on the settled shape. Both X
    # modes (rule 5).
    rtl_read_filelist(COPY_CLUSTER_FILES copy_mem_smem_cluster.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_cc tb_rtl_copy_mem_smem_cluster_x${xmode})
        add_executable(${_tb_cc}
                       tb/copy_mem_smem_cluster/tb_copy_mem_smem_cluster.cpp)
        target_link_libraries(${_tb_cc} PRIVATE catch_main)
        target_include_directories(${_tb_cc} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/copy_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
        verilate(${_tb_cc}
                 SOURCES ${COPY_CLUSTER_FILES}
                 TOP_MODULE copy_mem_smem_cluster
                 PREFIX Vcopy_mem_smem_cluster
                 VERILATOR_ARGS -Wall
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_copy_mem_smem_cluster_x${xmode} COMMAND ${_tb_cc})
    endforeach()
endif()

# --- Issue->writeback spine (spec 4.4 / 4.7 / 7): dispatch_pkg, gprf_file,
# --- opcol, wb_arbiter, opcol_wb_cluster ------------------------------------
# Registered as one self-contained appended block (L0 gates + the TBs in both
# X modes) so parallel unit work merges without touching a shared list.
if(BUILD_TESTS)
    add_rtl_unit(NAME gprf_file TOP gprf_file FLIST gprf_file.f)
    add_rtl_unit(NAME opcol TOP opcol FLIST opcol.f)
    add_rtl_unit(NAME wb_arbiter TOP wb_arbiter FLIST wb_arbiter.f)
    # The composition fans the freeze out as one replica per consumer, so the
    # multi-replica bank is a shipped elaboration path (a replicated D input
    # and a wider reset) and must stay lint-clean on its own.
    add_rtl_unit(NAME wb_arbiter_repl TOP wb_arbiter FLIST wb_arbiter.f
                 VFLAGS -GSTALL_REPL=3)
    add_rtl_unit(NAME opcol_wb_cluster TOP opcol_wb_cluster
                 FLIST opcol_wb_cluster.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # Spine units: SMOKE coverage only (rtl/CLAUDE.md's settle-first rule) --
    # these are the mechanical per-new-module gates rather than directed L1
    # suites. References are hand-derived from
    # spec 4.4/4.7/7 and the prim_ram_sdp wrapper contract -- never the DUT
    # and never the simulator. The full ladder (directed L1 + SVA on the
    # enumerated contract points, L2 replay from the 4.8 issue/WB capture,
    # L3 lockstep vs OperandCollector/WritebackArbiter) is owed at settle.
    # Both X modes (rule 5).
    foreach(_spine_unit gprf_file opcol wb_arbiter opcol_wb_cluster)
        rtl_read_filelist(_SPINE_FILES_${_spine_unit} ${_spine_unit}.f)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_spine tb_rtl_${_spine_unit}_x${xmode})
            add_executable(${_tb_spine}
                           tb/${_spine_unit}/tb_${_spine_unit}.cpp)
            target_link_libraries(${_tb_spine} PRIVATE catch_main)
            target_include_directories(${_tb_spine} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
            verilate(${_tb_spine}
                     SOURCES ${_SPINE_FILES_${_spine_unit}}
                     TOP_MODULE ${_spine_unit}
                     PREFIX V${_spine_unit}
                     VERILATOR_ARGS -Wall --assert
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_${_spine_unit}_x${xmode}
                     COMMAND ${_tb_spine})
        endforeach()
    endforeach()

    # wb_arbiter at a multi-replica stall bank: the composition gives the
    # arbiter one replica per freeze-domain consumer, and the parameter is
    # contracted to be invisible -- every replica carries the same value on
    # every cycle. The same TB source runs against the wider bank and
    # compares the whole bank against its single expected bit, so a bank that
    # split (an unreplicated D input, a partial reset) fails here.
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_wb_repl tb_rtl_wb_arbiter_repl_x${xmode})
        add_executable(${_tb_wb_repl} tb/wb_arbiter/tb_wb_arbiter.cpp)
        target_link_libraries(${_tb_wb_repl} PRIVATE catch_main)
        target_compile_definitions(${_tb_wb_repl} PRIVATE WB_TB_STALL_REPL=3)
        target_include_directories(${_tb_wb_repl} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_wb_repl}
                 SOURCES ${_SPINE_FILES_wb_arbiter}
                 TOP_MODULE wb_arbiter
                 PREFIX Vwb_arbiter_r3
                 VERILATOR_ARGS -Wall --assert -GSTALL_REPL=3
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_wb_arbiter_repl_x${xmode} COMMAND ${_tb_wb_repl})
    endforeach()
endif()

# Spine fit-probe tops (P32/P33/P34): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_gprf_opcol TOP synth_probe_gprf_opcol
                 FLIST synth_probe_gprf_opcol.f)
    add_rtl_unit(NAME synth_probe_wb_arbiter TOP synth_probe_wb_arbiter
                 FLIST synth_probe_wb_arbiter.f)
    add_rtl_unit(NAME synth_probe_opcol_wb_cluster
                 TOP synth_probe_opcol_wb_cluster
                 FLIST synth_probe_opcol_wb_cluster.f)
endif()


# --- ALU + local dispatch controller (spec 4.5/4.6/4.7): alu_unit ------------
# Registered as one self-contained appended block (L0 gate + the smoke TB in
# both X modes), the spine's convention.
if(BUILD_TESTS)
    add_rtl_unit(NAME alu_unit TOP alu_unit FLIST alu_unit.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule): the reference
    # is hand-derived from spec 2.1/2.6/4.2/4.5/4.6/4.7 -- never the DUT and
    # never the simulator. The full ladder (directed L1 + SVA on the
    # enumerated contract points, L2 replay from the 4.8 issue/WB capture,
    # L3 lockstep vs the sim ALUUnit) is owed at settle. Both X modes
    # (rule 5).
    rtl_read_filelist(_ALU_UNIT_FILES alu_unit.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_alu tb_rtl_alu_unit_x${xmode})
        add_executable(${_tb_alu} tb/alu_unit/tb_alu_unit.cpp)
        target_link_libraries(${_tb_alu} PRIVATE catch_main)
        target_include_directories(${_tb_alu} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_alu}
                 SOURCES ${_ALU_UNIT_FILES}
                 TOP_MODULE alu_unit
                 PREFIX Valu_unit
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_alu_unit_x${xmode} COMMAND ${_tb_alu})
    endforeach()
endif()

# ALU fit-probe top (P35): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_alu_unit TOP synth_probe_alu_unit
                 FLIST synth_probe_alu_unit.f)
endif()


# --- Multiply unit (spec 4.5/4.6/4.7): prim_mult33_s_p3 + multiply_unit ------
# Registered as one self-contained appended block (L0 gate + the smoke TB in
# both X modes), the spine's convention.
if(BUILD_TESTS)
    add_rtl_unit(NAME prim_mult33_s_p3 TOP prim_mult33_s_p3
                 FLIST prim_mult33_s_p3.f)
    add_rtl_unit(NAME multiply_unit TOP multiply_unit FLIST multiply_unit.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule): the reference
    # is hand-derived from spec 2.1/4.5/4.6/4.7 -- never the DUT and never
    # the simulator. The full ladder (directed L1 + SVA on the enumerated
    # contract points, L2 replay from the issue/WB capture, L3 lockstep vs
    # the sim MultiplyUnit) is owed at settle. Both X modes (rule 5).
    rtl_read_filelist(_MULTIPLY_UNIT_FILES multiply_unit.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_mul tb_rtl_multiply_unit_x${xmode})
        add_executable(${_tb_mul} tb/multiply_unit/tb_multiply_unit.cpp)
        target_link_libraries(${_tb_mul} PRIVATE catch_main)
        target_include_directories(${_tb_mul} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_mul}
                 SOURCES ${_MULTIPLY_UNIT_FILES}
                 TOP_MODULE multiply_unit
                 PREFIX Vmultiply_unit
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_multiply_unit_x${xmode} COMMAND ${_tb_mul})
    endforeach()
endif()

# Multiply fit-probe tops (P36 standalone, P37 DSP-pressure beside the
# tensor array): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_multiply_unit TOP synth_probe_multiply_unit
                 FLIST synth_probe_multiply_unit.f)
    add_rtl_unit(NAME synth_probe_mul_dsp_pressure
                 TOP synth_probe_mul_dsp_pressure
                 FLIST synth_probe_mul_dsp_pressure.f)
endif()


# --- Divide unit (spec 4.5/4.6/4.7): the narrow single-completion-slot
# divide_unit ----------------------------------------------------------------
# Registered as one self-contained appended block (L0 gate + the smoke TB in
# both X modes), the spine's convention. fifo_mlab's own gates live in the
# rtl/common/ section above.
if(BUILD_TESTS)
    add_rtl_unit(NAME divide_unit TOP divide_unit FLIST divide_unit.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule): the reference
    # is hand-derived from spec 2.1/4.5/4.6/4.7 -- never the DUT and never
    # the simulator. The full ladder (directed L1 + SVA on the enumerated
    # contract points, L2 replay from the issue/WB capture, L3 lockstep vs
    # the sim DivideUnit) is owed at settle. Both X modes (rule 5).
    rtl_read_filelist(_DIVIDE_UNIT_FILES divide_unit.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_div tb_rtl_divide_unit_x${xmode})
        add_executable(${_tb_div} tb/divide_unit/tb_divide_unit.cpp)
        target_link_libraries(${_tb_div} PRIVATE catch_main)
        target_include_directories(${_tb_div} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_div}
                 SOURCES ${_DIVIDE_UNIT_FILES}
                 TOP_MODULE divide_unit
                 PREFIX Vdivide_unit
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_divide_unit_x${xmode} COMMAND ${_tb_div})
    endforeach()
endif()

# Divide fit-probe top (P39): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_divide_unit TOP synth_probe_divide_unit
                 FLIST synth_probe_divide_unit.f)
endif()


# --- SFU interpolation multiplier (spec 2.3.3/4.6): prim_mult18x2_s_p2 -------
# Registered as one self-contained appended block (L0 gates + the wrapper TB in
# both X modes), the tree's convention.
if(BUILD_TESTS)
    add_rtl_unit(NAME prim_mult18x2_s_p2 TOP prim_mult18x2_s_p2
                 FLIST prim_mult18x2_s_p2.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # Wrapper artifact 1 vs artifact 4: the corner cross-product + randomized
    # sum-of-two sweep, the 37-bit extremes, and the en-gating freeze. Both X
    # modes (rule 5) -- the wrapper carries no reset, so the two arms agreeing
    # is the evidence that nothing here consumes a power-up value.
    rtl_read_filelist(_PRIM_MULT18X2_FILES prim_mult18x2_s_p2.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_m18 tb_rtl_prim_mult18x2_s_p2_x${xmode})
        add_executable(${_tb_m18}
                       tb/prim_mult18x2_s_p2/tb_prim_mult18x2_s_p2.cpp)
        target_link_libraries(${_tb_m18} PRIVATE catch_main)
        verilate(${_tb_m18}
                 SOURCES ${_PRIM_MULT18X2_FILES}
                 TOP_MODULE prim_mult18x2_s_p2
                 PREFIX Vprim_mult18x2_s_p2
                 VERILATOR_ARGS -Wall
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_prim_mult18x2_s_p2_x${xmode} COMMAND ${_tb_m18})
    endforeach()
endif()

# The wrapper's standalone fit-probe top (P41): L0 lint + parse like every
# probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_mult18x2 TOP synth_probe_mult18x2
                 FLIST synth_probe_mult18x2.f)
endif()


# --- SFU unit (spec 2.3/4.5/4.6/4.7): the PWL special-function evaluator
# sfu_unit -----------------------------------------------------------------
# Registered as one self-contained appended block (L0 gate + the smoke TB in
# both X modes at both lane shapes), the spine's convention. prim_ram_sdp,
# prim_mult18x2_s_p2 and pipe_delay keep their own gates in the rtl/prim/
# and rtl/common/ sections.
if(BUILD_TESTS)
    add_rtl_unit(NAME sfu_unit TOP sfu_unit FLIST sfu_unit.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule): the reference
    # is hand-derived from spec 2.3/4.5/4.6/4.7 -- never the DUT and never the
    # simulator. The full ladder (directed L1 + SVA on the enumerated contract
    # points, L2 replay from the issue/WB capture, L3 lockstep vs the sim's
    # SFU value+occupancy models) is owed at settle. Both X modes (rule 5),
    # and both lane shapes (2 and 4) -- the parameterized-resize path is a
    # first-class contract, so the 4-lane build keeps it honest. The lane
    # arms must not share a verilate() prefix directory; separate targets.
    rtl_read_filelist(_SFU_UNIT_FILES sfu_unit.f)
    foreach(xmode IN ITEMS 0 unique)
      foreach(nl IN ITEMS 2 4)
        set(_tb_sfu tb_rtl_sfu_unit_l${nl}_x${xmode})
        add_executable(${_tb_sfu} tb/sfu_unit/tb_sfu_unit.cpp)
        target_link_libraries(${_tb_sfu} PRIVATE catch_main)
        target_include_directories(${_tb_sfu} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        target_compile_definitions(${_tb_sfu} PRIVATE SFU_TB_NUM_LANES=${nl})
        verilate(${_tb_sfu}
                 SOURCES ${_SFU_UNIT_FILES}
                 TOP_MODULE sfu_unit
                 PREFIX Vsfu_unit
                 VERILATOR_ARGS -Wall --assert -GNUM_LANES=${nl}
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_sfu_unit_l${nl}_x${xmode} COMMAND ${_tb_sfu})
      endforeach()
    endforeach()
endif()

# SFU fit-probe top (P40): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_sfu_unit TOP synth_probe_sfu_unit
                 FLIST synth_probe_sfu_unit.f)
endif()

# Three-consumer DSP-pressure fit-probe top (P42: tensor_array +
# multiply_unit + sfu_unit side by side, no wire between them): L0 lint +
# parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_dsp_pressure3
                 TOP synth_probe_dsp_pressure3
                 FLIST synth_probe_dsp_pressure3.f)
endif()


# --- Issue stage (spec 4.3/4.7/8): issue_pkg + scoreboard -------------------
# Registered as one self-contained appended block (L0 gate + the smoke TB in
# both X modes), the spine's convention. issue_pkg has no top of its own --
# packages are linted and parse-smoked as the first entries of every list that
# carries them, exactly as dispatch_pkg is; scoreboard.f carries both.
if(BUILD_TESTS)
    add_rtl_unit(NAME scoreboard TOP scoreboard FLIST scoreboard.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the issue pair
    # is in its exploration window): the reference is hand-derived from
    # spec 8 -- never the DUT and never the simulator. The full ladder
    # (directed L1 + SVA on the enumerated contract points, L2 replay from the
    # 4.8 issue/WB capture, L3 lockstep vs the sim Scoreboard) is owed at
    # settle. Both X modes (rule 5).
    rtl_read_filelist(_SCOREBOARD_FILES scoreboard.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_sb tb_rtl_scoreboard_x${xmode})
        add_executable(${_tb_sb} tb/scoreboard/tb_scoreboard.cpp)
        target_link_libraries(${_tb_sb} PRIVATE catch_main)
        target_include_directories(${_tb_sb} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_sb}
                 SOURCES ${_SCOREBOARD_FILES}
                 TOP_MODULE scoreboard
                 PREFIX Vscoreboard
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_scoreboard_x${xmode} COMMAND ${_tb_sb})
    endforeach()
endif()

# --- Warp divergence (spec 2.6): reconv_stack --------------------------------
# The per-warp active mask, armed rpc and parked-group stack. Its file list
# carries dispatch_pkg, prim_ram_mlab (the eight per-warp stacks -- the whole of
# its storage, 56 MLABs / 0 M10K / 0 DSP) and the unit.
#
# The DEPTH override covers the elaboration path the default does not: at
# DEPTH = 4 the two-deep flop cache sits against a stack barely deeper than
# itself, which is where the sp >= 2 / sp >= 3 address guards actually bite.
if(BUILD_TESTS)
    add_rtl_unit(NAME reconv_stack TOP reconv_stack FLIST reconv_stack.f)
    add_rtl_unit(NAME reconv_stack_shallow TOP reconv_stack FLIST reconv_stack.f
                 VFLAGS -GDEPTH=4)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the unit is in
    # its exploration window): the reference is a clean-room transcription of
    # spec 2.6's semantics table and drain loop, never the DUT and never the
    # simulator. That independence matters more here than elsewhere, because
    # 2.6 places this state in the FUNCTIONAL model -- so the eventual L3
    # lockstep's golden model and this reference must be arrived at separately.
    # The full ladder (directed L1 + SVA, L2 replay, L3 lockstep vs
    # FunctionalModel's divergence state) is owed at settle. Both X modes.
    rtl_read_filelist(_RECONV_FILES reconv_stack.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_reconv tb_rtl_reconv_stack_x${xmode})
        add_executable(${_tb_reconv} tb/reconv_stack/tb_reconv_stack.cpp)
        target_link_libraries(${_tb_reconv} PRIVATE catch_main)
        target_include_directories(${_tb_reconv} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_reconv}
                 SOURCES ${_RECONV_FILES}
                 TOP_MODULE reconv_stack
                 PREFIX Vreconv_stack
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_reconv_stack_x${xmode} COMMAND ${_tb_reconv})
    endforeach()
endif()

# reconv_stack fit-probe top (P47): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_reconv_stack TOP synth_probe_reconv_stack
                 FLIST synth_probe_reconv_stack.f)
endif()

# --- Issue stage (spec 4.3/4.7/4.9/8): warp_scheduler ------------------------
# The scheduler's own L0 gate is the unit alone (its file list carries
# dispatch_pkg, issue_pkg, common/prio_lowest_oh and the unit -- no storage
# wrapper, so 0 M10K / 0 MLAB / 0 DSP by construction).
if(BUILD_TESTS)
    add_rtl_unit(NAME warp_scheduler TOP warp_scheduler FLIST warp_scheduler.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the issue pair
    # is in its exploration window): the expectations are hand-derived from
    # spec 4.3/4.7/4.9/8 -- never the DUT and never the simulator. The full
    # ladder (directed L1 + SVA on the enumerated contract points, L2 replay
    # from the 4.8 issue/WB capture, L3 lockstep vs the sim WarpScheduler) is
    # owed at settle.
    #
    # The DUT is the PAIR (P43): scheduler + scoreboard wired through
    # tb/warp_scheduler/ws_sb_pair.sv, a testbench-only wiring node -- Verilator
    # takes one top, and the synthesizable node that carries this wiring for
    # real is issue_cluster.sv (phase 2). Both X modes (rule 5).
    rtl_read_filelist(_WS_FILES warp_scheduler.f)
    rtl_read_filelist(_SB_FILES scoreboard.f)
    set(_WS_PAIR_FILES ${_WS_FILES})
    foreach(_f IN LISTS _SB_FILES)
        if(NOT _f IN_LIST _WS_PAIR_FILES)
            list(APPEND _WS_PAIR_FILES ${_f})
        endif()
    endforeach()
    list(APPEND _WS_PAIR_FILES
         ${CMAKE_CURRENT_SOURCE_DIR}/tb/warp_scheduler/ws_sb_pair.sv)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_ws tb_rtl_warp_scheduler_x${xmode})
        add_executable(${_tb_ws} tb/warp_scheduler/tb_warp_scheduler.cpp)
        target_link_libraries(${_tb_ws} PRIVATE catch_main)
        target_include_directories(${_tb_ws} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/issue_common)
        verilate(${_tb_ws}
                 SOURCES ${_WS_PAIR_FILES}
                 TOP_MODULE ws_sb_pair
                 PREFIX Vws_sb_pair
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_warp_scheduler_x${xmode} COMMAND ${_tb_ws})
    endforeach()
endif()

# --- Composed issue loop (spec 4.3-4.7/8): issue_cluster ---------------------
# The P44 DUT: the issue pair + the spine + the two composed execution units,
# wires only. Registered as one self-contained appended block (L0 gate + the
# closed-loop smoke TB in both X modes), the spine's convention.
if(BUILD_TESTS)
    add_rtl_unit(NAME issue_cluster TOP issue_cluster FLIST issue_cluster.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the issue pair
    # is in its exploration window): every expectation is hand-derived from
    # spec 4.3/4.7/8 -- never the DUT and never the simulator. The full ladder
    # (directed L1 + SVA on the enumerated contract points -- the <=1-due
    # arbiter invariant first -- L2 replay, L3 lockstep) is owed at settle.
    # Both X modes (rule 5).
    rtl_read_filelist(_ISSUE_CLUSTER_FILES issue_cluster.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_ic tb_rtl_issue_cluster_x${xmode})
        add_executable(${_tb_ic} tb/issue_cluster/tb_issue_cluster.cpp)
        target_link_libraries(${_tb_ic} PRIVATE catch_main)
        target_include_directories(${_tb_ic} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/issue_common)
        verilate(${_tb_ic}
                 SOURCES ${_ISSUE_CLUSTER_FILES}
                 TOP_MODULE issue_cluster
                 PREFIX Vissue_cluster
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_issue_cluster_x${xmode} COMMAND ${_tb_ic})
    endforeach()
endif()

# Issue-stage fit-probe tops (P43/P44): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_warp_scheduler TOP synth_probe_warp_scheduler
                 FLIST synth_probe_warp_scheduler.f)
    add_rtl_unit(NAME synth_probe_issue_cluster TOP synth_probe_issue_cluster
                 FLIST synth_probe_issue_cluster.f)
endif()

# --- Frontend (spec 4.2): instr_buffer ---------------------------------------
# The per-warp instruction buffers between decode and the spec 4.3 scheduler,
# and the producer of issue_cluster's two-deep REGISTERED head face. Registered
# as one self-contained appended block (L0 gate + the smoke TB in both X
# modes), the issue stage's convention. No storage wrapper: the shift structure
# is flops by construction, so 0 M10K / 0 MLAB / 0 DSP.
if(BUILD_TESTS)
    add_rtl_unit(NAME instr_buffer TOP instr_buffer FLIST instr_buffer.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the front end
    # is in its exploration window): every expectation is hand-derived from
    # spec 4.2 and the head-face producer contract in issue_pkg.sv -- never
    # the DUT and never the simulator. The full ladder (directed L1 + SVA on
    # the enumerated contract points, L2 replay, L3 lockstep against the sim
    # InstructionBuffer) is owed at settle. Both X modes (rule 5).
    rtl_read_filelist(_INSTR_BUFFER_FILES instr_buffer.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_ib tb_rtl_instr_buffer_x${xmode})
        add_executable(${_tb_ib} tb/instr_buffer/tb_instr_buffer.cpp)
        target_link_libraries(${_tb_ib} PRIVATE catch_main)
        target_include_directories(${_tb_ib} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/issue_common)
        verilate(${_tb_ib}
                 SOURCES ${_INSTR_BUFFER_FILES}
                 TOP_MODULE instr_buffer
                 PREFIX Vinstr_buffer
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_instr_buffer_x${xmode} COMMAND ${_tb_ib})
    endforeach()
endif()

# --- Frontend (spec 4.2): decode_unit + decode_cluster -----------------------
# The decode stage's instruction-word decode map, pending slot and fetch
# backpressure bit, and its composition with the per-warp instruction buffers.
# Registered as one self-contained appended block (L0 gates for both tops + the
# smoke TB in both X modes), the frontend's convention. No storage wrapper:
# decode is pure logic and the buffer is flops by construction, so both tops
# carry 0 M10K / 0 MLAB / 0 DSP.
if(BUILD_TESTS)
    add_rtl_unit(NAME decode_unit TOP decode_unit FLIST decode_unit.f)
    add_rtl_unit(NAME decode_cluster TOP decode_cluster FLIST decode_cluster.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the front end
    # is in its exploration window): every expectation is hand-derived from
    # spec 2 (the ISA encodings), 4.2, 4.5 and 4.8.3 plus the class-flag decode
    # sources named in issue_pkg.sv -- never the DUT and never the simulator's
    # Decoder. The full ladder (the randomized/corpus equivalence gate against
    # gpu_sim::Decoder, the directed L1 suite + SVA on the enumerated contract
    # points, L2 replay, L3 lockstep) is owed at settle.
    #
    # The DUT is decode_cluster: Verilator takes one top, and the cluster is
    # the real composition of the decode stage with the buffers it feeds.
    # Both X modes (rule 5).
    rtl_read_filelist(_DECODE_CLUSTER_FILES decode_cluster.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_dec tb_rtl_decode_unit_x${xmode})
        add_executable(${_tb_dec} tb/decode_unit/tb_decode_unit.cpp)
        target_link_libraries(${_tb_dec} PRIVATE catch_main)
        target_include_directories(${_tb_dec} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/issue_common)
        verilate(${_tb_dec}
                 SOURCES ${_DECODE_CLUSTER_FILES}
                 TOP_MODULE decode_cluster
                 PREFIX Vdecode_cluster
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_decode_unit_x${xmode} COMMAND ${_tb_dec})
    endforeach()
endif()

# --- Frontend (spec 4.2): the decode-map equivalence gate --------------------
# Randomized + corpus equivalence of decode_cluster's ib_entry_t against
# gpu_sim::Decoder, through the explicit mapping in tb/decode_equiv/. A decode
# map is a stateless pure function of 32 bits, so this arm is near-exhaustive
# over the encoding space at the cost of Verilator evals alone -- the default
# CTest run is ~2.1 M words in about a second. The binary's two hidden cases,
# never default gates, are a [.long] random sweep and an [.exhaustive] walk of
# all 2^32 words (~20 minutes).
#
# It links gpu_sim_lib for the golden decoder and for the ELF reader the
# corpus arm uses. DECODE_EQUIV_CORPUS_DIR_DEFAULT points at this build tree's
# test directory; the arm reports SKIPPED when no images are built there, and
# DECODE_EQUIV_CORPUS_DIR overrides it. Both X modes (rule 5).
if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    rtl_read_filelist(_DECODE_EQUIV_FILES decode_cluster.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_deq tb_rtl_decode_equiv_x${xmode})
        add_executable(${_tb_deq} tb/decode_equiv/tb_decode_equiv.cpp)
        target_link_libraries(${_tb_deq} PRIVATE gpu_sim_lib catch_main)
        target_include_directories(${_tb_deq} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/issue_common)
        target_compile_definitions(${_tb_deq} PRIVATE
            DECODE_EQUIV_CORPUS_DIR_DEFAULT="${CMAKE_BINARY_DIR}/tests")
        verilate(${_tb_deq}
                 SOURCES ${_DECODE_EQUIV_FILES}
                 TOP_MODULE decode_cluster
                 PREFIX Vdecode_cluster
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_decode_equiv_x${xmode} COMMAND ${_tb_deq})
    endforeach()
endif()

# Front-end fit-probe top (P45): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_decode_cluster TOP synth_probe_decode_cluster
                 FLIST synth_probe_decode_cluster.f)
endif()

# --- Frontend (spec 4.1/5.5): instr_mem --------------------------------------
# The preloaded instruction BRAM and its load-time write port. Registered as
# one self-contained appended block (L0 gate + the smoke TB in both X modes),
# the frontend's convention. Storage lives in a wrapper (contract rule 2): one
# prim_ram_sdp at OUTPUT_REG=0, so the default 8192 x 32 shape is
# 32 M10K / 0 MLAB / 0 DSP by the width-slicing rule -- the
# fpga_resource_budget.md IMEM row, an estimate at this depth until P46's
# refit confirms it.
if(BUILD_TESTS)
    add_rtl_unit(NAME instr_mem TOP instr_mem FLIST instr_mem.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the front end
    # is in its exploration window): every expectation is hand-derived from
    # spec 4.1/5.5 and prim_ram_sdp's documented artifact-4 M10K semantics --
    # never the DUT and never the simulator's InstructionMemory. The full
    # ladder (directed L1 + SVA, L2 replay, L3 lockstep as part of the front
    # end) is owed at settle. Both X modes (rule 5): the wrapper's power-up
    # `initial` is what makes them agree, and the power-up-zero arm is what
    # proves it at this instantiation's depth.
    rtl_read_filelist(_INSTR_MEM_FILES instr_mem.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_im tb_rtl_instr_mem_x${xmode})
        add_executable(${_tb_im} tb/instr_mem/tb_instr_mem.cpp)
        target_link_libraries(${_tb_im} PRIVATE catch_main)
        verilate(${_tb_im}
                 SOURCES ${_INSTR_MEM_FILES}
                 TOP_MODULE instr_mem
                 PREFIX Vinstr_mem
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_instr_mem_x${xmode} COMMAND ${_tb_im})
    endforeach()
endif()

# --- Frontend (spec 4.2): fetch_unit + frontend_cluster ----------------------
# The fetch stage -- the per-warp PC file, the round-robin eligibility scan,
# the static branch predictor, the redirect apply and the fetch->decode
# register's sideband -- and the composition that joins it to instr_mem and
# decode_cluster to make the whole front end one node. Registered as one
# self-contained appended block (L0 gates for both tops + smoke TBs in both X
# modes), the frontend's convention. fetch_unit on its own is pure logic and
# flops (0 M10K / 0 MLAB / 0 DSP); the cluster carries the image's M10K and
# nothing else.
if(BUILD_TESTS)
    add_rtl_unit(NAME fetch_unit TOP fetch_unit FLIST fetch_unit.f)
    add_rtl_unit(NAME frontend_cluster TOP frontend_cluster FLIST frontend_cluster.f)
    # The buffer-depth floor is a distinct elaboration path: at IB_DEPTH = 2
    # the eligibility bit select's `inflight = 2` index would address below
    # slot 0 and is forced blocked instead, so the degenerate shape must stay
    # lint-clean on its own.
    add_rtl_unit(NAME fetch_unit_depth2 TOP fetch_unit FLIST fetch_unit.f
                 VFLAGS -GIB_DEPTH=2)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # The SMOKE tier for both tops: every expectation is hand-derived from
    # spec 4.1/4.2/6.2/6.5/6.6 -- never the DUT and never the simulator's
    # FetchStage. The adversarial L1 tier and the L3 lockstep against
    # FetchStage are registered in their own blocks below; L2 replay at the
    # front end's boundaries is still owed.
    #
    # TWO tops, because the two halves of the contract are reachable from
    # different edges. The CLUSTER top is the real composition and is where
    # the image, the decode map and the head face are observable; but the
    # fetch stage's own eligibility gate makes decode's pending slot
    # unreachable in that composition (it reserves a buffer slot for every
    # in-flight push), so `busy_q` never asserts there and the spec 4.2
    # backpressure hold -- and the empty-register-refills-anyway corner beside
    # it -- can only be presented at the UNIT top, where `busy_q` / `occ_q` /
    # `pend_oh_q` are driven pins. Both tops, both X modes (rule 5).
    rtl_read_filelist(_FETCH_UNIT_FILES fetch_unit.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_fu tb_rtl_fetch_unit_x${xmode})
        add_executable(${_tb_fu} tb/fetch_unit/tb_fetch_unit.cpp)
        target_link_libraries(${_tb_fu} PRIVATE catch_main)
        target_include_directories(${_tb_fu} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/fetch_common)
        verilate(${_tb_fu}
                 SOURCES ${_FETCH_UNIT_FILES}
                 TOP_MODULE fetch_unit
                 PREFIX Vfetch_unit
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_fetch_unit_x${xmode} COMMAND ${_tb_fu})
    endforeach()

    rtl_read_filelist(_FRONTEND_CLUSTER_FILES frontend_cluster.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_fe tb_rtl_frontend_cluster_x${xmode})
        add_executable(${_tb_fe} tb/frontend_cluster/tb_frontend_cluster.cpp)
        target_link_libraries(${_tb_fe} PRIVATE catch_main)
        target_include_directories(${_tb_fe} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/fetch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/issue_common)
        verilate(${_tb_fe}
                 SOURCES ${_FRONTEND_CLUSTER_FILES}
                 TOP_MODULE frontend_cluster
                 PREFIX Vfrontend_cluster
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_frontend_cluster_x${xmode} COMMAND ${_tb_fe})
    endforeach()
endif()

# --- Frontend (spec 4.2): the fetch_unit directed L1 suite + its SVA ---------
# The adversarial rung above tb/fetch_unit/'s smoke tier: one arm per timing
# claim the fetch stage makes (the one-registered-edge fetch->decode boundary,
# the registered backpressure hold, the same-cycle redirect, the unconditional
# round-robin advance, the arrival-rank PC write and its bypass, the
# eligibility gate at its exact boundary), plus the concurrent properties in
# formal/fetch_unit_sva.sv bound in through formal/fetch_unit_bind.sv.
#
# THREE BUFFER DEPTHS, because spec 4.2's eligibility gate is stated in terms
# of the capacity and every boundary in the suite is written against it: the
# default 3, the floor 2 (the degenerate elaboration path already registered
# as the fetch_unit_depth2 lint variant, where the in-flight-two bit index
# would address below slot 0 and is forced blocked instead), and 4 (a depth
# above the two in-flight sources, where the gate's three cases separate).
# Both X modes for each (rule 5): six executables over a two-file compile.
if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # The file list is the smoke block's `_FETCH_UNIT_FILES`: the depth is a
    # Verilator parameter override, not a different set of sources.
    foreach(ibdepth IN ITEMS 2 3 4)
        foreach(xmode IN ITEMS 0 unique)
            set(_tb_l1 tb_rtl_fetch_unit_l1_d${ibdepth}_x${xmode})
            add_executable(${_tb_l1} tb/fetch_unit_l1/tb_fetch_unit_l1.cpp)
            target_link_libraries(${_tb_l1} PRIVATE catch_main)
            target_include_directories(${_tb_l1} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/tb/fetch_common)
            target_compile_definitions(${_tb_l1} PRIVATE
                FETCH_L1_IB_DEPTH=${ibdepth})
            verilate(${_tb_l1}
                     SOURCES ${_FETCH_UNIT_FILES}
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/fetch_unit_sva.sv
                             ${CMAKE_CURRENT_SOURCE_DIR}/formal/fetch_unit_bind.sv
                     TOP_MODULE fetch_unit
                     PREFIX Vfetch_unit
                     VERILATOR_ARGS -Wall --assert -GIB_DEPTH=${ibdepth}
                                    --x-assign ${xmode} --x-initial ${xmode})
            add_test(NAME rtl_tb_fetch_unit_l1_d${ibdepth}_x${xmode}
                     COMMAND ${_tb_l1})
        endforeach()
    endforeach()
endif()

# The fetch stage's L3 lockstep against gpu_sim::FetchStage is registered in
# tb/lockstep/CMakeLists.txt with the other lockstep arms.

# Front-end fit-probe top (P46): L0 lint + parse like every probe top.
if(BUILD_TESTS)
    add_rtl_unit(NAME synth_probe_frontend_cluster TOP synth_probe_frontend_cluster
                 FLIST synth_probe_frontend_cluster.f)
endif()

# --- Dispatch shims (spec 2.4/2.7/4.4/4.5/5.1/5.7): the four memory-side ------
# adapters between the broadcast dispatch face and the bespoke input faces of
# the units that have no dispatch controller of their own -- lsu_dispatch,
# smem_front, tensor_dispatch, copy_dispatch. Registered as one self-contained
# appended block (L0 gates + a smoke TB per shim in both X modes), the spine's
# convention. None of them holds a storage wrapper, so 0 M10K / 0 MLAB / 0 DSP
# by construction; lsu_dispatch's field hold is the block's only wide state.
if(BUILD_TESTS)
    add_rtl_unit(NAME lsu_dispatch TOP lsu_dispatch FLIST lsu_dispatch.f)
    add_rtl_unit(NAME smem_front TOP smem_front FLIST smem_front.f)
    add_rtl_unit(NAME tensor_dispatch TOP tensor_dispatch
                 FLIST tensor_dispatch.f)
    add_rtl_unit(NAME copy_dispatch TOP copy_dispatch FLIST copy_dispatch.f)
    # The AGEN cadence the shared face is separable at (lsu_cluster keeps
    # AGEN_BEAT_LANES and BEAT_LANES separable everywhere but the store payload
    # bus): a 4-lane cadence doubles the shift chain and is the elaboration
    # path the default depth-3 chain does not cover.
    add_rtl_unit(NAME smem_front_narrow_beat TOP smem_front FLIST smem_front.f
                 VFLAGS -GBEAT_LANES=4)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the shims are in
    # their exploration window): every expectation is hand-derived from
    # spec 2.4/2.7/4.5/5.1/5.7 and the package field maps -- never the DUT and
    # never the simulator. The full ladder (directed L1 + SVA on the enumerated
    # contract points, L2 replay from the copy/tensor/memory captures, L3
    # lockstep against LdStUnit / TensorUnit / CopyEngine's accept) is owed at
    # settle. Both X modes (rule 5).
    rtl_read_filelist(_LSU_DISPATCH_FILES lsu_dispatch.f)
    rtl_read_filelist(_SMEM_FRONT_FILES smem_front.f)
    rtl_read_filelist(_TENSOR_DISPATCH_FILES tensor_dispatch.f)
    rtl_read_filelist(_COPY_DISPATCH_FILES copy_dispatch.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_lsd tb_rtl_lsu_dispatch_x${xmode})
        add_executable(${_tb_lsd} tb/lsu_dispatch/tb_lsu_dispatch.cpp)
        target_link_libraries(${_tb_lsd} PRIVATE catch_main)
        target_include_directories(${_tb_lsd} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_lsd}
                 SOURCES ${_LSU_DISPATCH_FILES}
                 TOP_MODULE lsu_dispatch
                 PREFIX Vlsu_dispatch
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_lsu_dispatch_x${xmode} COMMAND ${_tb_lsd})

        set(_tb_smf tb_rtl_smem_front_x${xmode})
        add_executable(${_tb_smf} tb/smem_front/tb_smem_front.cpp)
        target_link_libraries(${_tb_smf} PRIVATE catch_main)
        target_include_directories(${_tb_smf} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/smem_common)
        verilate(${_tb_smf}
                 SOURCES ${_SMEM_FRONT_FILES}
                 TOP_MODULE smem_front
                 PREFIX Vsmem_front
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_smem_front_x${xmode} COMMAND ${_tb_smf})

        set(_tb_tnd tb_rtl_tensor_dispatch_x${xmode})
        add_executable(${_tb_tnd} tb/tensor_dispatch/tb_tensor_dispatch.cpp)
        target_link_libraries(${_tb_tnd} PRIVATE catch_main)
        target_include_directories(${_tb_tnd} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_tnd}
                 SOURCES ${_TENSOR_DISPATCH_FILES}
                 TOP_MODULE tensor_dispatch
                 PREFIX Vtensor_dispatch
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_tensor_dispatch_x${xmode} COMMAND ${_tb_tnd})

        set(_tb_cpd tb_rtl_copy_dispatch_x${xmode})
        add_executable(${_tb_cpd} tb/copy_dispatch/tb_copy_dispatch.cpp)
        target_link_libraries(${_tb_cpd} PRIVATE catch_main)
        target_include_directories(${_tb_cpd} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common)
        verilate(${_tb_cpd}
                 SOURCES ${_COPY_DISPATCH_FILES}
                 TOP_MODULE copy_dispatch
                 PREFIX Vcopy_dispatch
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_copy_dispatch_x${xmode} COMMAND ${_tb_cpd})
    endforeach()
endif()

# --- The SM's outer loop (spec 2.6/4.1-4.7/8): sm_outer_cluster --------------
# frontend_cluster + issue_cluster + reconv_stack + multiply_unit + sfu_unit:
# fetch -> decode -> issue -> execute -> writeback -> redirect/retire -> fetch,
# with the redirect merge as the node's only logic. Registered as one
# self-contained appended block (L0 gate + the closed-loop smoke TB in both X
# modes), the cluster convention. Storage is the members': 72 M10K (the GPRF's
# 64 bank replicas + the 8-block instruction image) plus the SFU's image, the
# stack's 56 MLABs and the two DSP paths.
if(BUILD_TESTS)
    add_rtl_unit(NAME sm_outer_cluster TOP sm_outer_cluster
                 FLIST sm_outer_cluster.f)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the issue pair,
    # the front end and the divergence stack are all in their exploration
    # windows): the programs are real RV32 words assembled from spec 2's
    # formats, and every expectation is hand-derived from spec 2/4.1-4.7/6.2-
    # 6.5/8 -- never read off the DUT and never off the simulator. The full
    # ladder (directed L1 + SVA at the node's boundaries, L2 replay, L3
    # lockstep) is owed once the members settle. Both X modes (rule 5).
    rtl_read_filelist(_SM_OUTER_FILES sm_outer_cluster.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_sm tb_rtl_sm_outer_cluster_x${xmode})
        add_executable(${_tb_sm} tb/sm_outer_cluster/tb_sm_outer_cluster.cpp)
        target_link_libraries(${_tb_sm} PRIVATE catch_main)
        target_include_directories(${_tb_sm} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/fetch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/issue_common)
        verilate(${_tb_sm}
                 SOURCES ${_SM_OUTER_FILES}
                 TOP_MODULE sm_outer_cluster
                 PREFIX Vsm_outer_cluster
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_sm_outer_cluster_x${xmode} COMMAND ${_tb_sm})
    endforeach()
endif()

# --- The whole single-SM GPU (spec 2/4/5/6/7/8): sm_top ----------------------
# sm_outer_cluster + the four dispatch shims + copy_mem_smem_cluster +
# tensor_core_cluster: the full composition, wires only apart from the three
# folds (the 4.3 parity pair, the gather release, the outstanding-counter
# reductions). Registered as one self-contained appended block (L0 gate + the
# structural smoke TB in both X modes), the cluster convention. Storage is the
# members': 72 M10K in the outer loop plus the SFU image, 135 M10K in the
# copy/memory/scratchpad cluster, TMEM's slices, the reconvergence stacks' 56
# MLABs and the multiply/SFU/array DSP paths.
if(BUILD_TESTS)
    add_rtl_unit(NAME sm_top TOP sm_top FLIST sm_top.f)
endif()

# --- The grid-barrier join (spec 4.9.1): gbar_sync_node ----------------------
# The AND over per-SM ready-or-retired and the registered release broadcast --
# the whole of soc_top's cross-SM logic. Registered as one self-contained
# appended block (L0 gate + the smoke TB in both X modes), the unit convention.
if(BUILD_TESTS)
    add_rtl_unit(NAME gbar_sync_node TOP gbar_sync_node FLIST gbar_sync_node.f)
    # A wider join changes the reduction, the sticky re-arm record and the
    # guard's bound together, so that elaboration path must stay clean too.
    add_rtl_unit(NAME gbar_sync_node_eight TOP gbar_sync_node
                 FLIST gbar_sync_node.f VFLAGS -GNUM_SMS=8)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # SMOKE coverage only (rtl/CLAUDE.md's settle-first rule -- the grid
    # barrier is inside its exploration window): the expectations are
    # hand-derived from spec 4.9.1 and the module header, never from the DUT
    # and never from the simulator. The full ladder (directed L1 + SVA, L2
    # replay, L3 lockstep against the sim's epoch rotation) is owed at settle.
    # Both X modes (rule 5).
    rtl_read_filelist(_GBAR_FILES gbar_sync_node.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_gbar tb_rtl_gbar_sync_node_x${xmode})
        add_executable(${_tb_gbar} tb/gbar_sync_node/tb_gbar_sync_node.cpp)
        target_link_libraries(${_tb_gbar} PRIVATE catch_main)
        verilate(${_tb_gbar}
                 SOURCES ${_GBAR_FILES}
                 TOP_MODULE gbar_sync_node
                 PREFIX Vgbar_sync_node
                 VERILATOR_ARGS -Wall --assert -GNUM_SMS=2
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_gbar_sync_node_x${xmode} COMMAND ${_tb_gbar})
    endforeach()
endif()

# --- The control-plane register chain: ctrl_pipe -----------------------------
# The DEPTH-rank synchronously-reset register chain every die-crossing
# control signal rides in soc_top (rtl/common/). L0 at DEPTH 1 and 3 plus a
# directed TB (latency exact, reset clears every rank, ordering preserved),
# both X modes.
if(BUILD_TESTS)
    add_rtl_unit(NAME ctrl_pipe TOP ctrl_pipe FLIST ctrl_pipe.f)
    add_rtl_unit(NAME ctrl_pipe_three TOP ctrl_pipe FLIST ctrl_pipe.f
                 VFLAGS -GDEPTH=3 -GWIDTH=40)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    rtl_read_filelist(_CTLP_FILES ctrl_pipe.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_ctlp tb_rtl_ctrl_pipe_x${xmode})
        add_executable(${_tb_ctlp} tb/ctrl_pipe/tb_ctrl_pipe.cpp)
        target_link_libraries(${_tb_ctlp} PRIVATE catch_main)
        verilate(${_tb_ctlp}
                 SOURCES ${_CTLP_FILES}
                 TOP_MODULE ctrl_pipe
                 PREFIX Vctrl_pipe
                 VERILATOR_ARGS -Wall --assert -GWIDTH=16 -GDEPTH=3
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_ctrl_pipe_x${xmode} COMMAND ${_tb_ctlp})
    endforeach()
endif()

# --- The per-SM pipelined port link (spec 6.8): mem_port_link ---------------
# The register ranks between each SM and its splitter: STAGES flops per
# direction, a registered stop in place of the seam's combinational
# waitrequest, and the far end's command FIFO that absorbs the round trip.
# Registered as one self-contained block (L0 gates at the default, the
# single-stage and a deeper elaboration, plus the directed TB in both X
# modes), the unit convention.
if(BUILD_TESTS)
    add_rtl_unit(NAME mem_port_link TOP mem_port_link FLIST mem_port_link.f)
    add_rtl_unit(NAME mem_port_link_one_stage TOP mem_port_link
                 FLIST mem_port_link.f VFLAGS -GSTAGES=1 -GFIFO_DEPTH=8 -GSTOP_AT=4)
    add_rtl_unit(NAME mem_port_link_three_stage TOP mem_port_link
                 FLIST mem_port_link.f VFLAGS -GSTAGES=3 -GSTOP_AT=8)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # Every expectation is hand-derived from the module header's latency and
    # headroom claims and from spec 5.6.1, never read off the DUT. The
    # fifo_mlab checker is bound in: the link's FIFO sees the stale-stop
    # occupancy profile no other instance produces. Both X modes (rule 5).
    set(LINK_SVA
        ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_mlab_sva.sv
        ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_mlab_bind.sv)
    rtl_read_filelist(_LINK_FILES mem_port_link.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_link tb_rtl_mem_port_link_x${xmode})
        add_executable(${_tb_link} tb/mem_port_link/tb_mem_port_link.cpp)
        target_link_libraries(${_tb_link} PRIVATE catch_main)
        target_include_directories(${_tb_link} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
        verilate(${_tb_link}
                 SOURCES ${_LINK_FILES} ${LINK_SVA}
                 TOP_MODULE mem_port_link
                 PREFIX Vmem_port_link
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_mem_port_link_x${xmode} COMMAND ${_tb_link})
    endforeach()
endif()

# --- The per-SM port splitter (spec 6.8): mem_port_splitter -----------------
# The 1:C external-memory splitter at soc_top's port seam: address-decoded
# burst routing across C Avalon-MM channel planes plus the reorder core that
# restores read-issue order before the SM's transport can see a beat.
# Registered as one self-contained appended block (L0 gate + the directed smoke
# TB in both X modes), the unit convention.
if(BUILD_TESTS)
    add_rtl_unit(NAME mem_port_splitter TOP mem_port_splitter
                 FLIST mem_port_splitter.f)
    # The degenerate single-channel build folds the decode to a constant and
    # takes a different elaboration path, so it must stay lint-clean too.
    add_rtl_unit(NAME mem_port_splitter_one_channel TOP mem_port_splitter
                 FLIST mem_port_splitter.f VFLAGS -GNUM_CHANNELS=1)
    # The wide build moves the index width, the one-hot decode and the
    # completion popcount together.
    add_rtl_unit(NAME mem_port_splitter_eight TOP mem_port_splitter
                 FLIST mem_port_splitter.f
                 VFLAGS -GNUM_CHANNELS=8 -GCH_SEL_LSB=12)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # The bring-up smoke sweep, kept beside the directed suite below. Every
    # expectation is hand-derived from spec 5.6.1, 6.8 and the module's stated
    # invariants I1-I4, never read off the DUT and never off the simulator; the
    # module has no sim counterpart at all. Both X modes (rule 5).
    #
    # The SVA checker is bound in here too: the smoke's storm-mode slave models
    # reach latency skews the directed scenarios do not, and every property in
    # the checker is an every-cycle invariant that should hold under them.
    set(SPLITTER_SVA
        ${CMAKE_CURRENT_SOURCE_DIR}/formal/mem_port_splitter_sva.sv
        ${CMAKE_CURRENT_SOURCE_DIR}/formal/mem_port_splitter_bind.sv
        ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_sva.sv
        ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_reg_bind.sv
        ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_ram_sva.sv
        ${CMAKE_CURRENT_SOURCE_DIR}/formal/fifo_ram_bind.sv)
    rtl_read_filelist(_SPLIT_FILES mem_port_splitter.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_split tb_rtl_mem_port_splitter_x${xmode})
        add_executable(${_tb_split} tb/mem_port_splitter/tb_mem_port_splitter.cpp)
        target_link_libraries(${_tb_split} PRIVATE catch_main)
        target_include_directories(${_tb_split} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
        # CH_SEL_LSB=7 is the tightest legal map (one line per stripe), which
        # is what makes a short directed stimulus span all four channels.
        verilate(${_tb_split}
                 SOURCES ${_SPLIT_FILES} ${SPLITTER_SVA}
                 TOP_MODULE mem_port_splitter
                 PREFIX Vmem_port_splitter
                 VERILATOR_ARGS -Wall --assert -GNUM_CHANNELS=4 -GCH_SEL_LSB=7
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_mem_port_splitter_x${xmode} COMMAND ${_tb_split})
    endforeach()

    # The directed L1 suite for the settled splitter: the claims the smoke
    # sweep only checked as streams -- the presenter's cut-through latency and
    # its work-conserving rate stated against absolute cycles, a younger read
    # on a fast channel held behind an older ticket, a stalled channel that
    # holds its command without blocking another, the admission gate walked to
    # its bound with reads still flowing past it, and the guaranteed-accept
    # worst case (MAX_READ_IDS-1 lines buffered in ONE beat FIFO). The bench
    # additionally checks up_waitrequest, the staged command, routing and
    # `idle` as equalities on EVERY cycle of every scenario.
    #
    # Two elaborations in one binary: the four-channel soc shape and the
    # degenerate single-channel build the parameter list declares legal, whose
    # decode folds to a constant and whose reorder core never reorders. The SVA
    # checker is bound into both. Both X modes (rule 5).
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_splitd tb_rtl_mem_port_splitter_directed_x${xmode})
        add_executable(${_tb_splitd}
                       tb/mem_port_splitter/tb_mem_port_splitter_directed.cpp)
        target_link_libraries(${_tb_splitd} PRIVATE catch_main)
        target_include_directories(${_tb_splitd} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_port_splitter)
        verilate(${_tb_splitd}
                 SOURCES ${_SPLIT_FILES} ${SPLITTER_SVA}
                 TOP_MODULE mem_port_splitter
                 PREFIX Vmem_port_splitter
                 VERILATOR_ARGS -Wall --assert -GNUM_CHANNELS=4 -GCH_SEL_LSB=7
                                --x-assign ${xmode} --x-initial ${xmode})
        verilate(${_tb_splitd}
                 SOURCES ${_SPLIT_FILES} ${SPLITTER_SVA}
                 TOP_MODULE mem_port_splitter
                 PREFIX Vmem_port_splitter_one
                 VERILATOR_ARGS -Wall --assert -GNUM_CHANNELS=1 -GCH_SEL_LSB=7
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_mem_port_splitter_directed_x${xmode}
                 COMMAND ${_tb_splitd})
    endforeach()

    # The L1 mutation gate. Each arm builds a deliberately broken copy of the
    # unit (tb/mem_port_splitter/mutants/) against the SAME scenarios and
    # requires the named one to FAIL -- without these, a suite that checked
    # nothing would look exactly like a suite that checked everything. No SVA is
    # bound in: the question is whether the SCENARIO catches the defect, and a
    # bound property aborting first would not answer it.
    set(SPLITTER_MUT_FILES ${_SPLIT_FILES})
    list(REMOVE_ITEM SPLITTER_MUT_FILES
         ${CMAKE_CURRENT_SOURCE_DIR}/core/mem_port_splitter.sv)
    list(APPEND SPLITTER_MUT_FILES
         ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_port_splitter/mutants/mem_port_splitter_mut.sv)
    # Each arm names the scenario that expresses its own clause. NO_WR_HOLD,
    # ADMIT_EVERY_BEAT and IDLE_NO_WR share the gate scenario, one clause each:
    # it is the only place completions are withheld, which is what makes the
    # bound, the counted quantity and the drain term observable at all.
    set(SPLITTER_MUTATIONS CH_DECODE_SHIFT SKID_ROOM_ANY NO_WR_HOLD
                           ADMIT_EVERY_BEAT PRESENT_ANY_CHANNEL
                           TICKET_POP_EARLY IDLE_NO_WR)
    set(SPLITTER_MUT_SCENARIOS
        "MemPortSplitter: a stalled channel holds its command and never blocks another channel (mutant)"
        "MemPortSplitter: a stalled channel holds its command and never blocks another channel (mutant)"
        "MemPortSplitter: the write-admission gate holds only a new burst at the bound and never a read (mutant)"
        "MemPortSplitter: the write-admission gate holds only a new burst at the bound and never a read (mutant)"
        "MemPortSplitter: a later read on a fast channel never overtakes an older one (mutant)"
        "MemPortSplitter: forty-four beats buffered on one channel behind an older ticket are all presented in order (mutant)"
        "MemPortSplitter: the write-admission gate holds only a new burst at the bound and never a read (mutant)")
    list(LENGTH SPLITTER_MUTATIONS _split_mut_n)
    math(EXPR _split_mut_last "${_split_mut_n} - 1")
    foreach(_i RANGE ${_split_mut_last})
        list(GET SPLITTER_MUTATIONS ${_i} _mut)
        list(GET SPLITTER_MUT_SCENARIOS ${_i} _scenario)
        string(TOLOWER ${_mut} _mut_lc)
        set(_tb tb_rtl_mem_port_splitter_mut_${_mut_lc})
        add_executable(${_tb} tb/mem_port_splitter/tb_mem_port_splitter_mutant.cpp)
        target_link_libraries(${_tb} PRIVATE catch_main)
        target_include_directories(${_tb} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_port_splitter)
        verilate(${_tb}
                 SOURCES ${SPLITTER_MUT_FILES}
                 TOP_MODULE mem_port_splitter_mut
                 PREFIX Vmem_port_splitter_mut
                 VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS} -DMUT_${_mut}
                                -GNUM_CHANNELS=4 -GCH_SEL_LSB=7)
        add_test(NAME rtl_tb_mem_port_splitter_mutate_${_mut_lc}
                 COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tb/tensor_cmd_fe/expect_tb_failure.sh
                         $<TARGET_FILE:${_tb}> ${_scenario})
    endforeach()

    # The mutants' baseline: the same copy with NO mutation define, which is
    # behaviorally the unit. It must PASS the same scenarios -- otherwise a
    # mutation arm's failure could be copy drift rather than the defect the arm
    # exists to inject, and every expect-fail above would be vacuous.
    add_executable(tb_rtl_mem_port_splitter_mut_baseline
                   tb/mem_port_splitter/tb_mem_port_splitter_mutant.cpp)
    target_link_libraries(tb_rtl_mem_port_splitter_mut_baseline PRIVATE catch_main)
    target_include_directories(tb_rtl_mem_port_splitter_mut_baseline PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common
        ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_port_splitter)
    verilate(tb_rtl_mem_port_splitter_mut_baseline
             SOURCES ${SPLITTER_MUT_FILES}
             TOP_MODULE mem_port_splitter_mut
             PREFIX Vmem_port_splitter_mut
             VERILATOR_ARGS -Wall ${RTL_MUT_WAIVERS}
                            -GNUM_CHANNELS=4 -GCH_SEL_LSB=7)
    add_test(NAME rtl_tb_mem_port_splitter_mutant_baseline
             COMMAND tb_rtl_mem_port_splitter_mut_baseline)
endif()

# soc_top: NUM_SMS complete sm_top instances plus the spec 4.9.1 grid-barrier
# sync node and one mem_port_splitter per SM (its only non-wire logic), with
# NUM_CHANNELS external Avalon-MM port planes per SM (no interconnect between
# SMs -- the multi-SM memory topology is static per-SM channel assignment).
# L0 gate here; the harness and smoke live under rtl/harness/soc_top and
# rtl/tb/soc_top_harness.
if(BUILD_TESTS)
    add_rtl_unit(NAME soc_top TOP soc_top FLIST soc_top.f)
    # The single-channel machine drops the splitter's decode to a constant and
    # is the A/B sanity shape, so it must stay lint-clean too.
    add_rtl_unit(NAME soc_top_one_channel TOP soc_top FLIST soc_top.f
                 VFLAGS -GNUM_CHANNELS=1)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # STRUCTURAL SMOKE only (rtl/CLAUDE.md's settle-first rule -- every member
    # is inside its own exploration window and this node opens one of its own).
    # The TB proves the composition is WIRED: reset idles every member, the
    # three host load ports and the launch pulse reach the units they name, a
    # real RV32 program runs to 6.5's all-inactive condition, and the Avalon
    # master stays asleep on programs that execute no memory operation. The
    # behavioural ladder -- loads, stores, shared-memory ops, CPASYNC and TMMA
    # through the shims -- belongs to the harness phase, and the full rungs
    # (directed L1 + SVA, L2 replay, L3 lockstep) are owed once the members
    # settle. Both X modes (rule 5).
    rtl_read_filelist(_SM_TOP_FILES sm_top.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_smt tb_rtl_sm_top_x${xmode})
        add_executable(${_tb_smt} tb/sm_top/tb_sm_top.cpp)
        target_link_libraries(${_tb_smt} PRIVATE catch_main)
        target_include_directories(${_tb_smt} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/dispatch_common
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/fetch_common)
        verilate(${_tb_smt}
                 SOURCES ${_SM_TOP_FILES}
                 TOP_MODULE sm_top
                 PREFIX Vsm_top
                 VERILATOR_ARGS -Wall --assert
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_sm_top_x${xmode} COMMAND ${_tb_smt})
    endforeach()
endif()

# --- The F2 memory path (spec 5.6.2): avl_axi3_bridge and its CDC members ---
# The per-channel Avalon->AXI3 adapter below mem_port_splitter's channel
# planes, plus the two new tree members it forces: the dual-clock RAM wrapper
# (prim_ram_sdp_dc) and the Gray-pointer async FIFO (fifo_async) with its
# sync_2ff crossings. Fit home is the Vivado xcku5p flow (the multi-SM tree);
# none of these enter the single-SM Cyclone V build.
if(BUILD_TESTS)
    add_rtl_unit(NAME prim_ram_sdp_dc TOP prim_ram_sdp_dc
                 FLIST prim_ram_sdp_dc.f)
    add_rtl_unit(NAME sync_2ff TOP sync_2ff FLIST sync_2ff.f)
    add_rtl_unit(NAME fifo_async TOP fifo_async FLIST fifo_async.f)
    # The narrowest consumer shape (the B-event crossing: WIDTH=1) takes the
    # degenerate-width elaboration paths, so it must stay lint-clean too.
    add_rtl_unit(NAME fifo_async_narrow TOP fifo_async FLIST fifo_async.f
                 VFLAGS -GWIDTH=1 -GDEPTH=16)
    # The deployment shape (slice remap on, 34-bit AXI addresses).
    add_rtl_unit(NAME avl_axi3_bridge TOP avl_axi3_bridge
                 FLIST avl_axi3_bridge.f)
    # The local-harness shape: zero-extended passthrough addressing (the
    # remap generate arm folds away; the slice ports become the unused sink).
    add_rtl_unit(NAME avl_axi3_bridge_passthru TOP avl_axi3_bridge
                 FLIST avl_axi3_bridge.f VFLAGS -GSLICE_REMAP=0)
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # The bridge's bring-up smoke (rtl/CLAUDE.md's settle-first rule — the
    # unit opens an exploration window; directed L1 + SVA + mutation arms are
    # owed at settle). Every expectation is hand-derived from the module's
    # stated contract A-I1..A-I7 and the AXI3 ordering rules — the unit has no
    # sim counterpart. TWO REAL CLOCKS at the deployment ratio 250:450 (5:9),
    # so the CDC crossings drift through every phase alignment. Built in the
    # passthrough addressing shape (-GSLICE_REMAP=0): the TB's Avalon
    # addresses reach the AXI3 slave model unchanged. Both X modes (rule 5).
    rtl_read_filelist(_BRIDGE_FILES avl_axi3_bridge.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_brg tb_rtl_avl_axi3_bridge_x${xmode})
        add_executable(${_tb_brg} tb/avl_axi3_bridge/tb_avl_axi3_bridge.cpp)
        target_link_libraries(${_tb_brg} PRIVATE catch_main)
        target_include_directories(${_tb_brg} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
        verilate(${_tb_brg}
                 SOURCES ${_BRIDGE_FILES}
                 TOP_MODULE avl_axi3_bridge
                 PREFIX Vavl_axi3_bridge
                 VERILATOR_ARGS -Wall --assert -GSLICE_REMAP=0
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_avl_axi3_bridge_x${xmode} COMMAND ${_tb_brg})
    endforeach()
endif()

# --- The F2 control plane and CL core (spec 6.1-6.8 at soc scope) -----------
# soc_csr (the AXI4-Lite CSR block: launch FSM with the GPR-zero preload
# sweep, the hardware 6.5 all-SMs-DONE join, the first-fault latch, the
# quiesce-gated 6.6 reset), load_bridge (the dma_pcis image-load window), and
# cl_core (the whole CL minus the vendor shell: both control blocks + soc_top
# + NUM_SMS x NUM_CHANNELS avl_axi3_bridge instances). Fit home: Vivado
# xcku5p (none of this enters the Cyclone V build).
if(BUILD_TESTS)
    add_rtl_unit(NAME soc_csr TOP soc_csr FLIST soc_csr.f)
    add_rtl_unit(NAME load_bridge TOP load_bridge FLIST load_bridge.f)
    # The host<->HBM data path: the dma_pcis window demux, the data window
    # itself, and the owner mux on the port it shares with SM 0 channel 0.
    add_rtl_unit(NAME load_router TOP load_router FLIST load_router.f)
    add_rtl_unit(NAME host_data_bridge TOP host_data_bridge
                 FLIST host_data_bridge.f)
    add_rtl_unit(NAME hbm_port_mux TOP hbm_port_mux FLIST hbm_port_mux.f)
    # The deployment shape (slice remap on) and the local-harness shape.
    add_rtl_unit(NAME cl_core TOP cl_core FLIST cl_core.f)
    add_rtl_unit(NAME cl_core_passthru TOP cl_core FLIST cl_core.f
                 VFLAGS -GSLICE_REMAP=0)
    # The deployment elaboration: eight SMs (the committed one-segment-per-SM
    # mapping) and the shell's 16-bit dma_pcis IDs. Every other registration
    # of this top elaborates at two SMs or one, and the window blocks are
    # reflect-only on IDs, so the shape the deployment wrapper instantiates
    # gets its own L0 gate rather than first elaborating inside a vendor
    # build. Lint only — an 8-SM Verilation is a tier-2 cost.
    add_rtl_unit(NAME cl_core_deploy TOP cl_core FLIST cl_core.f
                 VFLAGS -GNUM_SMS=8 -GLD_ID_W=16)

    # The F2 vendor CL wrapper's stub-based lint (rtl/cl/cl_gpu_soc/) needs
    # the aws-fpga HDK sources beside the stubs, so it registers only where a
    # clone exists — AWS_FPGA_REPO_DIR, or the default clone location. The
    # wrapper never enters the Verilator core builds; this lint plus the HDK
    # flow on the build host are its entire gate set (rtl/CLAUDE.md layout
    # note for rtl/cl/).
    if(DEFINED ENV{AWS_FPGA_REPO_DIR})
        set(_aws_fpga_dir "$ENV{AWS_FPGA_REPO_DIR}")
    else()
        set(_aws_fpga_dir "$ENV{HOME}/aws-fpga")
    endif()
    if(EXISTS "${_aws_fpga_dir}/hdk/common/shell_stable/design/interfaces/cl_ports.vh")
        foreach(_cl_sms 8 1)
            add_test(NAME rtl_lint_cl_gpu_soc_sms${_cl_sms}
                     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/cl/cl_gpu_soc/verif/lint.sh
                             -DCL_NUM_SMS=${_cl_sms})
            set_tests_properties(rtl_lint_cl_gpu_soc_sms${_cl_sms} PROPERTIES
                ENVIRONMENT "AWS_FPGA_REPO_DIR=${_aws_fpga_dir}")
        endforeach()
        add_test(NAME rtl_cl_gpu_soc_filelist_fresh
                 COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/cl/cl_gpu_soc/build/scripts/gen_encrypt_tcl.py --check)
    endif()
endif()

if(BUILD_TESTS AND VERILATOR_BIN AND verilator_FOUND)
    # The cl_core lifecycle smoke (settle-first: the node opens its own
    # exploration window). Drives the composition EXACTLY AS THE HOST WILL —
    # ocl CSR pokes, dma_pcis load bursts, results from the AXI3 slaves' one
    # shared store — and its headline arm is FIVE LAUNCHES ON ONE POWERED-UP
    # INSTANCE (reset-path relaunch, GPR-zero witness, panic + recovery), with
    # the START-from-DONE relaunch and the panic halt of the non-faulting SMs
    # in arms of their own, the capability
    # no fresh-instance-per-launch path could express. Two real clocks at the
    # 5:9 deployment ratio; CH_SEL_LSB=12 so ordinary kernels span channels
    # (the soc-harness precedent); passthrough addressing. Both X modes.
    rtl_read_filelist(_CLCORE_FILES cl_core.f)
    foreach(xmode IN ITEMS 0 unique)
        set(_tb_clc tb_rtl_cl_core_x${xmode})
        add_executable(${_tb_clc} tb/cl_core/tb_cl_core.cpp)
        target_link_libraries(${_tb_clc} PRIVATE catch_main)
        target_include_directories(${_tb_clc} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tb/mem_common)
        # The .vlt makes the per-SM issue-pop plane and the CSR's issue
        # inhibit readable in this build alone, for the panic-halt arm --
        # nothing under rtl/core/ changes (see the file's own header).
        verilate(${_tb_clc}
                 SOURCES ${_CLCORE_FILES}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tb/cl_core/cl_core_probe.vlt
                 TOP_MODULE cl_core
                 PREFIX Vcl_core
                 VERILATOR_ARGS -Wall --assert
                                -GSLICE_REMAP=0 -GCH_SEL_LSB=12
                                --x-assign ${xmode} --x-initial ${xmode})
        add_test(NAME rtl_tb_cl_core_x${xmode} COMMAND ${_tb_clc})
    endforeach()
endif()
