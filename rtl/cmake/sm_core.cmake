# The SM pipeline: front end (spec 4.1-4.2), issue (4.3, 8), the
# issue-to-writeback spine and execution units (4.4-4.7), divergence (2.6),
# the dispatch shims, and the compositions up to sm_top.

rtl_units(gprf_file opcol wb_arbiter opcol_wb_cluster
          alu_unit multiply_unit divide_unit sfu_unit
          scoreboard reconv_stack warp_scheduler issue_cluster
          instr_buffer decode_unit decode_cluster instr_mem fetch_unit
          frontend_cluster
          lsu_dispatch smem_front tensor_dispatch copy_dispatch
          sm_outer_cluster sm_top)
# The composition fans the freeze out one replica per consumer.
rtl_unit_variant(wb_arbiter_repl wb_arbiter -GSTALL_REPL=3)
# At DEPTH 4 the two-deep flop cache's address guards bite.
rtl_unit_variant(reconv_stack_shallow reconv_stack -GDEPTH=4)
# The buffer-depth floor, where the in-flight-two eligibility bit is forced off.
rtl_unit_variant(fetch_unit_depth2 fetch_unit -GIB_DEPTH=2)
# A 4-lane AGEN cadence doubles the shift chain.
rtl_unit_variant(smem_front_narrow_beat smem_front -GBEAT_LANES=4)
# The whole SM off its default geometry: a shallow tensor FIFO, and the single
# writeback-stall replica, the other legal STALL_REPL. NUM_WARPS is fixed by
# the packages, whose elaboration guards reject a top-level override.
rtl_unit_variant(sm_top_tensor_fifo_depth8 sm_top -GTENSOR_FIFO_DEPTH=8)
rtl_unit_variant(sm_top_stall_repl1 sm_top -GSTALL_REPL=1)

if(NOT RTL_TBS)
    return()
endif()

# SMOKE coverage only, unless noted: every expectation is hand-derived from
# the spec sections the unit implements, never read off the DUT or the
# simulator.
foreach(_unit IN ITEMS gprf_file opcol wb_arbiter opcol_wb_cluster
                       alu_unit multiply_unit divide_unit scoreboard reconv_stack
                       lsu_dispatch tensor_dispatch copy_dispatch)
    add_rtl_tb(${_unit} INCLUDES dispatch_common ASSERT)
endforeach()
add_rtl_tb(smem_front INCLUDES smem_common ASSERT)
# The whole replica bank is compared against its one expected bit.
add_rtl_tb(wb_arbiter_repl SRC tb/wb_arbiter/tb_wb_arbiter.cpp FLIST wb_arbiter.f
           PREFIX Vwb_arbiter_r3 DEFS WB_TB_STALL_REPL=3 INCLUDES dispatch_common
           ASSERT ARGS -GSTALL_REPL=3)
# Both lane shapes; the arms must not share a verilate() prefix directory.
foreach(_nl IN ITEMS 2 4)
    add_rtl_tb(sfu_unit_l${_nl} SRC tb/sfu_unit/tb_sfu_unit.cpp FLIST sfu_unit.f
               DEFS SFU_TB_NUM_LANES=${_nl} INCLUDES dispatch_common
               ASSERT ARGS -GNUM_LANES=${_nl})
endforeach()

# The DUT is the scheduler + scoreboard pair, wired by the TB-only node
# tb/warp_scheduler/ws_sb_pair.sv.
rtl_read_filelist(_ws_pair_files warp_scheduler.f)
rtl_read_filelist(_sb_files scoreboard.f)
foreach(_f IN LISTS _sb_files)
    if(NOT _f IN_LIST _ws_pair_files)
        list(APPEND _ws_pair_files ${_f})
    endif()
endforeach()
add_rtl_tb(warp_scheduler VSRC ${_ws_pair_files} EXTRA tb/warp_scheduler/ws_sb_pair.sv
           TOP ws_sb_pair INCLUDES dispatch_common issue_common ASSERT)
add_rtl_tb(issue_cluster INCLUDES dispatch_common issue_common ASSERT)
add_rtl_tb(instr_buffer INCLUDES dispatch_common issue_common ASSERT)

# Decode is tested through decode_cluster. decode_equiv compares its decode map
# against gpu_sim::Decoder over random words and the built kernel images
# (DECODE_EQUIV_CORPUS_DIR overrides where); [.long] and [.exhaustive] are
# hidden cases, never default gates.
add_rtl_tb(decode_unit FLIST decode_cluster.f INCLUDES dispatch_common issue_common ASSERT)
add_rtl_tb(decode_equiv FLIST decode_cluster.f SIM INCLUDES dispatch_common issue_common
           DEFS DECODE_EQUIV_CORPUS_DIR_DEFAULT="${CMAKE_BINARY_DIR}/tests" ASSERT)
add_rtl_tb(instr_mem ASSERT)

# Two fetch tops: decode's backpressure hold is unreachable inside the
# composition, so it is driven at the unit top. The directed L1 suite (with
# its SVA) runs at the depth floor, the default and a depth above both
# in-flight sources. The L3 lockstep is in tb/lockstep.
add_rtl_tb(fetch_unit INCLUDES fetch_common ASSERT)
add_rtl_tb(frontend_cluster INCLUDES dispatch_common fetch_common issue_common ASSERT)
foreach(_d IN ITEMS 2 3 4)
    add_rtl_tb(fetch_unit_l1_d${_d} SRC tb/fetch_unit_l1/tb_fetch_unit_l1.cpp
               FLIST fetch_unit.f SVA fetch_unit DEFS FETCH_L1_IB_DEPTH=${_d}
               INCLUDES fetch_common ASSERT ARGS -GIB_DEPTH=${_d})
endforeach()

# The closed fetch-to-writeback loop running real RV32 programs, and the whole
# SM's structural smoke (reset, the host load ports, a program to 6.5's
# all-inactive condition).
add_rtl_tb(sm_outer_cluster INCLUDES dispatch_common fetch_common issue_common ASSERT)
add_rtl_tb(sm_top INCLUDES dispatch_common fetch_common ASSERT)
