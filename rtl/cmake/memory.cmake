# The global-memory path: the bus wrapper and transport (spec 5.6.1), the L1
# (spec 5.3), the LSU front end (spec 5.1-5.2.1) and the copy engine (2.7).

rtl_units(mem_bus_wrapper lsu_mem_if lsu_mem_cluster
          l1_bank_array l1_data_array l1_tag_array l1_mshr l1_fill_skid
          l1_pin_file lsu_l1 l1_cluster
          lsu_agen lsu_addr_fifo lsu_coalescer lsu_gather_file lsu_cluster
          copy_engine copy_mem_smem_cluster)
# Each variant is a distinct elaboration path. The data array's two are the
# sim's one-beat and unbanked regression anchors.
rtl_unit_variant(l1_data_array_one_beat l1_data_array -GBEAT_LANES=32 -GBANKED=0)
rtl_unit_variant(l1_data_array_unbanked l1_data_array -GBANKED=0)
rtl_unit_variant(l1_mshr_eight l1_mshr -GNUM_MSHRS=8)
rtl_unit_variant(l1_fill_skid_eight l1_fill_skid -GNUM_MSHRS=8)
rtl_unit_variant(l1_pin_file_small l1_pin_file -GLINES=64)
rtl_unit_variant(lsu_l1_eight lsu_l1 -GNUM_MSHRS=8)
# BEAT_LANES and LINE_BEATS move together: one install run is one line.
rtl_unit_variant(lsu_l1_wide_beat lsu_l1 -GBEAT_LANES=16 -GLINE_BEATS=2)
rtl_unit_variant(l1_cluster_eight l1_cluster -GNUM_MSHRS=8)
rtl_unit_variant(l1_cluster_512 l1_cluster -GLINES=512)
# WARP_W must be log2(NUM_WARPS) (each unit's elaboration guard).
rtl_unit_variant(lsu_gather_file_four lsu_gather_file -GNUM_WARPS=4 -GWARP_W=2 -GENTRIES=2)
rtl_unit_variant(lsu_cluster_four_warp lsu_cluster -GNUM_WARPS=4 -GWARP_W=2)
rtl_unit_variant(lsu_cluster_deep_fifo lsu_cluster -GFIFO_ENTRIES=8)
rtl_unit_variant(lsu_agen_wide_beat lsu_agen -GBEAT_LANES=16)
rtl_unit_variant(lsu_addr_fifo_wide_beat lsu_addr_fifo -GBEAT_LANES=16)
rtl_unit_variant(lsu_addr_fifo_deep lsu_addr_fifo -GENTRIES=8)
# The single-port scratchpad fallback (spec 5.7, shared_mem_dual_port = false).
rtl_unit_variant(copy_engine_single_port copy_engine -GSINGLE_PORT=1)
rtl_unit_variant(copy_engine_shallow_fifo copy_engine -GFIFO_DEPTH=4)
rtl_unit_variant(copy_mem_smem_cluster_shallow copy_mem_smem_cluster -GCOPY_FIFO_DEPTH=4)

if(NOT RTL_TBS)
    return()
endif()

# The bus wrapper has no sim counterpart: its reference is spec 5.6.1 through
# the tb/mem_common/ Avalon slave model. The smoke sweep checks it as streams,
# the directed suite as cycle equalities.
add_rtl_tb(mem_bus_wrapper INCLUDES mem_common)
add_rtl_tb(mem_bus_wrapper_directed ASSERT
           SRC tb/mem_bus_wrapper/tb_mem_bus_wrapper_directed.cpp FLIST mem_bus_wrapper.f
           SVA mem_bus_wrapper fifo_reg INCLUDES mem_common mem_bus_wrapper)
# Each arm names the scenario that expresses its own clause. The first three
# share the only scenario that holds a command under a permanent waitrequest
# and moves things underneath it, which is where all three become visible.
add_rtl_mutation_gate(mem_bus_wrapper SUITE MemBusWrapper
    INCLUDES mem_common mem_bus_wrapper ARMS
    "STALL_WRITE_ONLY|a command in flight holds the engine and parks the write bus"
    "ADDR_LIVE|a command in flight holds the engine and parks the write bus"
    "WDATA_UNQUALIFIED|a command in flight holds the engine and parks the write bus"
    "BE_ALL_ONES|a write burst is four masked beats and no completion"
    "BEAT_TAKEN_IGNORES_STALL|a refused write beat is held rather than lost"
    "RESP_LINE_ONLY|each read beat is presented the cycle after it returns"
    "RESP_LEAD_ONE|response timing counts beats rather than cycles"
    "ID_AT_ISSUE|twelve reads outstanding return in issue order")

# The transport's DUT is the composed lsu_mem_cluster: its client face only
# means anything against a real bus.
add_rtl_tb(lsu_mem_if FLIST lsu_mem_cluster.f INCLUDES mem_common)
add_rtl_tb(lsu_mem_if_directed ASSERT
           SRC tb/lsu_mem_if/tb_lsu_mem_if_directed.cpp FLIST lsu_mem_cluster.f
           SVA lsu_mem_if mem_bus_wrapper fifo_reg INCLUDES mem_common lsu_mem_if)
# The mutant composition node selects the mutant transport under the real bus
# wrapper when MUT_TRANSPORT is defined. WR_PUSH_IGNORES_STALL and BEAT_STATIC
# share the one scenario streaming masked records under back-pressure.
add_rtl_mutation_gate(lsu_mem_if SUITE LsuMemIf
    FLIST lsu_mem_cluster.f TOP lsu_mem_cluster_mut MUTANTS lsu_mem_if lsu_mem_cluster
    DEFINES MUT_TRANSPORT INCLUDES mem_common lsu_mem_if ARMS
    "WRITES_OVER_READS|a read staged with a write wins the command channel"
    "VERDICT_SURVIVES_POP|a read staged with a write wins the command channel"
    "PREEMPT_IN_FLIGHT|a read never preempts a burst in flight"
    "WR_PUSH_IGNORES_STALL|the write queue's capacity and each record's own beats at the bus"
    "BEAT_STATIC|the write queue's capacity and each record's own beats at the bus"
    "META_ADDR_LIVE|a mixed storm holds the completion pairing and the bus write order"
    "SLOT_STAGED_LOW|twelve reads staged on consecutive cycles are all taken"
    "FILL_STICKY|fill beats are presented once while the metadata head waits")
if(Python3_Interpreter_FOUND)
    add_test(NAME rtl_mutant_drift_lsu_mem_cluster
             COMMAND ${Python3_EXECUTABLE} ${RTL_ROOT}/tb/mutant_drift_guard.py
                     --unit lsu_mem_cluster
                     --core ${RTL_ROOT}/core/lsu_mem_cluster.sv
                     --mutant ${RTL_ROOT}/tb/lsu_mem_if/mutants/lsu_mem_cluster_mut.sv)
    rtl_label(rtl_mut rtl_mutant_drift_lsu_mem_cluster)
endif()

# The L1 and the LSU front end: SMOKE coverage only, each against a
# self-contained reference model that never reads the DUT. The data array runs
# three shapes off one source: shipped, one-beat and unbanked, the last being
# the schedule anchor where every scenario must run at exactly N = BEATS.
add_rtl_tb(l1_data_array INCLUDES l1_common)
add_rtl_tb(l1_data_array_one_beat SRC tb/l1_data_array/tb_l1_data_array.cpp
           FLIST l1_data_array.f PREFIX Vl1_data_array_ob DEFS L1_TB_ONE_BEAT=1
           INCLUDES l1_common ARGS -GBEAT_LANES=32 -GBANKED=0)
add_rtl_tb(l1_data_array_unbanked SRC tb/l1_data_array/tb_l1_data_array.cpp
           FLIST l1_data_array.f PREFIX Vl1_data_array_ub DEFS L1_TB_UNBANKED=1
           INCLUDES l1_common ARGS -GBANKED=0)
foreach(_unit IN ITEMS l1_tag_array l1_mshr l1_pin_file l1_fill_skid
                       lsu_gather_file lsu_agen lsu_coalescer)
    add_rtl_tb(${_unit})
endforeach()
add_rtl_tb(lsu_l1 INCLUDES l1_common)
# The whole cache against a flat byte-array reference: data, not cycle counts.
add_rtl_tb(l1_cluster INCLUDES mem_common l1_common)
# The queue verilates lsu_agen beside itself to test the pair's entry
# accounting, where the AGEN's steady state is the off-by-one case.
foreach(xmode IN ITEMS 0 unique)
    set(_tb tb_rtl_lsu_addr_fifo_x${xmode})
    rtl_tb_executable(${_tb} SRC tb/lsu_addr_fifo/tb_lsu_addr_fifo.cpp)
    rtl_tb_model(${_tb} ${xmode} FLIST lsu_addr_fifo.f)
    rtl_tb_model(${_tb} ${xmode} FLIST lsu_agen.f)
    add_test(NAME rtl_tb_lsu_addr_fifo_x${xmode} COMMAND ${_tb})
    rtl_label(rtl_l1 rtl_tb_lsu_addr_fifo_x${xmode})
endforeach()
# The composed LSU end to end against an architectural machine (spec 5.1-5.3).
add_rtl_tb(lsu_cluster INCLUDES mem_common)

# The copy path: SMOKE coverage only, against the descriptor expanded by hand
# from spec 2.7.2 / 4.6.2 / 5.7. The composed cluster reads the scratchpad back
# through its own SIMT load port; COPY_CLUSTER_SWEEP_SEED overrides its soak.
add_rtl_tb(copy_engine INCLUDES copy_common smem_common ASSERT)
add_rtl_tb(copy_mem_smem_cluster INCLUDES copy_common mem_common)
