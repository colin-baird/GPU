# The tensor core (spec 4.6.1) and the shared-memory scratchpad (spec 5.7).

rtl_units(tensor_dpu tensor_array tensor_mem tensor_cmd_fe tensor_stage tensor_seq
          tensor_drain tensor_core_cluster
          smem_bank_array smem_route_detect smem_serial_drain smem_unit
          tensor_smem_cluster)
# The dedicated engine-write form, one parameter from the client form.
rtl_unit_variant(smem_unit_eng_dedicated smem_unit -GENG_WRITE_CLIENT=0)
# The single-bank activation input stage, one parameter from the four-bank default.
rtl_unit_variant(tensor_array_one_bank tensor_array -GA_IN_REPL=1)

if(NOT RTL_TBS)
    return()
endif()

# Oracle TBs against gpu_sim's execute_tmma_tile and FunctionalTensorMemory.
# tb/replay is the shared TB-support include root (stall_pin.h).
add_rtl_tb(tensor_array SIM SVA tensor_array INCLUDES replay ASSERT)
add_rtl_tb(tensor_mem SIM SVA tensor_mem INCLUDES replay ASSERT)

# The orchestrator's four units, each against its contract restated in its TB
# directory, with its bound SVA and its sub-FIFOs' checkers. Each also builds
# a small parameterization that reaches its capacity boundaries in a few
# cycles. DIM is never swept: spec 4.6.1 fixes it at 16.
add_rtl_tb(tensor_cmd_fe SVA tensor_cmd_fe fifo_ram fifo_reg
           INCLUDES fifo_common tensor_cmd_fe ASSERT VARIANTS
           "d128i8|-GDEPTH=128 -GINFLIGHT_DEPTH=8" "d5i4|-GDEPTH=5 -GINFLIGHT_DEPTH=4")
add_rtl_mutation_gate(tensor_cmd_fe SUITE TensorCmdFe
    INCLUDES fifo_common tensor_cmd_fe ARGS -GDEPTH=128 -GINFLIGHT_DEPTH=8 ARMS
    "TMEMZ_FASTPATH|completions leave in arrival order"
    "COMP_IDENTITY_AT_TAKE|completions leave in arrival order"
    "COMP_NO_FREEZE|a frozen cycle neither accepts nor retires"
    "COMP_REGISTERED|completions leave in arrival order"
    "SIZE_ON_TAKE|occupancy accessors span both queues")

add_rtl_tb(tensor_stage SIM SVA tensor_stage fifo_reg
           INCLUDES fifo_common tensor_cmd_fe tensor_stage replay ASSERT VARIANTS
           "s2a12|-GSLOTS=2 -GADMIT_DEPTH=12" "s4a10|-GSLOTS=4 -GADMIT_DEPTH=10")
add_rtl_mutation_gate(tensor_stage SUITE TensorStage SIM
    INCLUDES fifo_common tensor_cmd_fe tensor_stage replay
    ARGS -GSLOTS=2 -GADMIT_DEPTH=12 ARMS
    "FILL_A_FIRST|a fill walks B then A ascending"
    "FILL_DESCENDING|a fill walks B then A ascending"
    "FIRST_READ_ON_DECIDE|a fill walks B then A ascending"
    "DECIDE_ON_IDLE|mixed traffic under backpressure and freezes"
    "SWIZZLE_IDENTITY|read-out undoes the intra-tile row swizzle"
    "KEY_NOT_STAGED|read-out undoes the intra-tile row swizzle"
    "READY_EARLY|the start gate opens at fill start plus fetch cycles"
    "LOOKAHEAD_ONE|the start gate opens at fill start plus fetch cycles"
    "FILL_DURING_BURST|a TMEMLD burst never overlaps a fill"
    "NO_HEAD_BYPASS|each op class is taken when its contract says"
    "ACQUIRE_NO_FREEZE|the read-port grant is held for a fill and released between"
    "REQ_START_GAP_INVERTED|each op class is taken when its contract says"
    "SELECT_ON_PORT_WIRES|the read-out serves a run begun at the tightest lead")

add_rtl_tb(tensor_seq SVA tensor_seq INCLUDES fifo_common tensor_cmd_fe tensor_seq
           ASSERT VARIANTS "s2|-GSLOTS=2" "s4|-GSLOTS=4")
add_rtl_mutation_gate(tensor_seq SUITE TensorSeq
    INCLUDES fifo_common tensor_cmd_fe tensor_seq ARGS -GSLOTS=2 ARMS
    "COMMIT_LEAD_TWO|a tile's beat runs and take hang off its commit"
    "CADENCE_OFF_BY_ONE|back-to-back tiles run at exactly the array dimension"
    "MOVE_CHAINS_ON_CAD|a TMEMZ executes on the prior completion cycle"
    "MOVE_GATE_TIGHT|the head-visibility clamp delays the commit and not the start"
    "DONE_FIXED_LEAD|the head-visibility clamp delays the commit and not the start"
    "RUN_SHORT|a tile's beat runs and take hang off its commit"
    "ACT_OFFSET_TWO|a tile's beat runs and take hang off its commit"
    "TAKE_AT_COMMIT|a tile's beat runs and take hang off its commit"
    "DESC_AT_TAKE|a tile's beat runs and take hang off its commit"
    "DESC_ON_COMMIT_CYCLE|a tile's beat runs and take hang off its commit"
    "TMEMLD_NO_GRANT|a TMEMLD is never taken without the committed grant"
    "TAKE_NO_FREEZE|a frozen cycle is not a cycle"
    "MOVE_COMP_DECREMENT|consecutive moves cost one cycle each"
    "MOVE_CHAIN_AT_S2|consecutive moves cost one cycle each")

add_rtl_tb(tensor_drain SVA tensor_drain fifo_reg INCLUDES fifo_common tensor_drain
           ASSERT VARIANTS "d8|-GDESC_DEPTH=8" "d4|-GDESC_DEPTH=4")
add_rtl_mutation_gate(tensor_drain SUITE TensorDrain
    INCLUDES fifo_common tensor_drain ARGS -GDESC_DEPTH=8 ARMS
    "WALK_OFF_BY_ONE|a tile's accumulate walk lands one row per cycle"
    "ROW_NO_INCREMENT|a tile's accumulate walk lands one row per cycle"
    "LAST_ON_WRONG_BEAT|a tile's accumulate walk lands one row per cycle"
    "SWEEP_12BIT|a folded sweep never aliases onto a live row"
    "MOVE_DONE_AT_C|a TMEMZ drives the overwrite port on its completion cycle"
    "DONE_TMMA_LATE|completions are serialized in arrival order"
    "DONE_EARLY|a tile's accumulate walk lands one row per cycle"
    "PARITY_LOOKAHEAD_TWO|a tile's accumulate walk lands one row per cycle"
    "PARITY_LOOKAHEAD_FOUR|a tile's accumulate walk lands one row per cycle"
    "PARITY_FROM_FOLD|the parity status is clamp-blind"
    "NO_BYPASS|a zero-lead move is served off its own descriptor"
    "WALK_NO_FREEZE|a frozen cycle is not a cycle")

# The scratchpad: SMOKE coverage only. The route and drain TBs link the timing
# model's smem_fixed_mapping_fast_path() and smem_distinct_word_count() as the
# independent statement of the predicate and the step count.
add_rtl_tb(smem_bank_array ASSERT)
add_rtl_tb(smem_route_detect SIM INCLUDES smem_common ASSERT)
add_rtl_tb(smem_serial_drain SIM INCLUDES smem_common ASSERT)
add_rtl_tb(smem_unit SVA fifo_reg INCLUDES fifo_common smem_common ASSERT)

# Only the claims false of either half alone (the read-port grant against a
# SIMT load, operands out of real banks, both bank ports at once). The .vlt
# makes the closed streamer edge's handshake signals readable in this build;
# replay_support.cpp is compiled in because rtl_replay_support is defined in
# tb/replay, which the root adds after this directory.
add_rtl_tb(tensor_smem_cluster SIM INCLUDES replay ASSERT
           SRC tb/tensor_smem_cluster/tb_tensor_smem_cluster.cpp tb/replay/replay_support.cpp
           EXTRA tb/replay/tensor_smem_cluster_probe.vlt)
