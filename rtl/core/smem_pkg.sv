// smem_pkg — shared-memory scratchpad constants and records (spec §5.7): bank geometry,
// the SIMT decoupling FIFO entry, and the routing-verdict records the scratchpad shares.
// No sim counterpart. smem_fifo_entry_t mirrors AddrGenFIFOEntry
// (sim/include/gpu_sim/timing/ldst_unit.h) without its trace/debug-only fields.
//
// Invariants:
//   1. SIZE_WORDS / ADDR_W / BANKS / WARP_W equal tensor_pkg's SMEM_SIZE_WORDS /
//      SMEM_ADDR_W / SMEM_BANKS / TENSOR_WARP_W; packages cannot reference each other
//      (rtl_coding_standard.md § Packages). Checked: tensor_smem_cluster GEO_MISMATCH.
//   2. Lane phases are served low phase first: spec §5.7's highest-lane-wins rule for a
//      cross-phase duplicate store rests on the later phase landing last.
//   3. Lane addresses are carried full width: routability and the distinct-word count
//      are defined on the full word index (smem_fixed_mapping_fast_path(),
//      smem_distinct_word_count(), sim/src/timing/shared_memory_unit.cpp).
//   4. Range and low-bit masking are use-time rules: an address >= OOB_BYTES performs no
//      bank access and the low two bits are ignored (spec §5.7 no-fault path).
//   5. A queue slot holds the bare entry; smem_route_ctrl_t lives beside the queue.
//
// UNUSEDPARAM waiver: each top uses a different subset of these constants.
/* verilator lint_off UNUSEDPARAM */
package smem_pkg;

    // ---- scratchpad geometry (spec §5.7; == tensor_pkg's copies) -----------
    localparam int SIZE_WORDS = 8192;  // 32 KB, shared_mem_size_words
    localparam int ADDR_W     = 15;    // $clog2(SIZE_WORDS * 4)
    localparam int BANKS      = 16;    // shared_mem_banks

    // ---- bank geometry ------------------------------------------------------
    localparam int WORD_W       = 32;
    localparam int BANK_DEPTH   = SIZE_WORDS / BANKS;      // 512 words
    localparam int BANK_ROW_W   = $clog2(BANK_DEPTH);      // 9
    localparam int BANK_SEL_W   = $clog2(BANKS);           // 4: word[3:0]
    // One aligned bank row, the width of both the streamer's read port and the
    // copy engine's write port (spec §4.6.1 / §4.6.2).
    localparam int BANK_ROW_BITS = BANKS * WORD_W;         // 512

    // Word index width: a 32-bit byte address minus the two masked low bits
    // (header invariant 3). word = byte_addr >> 2; bank = word[BANK_SEL_W-1:0].
    localparam int WORD_IDX_W = WORD_W - 2;                // 30

    // The word index above its bank field: the row bits plus the out-of-scratchpad
    // bits. Row-uniformity folds compare at this width, so an access straddling the
    // scratchpad's end is never row-uniform.
    localparam int WORD_HI_W = WORD_IDX_W - BANK_SEL_W;    // 26

    // First byte address outside the scratchpad. An access is in range iff
    // addr < OOB_BYTES, i.e. iff addr[WORD_W-1:ADDR_W] is zero.
    localparam int OOB_BYTES = SIZE_WORDS * 4;             // 32768
    // The same rule as a word-index split: a word is in range iff its bits at
    // and above WORD_IN_W are all zero.
    localparam int WORD_IN_W  = ADDR_W - 2;                // 13
    localparam int WORD_OOB_W = WORD_IDX_W - WORD_IN_W;    // 17

    // ---- SIMT path ----------------------------------------------------------
    localparam int LANES  = 32;             // WARP_SIZE (spec §2.6)
    localparam int LANE_W = $clog2(LANES);  // 5
    // Lane phases: the datapath is BANKS wide, so a warp access is served in
    // this many cycles, low phase first (spec §5.7); phase p carries lanes
    // [p*BANKS, (p+1)*BANKS). The datapath carries phases one-hot.
    localparam int PHASES  = LANES / BANKS;   // 2
    localparam int PHASE_W = $clog2(PHASES);  // 1
    // $clog2(MAX_WARPS) for the spec's 8-resident-warp ceiling (header invariant 1).
    localparam int WARP_W = 3;
    localparam int DEST_W = 5;              // RV32 architectural register id

    // Decoupling FIFO depth: spec §5.7's shared_mem_fifo_depth.
    localparam int FIFO_DEPTH = 4;

    typedef struct packed {
        logic [WARP_W-1:0]             warp;
        logic [DEST_W-1:0]             dest;         // x0 => SHLD writeback dropped
        logic                          is_load;      // 0: SHST
        logic [LANES-1:0]              active_mask;  // §2.6; non-zero
        logic [LANES*WORD_W-1:0]       lane_addr;    // lane i at [i*WORD_W +: WORD_W]
        logic [LANES*WORD_W-1:0]       st_data;      // lane i, likewise
    } smem_fifo_entry_t;

    // Width of smem_fifo_entry_t, written as the field sum so it is usable in
    // a parameter position on every frontend.
    localparam int FIFO_ENTRY_W = WARP_W + DEST_W + 1 + LANES
                                + LANES * WORD_W + LANES * WORD_W;  // 2089

    // ---- fixed bank->slot routing (spec §5.7) -------------------------------
    // One network stage per bank-index bit.
    localparam int NET_STAGES = BANK_SEL_W;                // 4

    // The write network's per-position record, low to high: store word, bank row,
    // valid bit. The row rides with the data, so a fast store may span rows; the
    // valid bit is butterfly_net's merge key (VALID_BIT).
    localparam int WREC_DATA_LSB  = 0;
    localparam int WREC_ROW_LSB   = WORD_W;                       // 32
    localparam int WREC_VALID_BIT = WORD_W + BANK_ROW_W;          // 41
    localparam int WREC_W         = WORD_W + BANK_ROW_W + 1;      // 42

    // smem_route_detect's raw folds over the active lanes; smem_unit's arm_* terms
    // combine them into the verdict a cycle later. t_dis[k] / bank_dis[k]: bit k of
    // t(l) = bank(l) ^ (l & (BANKS-1)) / of bank(l) disagrees; t_dis is also the stage
    // mode (1 = force), so there is no mode field. hi_dis: phase p's disagreeing
    // high-word bits at [p*WORD_HI_W +: WORD_HI_W]. value: stage operands, all phases.
    // shared_row / shared_oob: phase p's row and range, valid on the row-uniform arms.
    typedef struct packed {
        logic [BANK_SEL_W-1:0]         t_dis;
        logic [BANK_SEL_W-1:0]         bank_dis;
        logic [PHASES*WORD_HI_W-1:0]   hi_dis;
        logic [BANK_SEL_W-1:0]         value;
        logic [PHASES*BANK_ROW_W-1:0]  shared_row;
        logic [PHASES-1:0]             shared_oob;
    } smem_route_partial_t;

    // Width of smem_route_partial_t, the same field-sum form as FIFO_ENTRY_W.
    localparam int ROUTE_PARTIAL_W = BANK_SEL_W + BANK_SEL_W
                                   + PHASES * WORD_HI_W + BANK_SEL_W
                                   + PHASES * BANK_ROW_W + PHASES;    // 84

    // The queued form: the combined verdict with the access's direction already
    // applied to the fast bit, plus the controls it travels with.
    typedef struct packed {
        logic                          fast;
        logic [BANK_SEL_W-1:0]         mode;
        logic [BANK_SEL_W-1:0]         value;
        logic [PHASES*BANK_ROW_W-1:0]  shared_row;
        logic [PHASES-1:0]             shared_oob;
    } smem_route_ctrl_t;

    // Width of smem_route_ctrl_t, the same field-sum form as FIFO_ENTRY_W: one
    // slot of smem_unit's verdict sidecar (header invariant 5).
    localparam int ROUTE_CTRL_W = 1 + BANK_SEL_W + BANK_SEL_W
                                + PHASES * BANK_ROW_W + PHASES;   // 29

endpackage
/* verilator lint_on UNUSEDPARAM */
