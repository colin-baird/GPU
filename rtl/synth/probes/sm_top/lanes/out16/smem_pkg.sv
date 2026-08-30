// smem_pkg — shared-memory scratchpad constants (spec §5.7). The peer of
// tensor_pkg for the SMEM cluster: the banked scratchpad, its SIMT decoupling
// FIFO record, and the widths every unit on that path shares.
//
// TWO HOMES FOR THE SCRATCHPAD GEOMETRY, AND WHY. SIZE_WORDS / ADDR_W / BANKS
// also exist in tensor_pkg, which the frozen tensor-streamer port list speaks
// in. They are restated here rather than referenced, because a package may not
// reference another package on every frontend the tree targets: the yosys
// default frontend rejects a qualified `other_pkg::NAME` inside a package body
// ("implicitly declared outside of a module"), while accepting the identical
// reference inside a module — so the tree's package layer must be a forest,
// not a graph (rtl_coding_standard.md § Packages). Both copies are the spec
// §5.7 defaults (8192 words / 16 banks / 32 KB), the config knobs
// shared_mem_size_words and shared_mem_banks; a change to one is a change to
// both, and the merge point is the tree-wide root package that will also
// absorb MAX_WARPS (tensor_pkg's own note). The composition top that
// instantiates tensor and scratchpad units together sees both packages and is
// where a mechanical equality check belongs.
//
// Names are short because every reference is package-qualified: a reader sees
// smem_pkg::BANKS, never a bare BANKS (rtl_coding_standard.md § Imports — no
// import statement survives the yosys default frontend).
//
// ---------------------------------------------------------------------
// Geometry (spec §5.7)
//
// Word index = byte_addr >> 2; bank = word & (BANKS - 1); the bank's row is
// the word index above the bank field, word[BANK_ROW_W+BANK_SEL_W-1 :
// BANK_SEL_W]. Consecutive words fall in consecutive banks, so a stride-1
// warp access touches PH_LANES banks per LANE PHASE — every bank once per
// phase at the shipped geometry, where the warp is the wider of the two.
// One bank is BANK_DEPTH = SIZE_WORDS / BANKS words deep —
// 512 x 32 b, which Quartus depth-cascades into two M10K blocks (the block's
// widest simple-dual-port mode at depth 512 is x20, so a 32-bit word spans a
// pair; prim_ram_sdp carries the mapping).
//
// LANE PHASES. The SIMT datapath is one BANK ROW wide, not LANES wide: a warp
// access is served in PHASES service cycles of PH_LANES lanes each, cycle p
// carrying lanes [p*PH_LANES, (p+1)*PH_LANES) through the networks, LOW PHASE
// FIRST. A warp WIDER than the bank row takes LANES / BANKS phases of BANKS
// lanes (2 x 16 at the shipped geometry); a warp NO WIDER takes ONE phase, in
// which only the row's first LANES network positions carry a lane and the rest
// stand tied off. The phase order is an architectural commitment (spec §5.7's
// duplicate-store winner rule): a cross-phase duplicate store is written by
// both phases, and the higher phase landing last is what extends
// "highest-indexed lane wins" past the width of one phase.
//
// ---------------------------------------------------------------------
// The SIMT decoupling FIFO record (spec §5.7's second AGU FIFO)
//
// One smem_fifo_entry_t is one complete warp instruction: the AGU has already
// computed all LANES lane addresses, so nothing accumulates across pushes and
// the drain needs no second source. Correspondence with the sim's
// AddrGenFIFOEntry (timing/ldst_unit.h) and the TraceEvent it carries:
//     warp        <- AddrGenFIFOEntry::warp_id
//     dest        <- AddrGenFIFOEntry::dest_reg
//     is_load     <- trace.is_shared_load  (its complement is is_shared_store)
//     active_mask <- trace.active_mask     (§2.6; guaranteed non-zero)
//     lane_addr   <- trace's per-lane byte addresses
//     st_data     <- trace's per-lane store data (don't-care for a load)
//     -- omitted: issue_cycle and the trace's classification flags, which are
//        trace/debug-only and are not read behaviorally.
//
// LANE ADDRESSES ARE CARRIED FULL WIDTH, all 32 bits, rather than pre-decoded
// to a bank row. Both routing decisions are defined on the full word index
// (smem_fixed_mapping_fast_path() and smem_distinct_word_count(), sim
// timing/shared_memory_unit.cpp), so an out-of-range lane still contributes
// its word to the routability verdict and to the distinct-word count that
// sets a slow access's length; narrowing the address to the in-range field
// would alias distinct out-of-range words together and change both.
// Range and low-bit handling are USE-time rules, not representation: an
// address >= OOB_BYTES performs no bank access (a load lane returns 0, a store
// lane is dropped, spec §5.7's clamp-tolerant no-fault path), and the low two
// bits are masked, which is what makes a misaligned SHLD/SHST map to its
// containing word instead of faulting.
//
// ---------------------------------------------------------------------
// THE FIXED BANK->SLOT ROUTING RECORD (spec §5.7)
//
// The scratchpad routes lanes to banks through two butterfly networks whose
// per-stage controls are a 2-bit {mode, value} pair per bank-index bit. The
// verdict below is what a detector computes from the LANES lane word indices
// ONCE, at the FIFO input, and what then waits BESIDE the queue until its
// entry is popped: the fast-path decision plus the control bits and the
// per-phase shared row a fast access needs. It never sits in the bank-access
// path.
//
// THE CONTROLS ARE SHARED ACROSS PHASES, THE ROWS ARE PER PHASE. Spec §5.7
// fixes the mapping family once for the whole access — one detector verdict,
// one {mode, value} pair per bank-index bit, applied on every phase's service
// cycle — while row uniformity is only required WITHIN a phase, because the
// read side drives one shared row address per service cycle and may drive a
// different one on the next. shared_row therefore holds PHASES rows, phase p
// at [p*BANK_ROW_W +: BANK_ROW_W], and shared_oob one range verdict per phase.
//
// THE DETECTOR EMITS ITS FOLDS, NOT THE VERDICT THEY IMPLY.
// smem_route_partial_t is the detector's raw answer: the per-bit disagreement
// masks — the shared-control ones and the per-phase row ones — and the control
// values, every term that costs an all-lane reduction. The AND/OR gates that
// turn them into a direction-selected fast bit are the CONSUMER's, one cycle
// later, so the wide folds terminate in a rank of flops sitting beside the
// detector instead of having to reach the sidecar's slot registers inside the
// same period. Both direction verdicts are derivable from the record because the
// detector does not read the access's direction. smem_route_ctrl_t is the
// sidecar's form, with the combine done and the direction already applied.
//
// THE ROW FOLDS TRAVEL RAW, ONE BIT PER WORD_HI_W BIT PER PHASE, rather than
// pre-collapsed to a flag per phase. The split is taken at the natural joint:
// the all-lane two-sided reduction that answers "does bit k of the high word
// disagree inside phase p" is the expense, and it stays on the detector's side
// of the rank; the WORD_HI_W-input OR that collapses a phase's vector to a
// uniformity bit is a couple of gate levels and joins the consumer's combine.
// The record pays PHASES*WORD_HI_W flops instead of PHASES for it.
//
// The record carries no `mode` field: mode == t_dis by construction (XOR is
// preferred wherever both families work), so the consumer's combine reads the
// disagreement mask it already has rather than a second copy of it.
//
// A queue slot itself holds the BARE entry — neither record widens it, because
// a fold with one period to spend needs a placeable endpoint far more than it
// needs a shared one.
//
// The write network's payload is one record per NETWORK POSITION: the store
// word of the lane that phase presents at the position, the bank row it
// targets, and a valid bit. Carrying the row alongside the data is what lets a
// fast store span several rows — each bank takes its write-port row from the
// record delivered to it, so the network IS the per-bank row delivery. The
// valid bit is the network's merge key (it must be the record's TOP bit,
// WREC_VALID_BIT, which butterfly_net is told).
//
// UNUSEDPARAM waiver: this package serves several tops, each using a different
// subset of its constants, so Verilator's per-top unused-parameter check fires
// on whatever the top under lint happens not to need — a property of the file
// list, not a defect in the package (tensor_pkg carries the same waiver).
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

    // Word index width: a 32-bit byte address minus the two masked low bits.
    // Routing decisions compare words at this full width -- see the header.
    localparam int WORD_IDX_W = WORD_W - 2;                // 30

    // The part of a word index ABOVE its bank field: the bank row bits plus the
    // out-of-scratchpad bits. Every row-uniformity fold compares at this width,
    // so an access straddling the scratchpad's end is never mistaken for a
    // row-uniform one.
    localparam int WORD_HI_W = WORD_IDX_W - BANK_SEL_W;    // 26

    // First byte address outside the scratchpad. An access is in range iff
    // addr < OOB_BYTES, i.e. iff addr[WORD_W-1:ADDR_W] is zero.
    localparam int OOB_BYTES = SIZE_WORDS * 4;             // 32768
    // The same rule as a word-index split: a word is in range iff its bits at
    // and above WORD_IN_W are all zero. Every range check in the tree slices
    // by these two, so the rule has one home.
    localparam int WORD_IN_W  = ADDR_W - 2;                // 13
    localparam int WORD_OOB_W = WORD_IDX_W - WORD_IN_W;    // 17

    // ---- SIMT path ----------------------------------------------------------
    localparam int LANES  = 16;             // WARP_SIZE (spec §2.6)
    localparam int LANE_W = $clog2(LANES);  // 5
    // Lane phases: the datapath is one bank row wide, so a warp access is
    // served in this many cycles, low phase first (spec §5.7) -- one phase when
    // the warp is no wider than the bank row. The datapath carries phases
    // one-hot, so nothing encodes a phase index.
    localparam int PHASES   = (LANES > BANKS) ? LANES / BANKS : 1;  // 2
    // Lanes one phase presents, which is also the number of NETWORK POSITIONS
    // that carry a lane: the bank row's width, or the whole warp when the warp
    // is the narrower of the two. LANES == PHASES * PH_LANES either way.
    localparam int PH_LANES = (LANES > BANKS) ? BANKS : LANES;      // 16
    // $clog2(MAX_WARPS): the spec's hard ceiling is 8 resident warps. Same
    // constant as tensor_pkg::TENSOR_WARP_W, restated for the reason in the
    // header — it belongs in the future tree-wide root package.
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

    // The write network's per-position record, packed low to high: the store
    // word, the bank row, then the valid bit on top.
    localparam int WREC_DATA_LSB  = 0;
    localparam int WREC_ROW_LSB   = WORD_W;                       // 32
    localparam int WREC_VALID_BIT = WORD_W + BANK_ROW_W;          // 41
    localparam int WREC_W         = WORD_W + BANK_ROW_W + 1;      // 42

    // The detector's raw answer: the FOLDS, one cycle ahead of the verdict.
    //   t_dis[k]      bit k of the XOR control t(l) = bank(l) ^ (l & mask)
    //                 disagrees over the active lanes. It is ALSO the stage-k
    //                 control family (0 = XOR, 1 = force-to-constant), so the
    //                 consumer's mode field is this mask verbatim.
    //   bank_dis[k]   bit k of bank(l) disagrees over the active lanes.
    //   hi_dis        phase p's RAW row fold at [p*WORD_HI_W +: WORD_HI_W]:
    //                 bit k is set iff bit k of the word above the bank field
    //                 disagrees over that phase's active lanes. Phase p's
    //                 active lanes share one bank row iff its vector is zero,
    //                 an OR the consumer takes.
    //   value[k]      the stage-k control's operand, SHARED across the phases.
    //   shared_row / shared_oob describe the one row EACH PHASE of a
    //                 row-uniform access reads, phase p at
    //                 [p*BANK_ROW_W +: BANK_ROW_W] and shared_oob[p]. They are
    //                 meaningful for every fast load and for a fast store's
    //                 row-uniform arm; a fast store's bijective arm carries
    //                 per-lane rows in the write records instead and never
    //                 reads either field.
    // The verdict the consumer combines out of them:
    //   routable   = ((t_dis & bank_dis) == 0)
    //   row_unif   = (hi_dis == 0)
    //   fast_load  = routable && row_unif
    //   fast_store = (t_dis == 0) || (routable && row_unif)
    typedef struct packed {
        logic [BANK_SEL_W-1:0]         t_dis;
        logic [BANK_SEL_W-1:0]         bank_dis;
        logic [PHASES*WORD_HI_W-1:0]   hi_dis;
        logic [BANK_SEL_W-1:0]         value;
        logic [PHASES*BANK_ROW_W-1:0]  shared_row;
        logic [PHASES-1:0]             shared_oob;
    } smem_route_partial_t;

    // Width of smem_route_partial_t, the same field-sum form as FIFO_ENTRY_W:
    // what one push-edge rank of detector intermediates costs in flops.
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

    // Width of smem_route_ctrl_t, the same field-sum form as FIFO_ENTRY_W. One
    // queue slot's worth of routing controls: the verdict does NOT widen the
    // FIFO record, it lives beside the queue in the scratchpad's verdict
    // sidecar, so a slot holds a bare FIFO_ENTRY_W entry.
    localparam int ROUTE_CTRL_W = 1 + BANK_SEL_W + BANK_SEL_W
                                + PHASES * BANK_ROW_W + PHASES;   // 29

endpackage
/* verilator lint_on UNUSEDPARAM */
