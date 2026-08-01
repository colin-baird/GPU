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
// §5.7 defaults (8192 words / 32 banks / 32 KB), the config knobs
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
// BANK_SEL_W]. With BANKS = 32 consecutive words fall in consecutive banks, so
// a stride-1 warp access hits all 32 banks exactly once. One bank is therefore
// BANK_DEPTH = SIZE_WORDS / BANKS words deep — 256 x 32 b, exactly one M10K at
// 100% fill (prim_ram_sdp's pinned configuration).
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
// to a bank row. The bank-conflict election is defined on the full word index
// (bank_conflict_degree(), sim timing/shared_memory_unit.cpp), so an
// out-of-range lane still contributes its word to its bank and to the
// resulting cycle count; narrowing the address to the in-range field would
// alias distinct out-of-range words together and change the drain's length.
// Range and low-bit handling are USE-time rules, not representation: an
// address >= OOB_BYTES performs no bank access (a load lane returns 0, a store
// lane is dropped, spec §5.7's clamp-tolerant no-fault path), and the low two
// bits are masked, which is what makes a misaligned SHLD/SHST map to its
// containing word instead of faulting.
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
    localparam int BANKS      = 32;    // shared_mem_banks

    // ---- bank geometry ------------------------------------------------------
    localparam int WORD_W       = 32;
    localparam int BANK_DEPTH   = SIZE_WORDS / BANKS;      // 256 words = 1 M10K
    localparam int BANK_ROW_W   = $clog2(BANK_DEPTH);      // 8
    localparam int BANK_SEL_W   = $clog2(BANKS);           // 5: word[4:0]
    // One aligned bank row, the width of both the streamer's read port and the
    // copy engine's write port (spec §4.6.1 / §4.6.2).
    localparam int BANK_ROW_BITS = BANKS * WORD_W;         // 1024

    // Word index width: a 32-bit byte address minus the two masked low bits.
    // The election compares words at this full width -- see the header.
    localparam int WORD_IDX_W = WORD_W - 2;                // 30

    // First byte address outside the scratchpad. An access is in range iff
    // addr < OOB_BYTES, i.e. iff addr[WORD_W-1:ADDR_W] is zero.
    localparam int OOB_BYTES = SIZE_WORDS * 4;             // 32768

    // ---- SIMT path ----------------------------------------------------------
    localparam int LANES  = 32;             // WARP_SIZE (spec §2.6)
    localparam int LANE_W = $clog2(LANES);  // 5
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

endpackage
/* verilator lint_on UNUSEDPARAM */
