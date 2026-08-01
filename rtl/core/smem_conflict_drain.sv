// smem_conflict_drain — one step of the scratchpad's bank-conflict election
// (spec §5.7). Purely combinational: given the lanes still to be served
// (`residual`) and every lane's word index, it names the lanes that retire
// this cycle and the per-bank routing that retires them. The consumer supplies
// the state — it registers residual <= residual & ~serve once per cycle — so
// one instance serves one drain step per clock and the whole access drains in
// exactly its bank-conflict degree of cycles.
//
// Sim mirror: bank_conflict_degree() (sim timing/shared_memory_unit.cpp) is
// the single source of truth for the COUNT this cell must reproduce; its
// residual-mask loop body is what one evaluation of this module is. The sim
// computes the count functionally and moves no data; this cell also produces
// the routing that moves it.
//
// ---------------------------------------------------------------------
// THE STEP, AS A RELATION OVER LANE PAIRS
//
// The lane words are constant for the whole access — the consumer latches them
// at the pop edge and re-presents the same vector every step — so every
// RELATION between two lanes is constant too. The election is therefore built
// from two strictly lower-triangular 1-bit matrices and nothing else:
//
//   sb[i][j], j < i — lanes i and j map to the same BANK: a 5-bit compare.
//   eq[i][j], j < i — lanes i and j carry the same WORD, written as sb[i][j]
//                     AND the 25 bits above the bank field agreeing. Spelling
//                     it that way makes "equal words are necessarily in the
//                     same bank" structural rather than a claim in a comment,
//                     and compares the bank field once per pair instead of
//                     twice.
//
// Everything downstream of those two matrices is 1-bit logic:
//
//   1. LEADER ELECTION. leader[i] = residual[i] AND no LOWER-indexed residual
//      lane shares its bank. That is exactly "each bank takes the lowest-
//      indexed residual lane that maps to it" (spec §5.7), which is also what
//      the sim picks — so the per-step masks match, not merely their count.
//      Lowest-index leadership is a property of the formula here, not an
//      artifact of a sweep direction that a reader has to trace.
//   2. BROADCAST MERGE. serve[i] = leader[i] OR (residual[i] AND some LOWER-
//      indexed leader carries lane i's word). Looking only DOWNWARD is
//      complete: a merged lane's leader is the lowest-indexed residual lane of
//      its bank, and an equal word forces an equal bank, so that leader's index
//      is necessarily below the merged lane's. Lanes whose bank is claimed by a
//      DIFFERENT word stay residual and are deferred; that deferral is the
//      conflict.
//
// NO WORD IS EVER MUXED BY AN ELECTED INDEX. Selecting a bank's elected word
// and then re-comparing every lane against it is the same election, but it
// costs a 30-bit 32:1 mux per bank plus a 30-bit compare per lane — the shape
// that made this cell the largest block in the scratchpad. The eq matrix's
// comparators are the only word-width logic that survives; the per-bank
// outputs below are AND-ORs over one-hot 1-bit vectors, 8 bits wide at most.
//
// Guarantees, structural rather than checked: serve is a subset of residual;
// residual != 0 implies serve != 0 (the lowest residual lane has no lower lane
// to be blocked by, so it always leads its own bank); and each selected bank
// retires exactly one distinct word, so no bank is asked for two rows in a
// cycle.
//
// CYCLE EQUALITY. Iterating residual <= residual & ~serve empties the mask in
// max-over-banks(distinct words mapping to that bank, after broadcast merge,
// over the active lanes) steps — which is the definition of spec §5.7's
// bank-conflict degree, and therefore of the unit occupancy
// shared_mem_bram_latency_cycles + bank_conflict_degree that the timing model
// charges. Nothing else in the drain path is allowed to add or drop a step.
//
// OUT-OF-RANGE LANES PARTICIPATE. `lane_word` is the FULL word index of every
// lane, range-checked nowhere in the election: an out-of-range lane elects and
// merges like any other, exactly as it does in the sim, so the step count is
// bit-exact. Suppressing the bank access for such a lane — returning 0 for a
// load, dropping a store (spec §5.7's clamp-tolerant no-fault path) — is the
// consumer's job, and `bank_oob` is what it needs to do it: the elected word's
// range verdict, delivered per bank. Likewise inactive lanes (§2.6): they are
// excluded by never entering `residual`.
//
// The consumer decodes `bank_sel` into bank enables, `bank_row` into the bank
// array's row port, and `bank_oob` into the per-bank enable suppression. All
// three are AND-ORs over the same per-bank one-hot leader vector, so the
// consumer never sees an elected word and never re-derives one. `lane_oob`
// comes IN rather than being computed here because the range rule belongs to
// the consumer, which owns the scratchpad's address geometry; this cell only
// routes the bit onto the leader's bank. Every lane merged onto a bank shares
// the elected word, so per-bank is the right granularity for the verdict.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module smem_conflict_drain (
    // Step inputs (COMBINATIONAL: the consumer's committed drain state).
    // residual: lanes not yet served. lane_word: lane i's word index
    // (byte_addr >> 2) at [i*WORD_IDX_W +: WORD_IDX_W], meaningful for every
    // residual lane. lane_oob: lane i's word lies outside the scratchpad.
    input  logic [smem_pkg::LANES-1:0]                        residual,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0]   lane_word,
    input  logic [smem_pkg::LANES-1:0]                        lane_oob,

    // Lanes retiring this step (COMBINATIONAL: leaders plus their merges).
    output logic [smem_pkg::LANES-1:0]                        serve,

    // Per-bank routing for this step (COMBINATIONAL). Valid only for banks
    // set in bank_sel; every other bank's slices read zero.
    output logic [smem_pkg::BANKS-1:0]                        bank_sel,
    output logic [smem_pkg::BANKS*smem_pkg::BANK_ROW_W-1:0]   bank_row,
    output logic [smem_pkg::BANKS-1:0]                        bank_oob
);

    localparam int LANES  = smem_pkg::LANES;       // 32
    localparam int BANKS  = smem_pkg::BANKS;       // 32
    localparam int WORD_W = smem_pkg::WORD_IDX_W;  // 30
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;  // 5
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;  // 8
    // The word above its bank field: row bits plus the out-of-scratchpad bits.
    localparam int HI_W   = WORD_W - SEL_W;        // 25

    // ---- per-lane views ----------------------------------------------------
    logic [WORD_W-1:0] lane_w  [LANES];
    logic [SEL_W-1:0]  lane_b  [LANES];
    logic [HI_W-1:0]   lane_hi [LANES];

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gi;
    genvar gj;
    genvar gb;
    genvar gr;
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_lane
        assign lane_w [gi] = lane_word[gi*WORD_W +: WORD_W];
        assign lane_b [gi] = lane_w[gi][SEL_W-1:0];
        assign lane_hi[gi] = lane_w[gi][SEL_W +: HI_W];
    end
    endgenerate

    // Transposed row bits: row_bit[r][i] is bit r of lane i's row field. The
    // transpose is what turns a bank's row into an AND-OR over that bank's
    // one-hot leader vector — 8 one-bit reductions, never a 30-bit mux.
    logic [LANES-1:0] row_bit [ROW_W];
    generate
    for (gr = 0; gr < ROW_W; gr++) begin : g_row_bit
        for (gi = 0; gi < LANES; gi++) begin : g_row_bit_lane
            assign row_bit[gr][gi] = lane_hi[gi][gr];
        end
    end
    endgenerate

    // ---- the static relation matrices --------------------------------------
    // Strictly lower triangular: the generate-if condition is constant, so the
    // upper half elaborates to tied zeros and costs no comparator at all. Only
    // the lower half is ever read (both consumers look strictly downward).
    logic [LANES-1:0] sb_lo [LANES];
    logic [LANES-1:0] eq_lo [LANES];

    generate
    for (gi = 0; gi < LANES; gi++) begin : g_rel_row
        for (gj = 0; gj < LANES; gj++) begin : g_rel_col
            if (gj < gi) begin : g_lower
                assign sb_lo[gi][gj] = (lane_b[gj] == lane_b[gi]);
                assign eq_lo[gi][gj] = sb_lo[gi][gj]
                                    && (lane_hi[gj] == lane_hi[gi]);
            end else begin : g_upper
                assign sb_lo[gi][gj] = 1'b0;
                assign eq_lo[gi][gj] = 1'b0;
            end
        end
    end
    endgenerate

    // ---- the step ----------------------------------------------------------
    logic [LANES-1:0] leader;

    generate
    for (gi = 0; gi < LANES; gi++) begin : g_elect
        assign leader[gi] = residual[gi] && ((sb_lo[gi] & residual) == '0);
        assign serve [gi] = leader[gi]
                         || (residual[gi] && ((eq_lo[gi] & leader) != '0));
    end
    endgenerate

    // ---- per-bank routing ---------------------------------------------------
    // The bank decode happens once, per lane, in 1-bit logic; every per-bank
    // output is then an AND-OR over the resulting one-hot leader column. At
    // most one lane leads a bank, so the OR is exact rather than a priority.
    logic [BANKS-1:0] lane_bm [LANES];
    always_comb begin
        for (int i = 0; i < LANES; i++) begin
            lane_bm[i]             = '0;
            lane_bm[i][lane_b[i]]  = 1'b1;
        end
    end

    logic [LANES-1:0] bank_leader [BANKS];

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
        for (gi = 0; gi < LANES; gi++) begin : g_bank_col
            assign bank_leader[gb][gi] = leader[gi] && lane_bm[gi][gb];
        end
        assign bank_sel[gb] = |bank_leader[gb];
        assign bank_oob[gb] = |(bank_leader[gb] & lane_oob);
        for (gr = 0; gr < ROW_W; gr++) begin : g_row
            assign bank_row[gb*ROW_W + gr] = |(bank_leader[gb] & row_bit[gr]);
        end
    end
    endgenerate

endmodule
