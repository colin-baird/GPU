// smem_serial_drain — one step of the scratchpad's word-serial drain (spec
// §5.7), as TWO COMBINATIONAL HALVES of one election. The cell holds no state:
// the consumer owns every register, including the one BETWEEN the halves.
//
//   GATHER  from the lanes still to be served (`residual`) and every lane's
//           word index, name the ONE distinct word this step serves —
//           `leader_word`, plus that word's range verdict `leader_oob`.
//   SERVE   given that word back on `lw_word`, name the lanes the step retires
//           (`serve`). The consumer registers `residual <= residual & ~serve`
//           on this half's edge, so an access drains in exactly its
//           DISTINCT-WORD count of elections.
//
// Sim mirror: smem_distinct_word_count() (sim timing/shared_memory_unit.cpp) is
// the single source of truth for the COUNT this cell must reproduce; one
// election — both halves — is one iteration of its lowest-holder rule. The sim
// counts functionally and moves no data; this cell also produces the routing
// that moves it.
//
// ---------------------------------------------------------------------
// THE TWO HALVES MAY NOT SHARE A CLOCK PERIOD
//
// The gather half is a priority select over 32 lanes followed by a 30-bit
// AND-OR gather; the serve half is 32 30-bit equality compares whose result
// feeds the consumer's residual update, closing that loop. Chained, the two are
// more than one 150 MHz period. The leader word is therefore REGISTERED between
// them: the consumer captures `leader_word` / `leader_oob` on the gather cycle's
// edge and presents the registered word back on `lw_word` the next cycle, so an
// election costs two cycles and each half's cone ends at a flop.
// `smem_unit`'s `lw_word_q` / `lw_oob_q`, qualified by `lw_valid_q`, are those
// flops. Wiring `leader_word` straight into `lw_word` would rebuild the cone
// this split exists to break — the boundary is a contract, not an option.
//
// ---------------------------------------------------------------------
// ONE WORD PER ELECTION, BY DESIGN
//
// The step is a leader election over words, not over banks:
//
//   1. LEADER. The lowest-indexed residual lane, a priority encode over the
//      residual mask alone. Lowest-index leadership is a property of the
//      formula rather than of a sweep direction a reader has to trace.
//   2. LEADER WORD. The leader's 30-bit word index, selected by AND-ORing the
//      word columns against the leader's one-hot — 30 one-bit reductions, not
//      a 30-bit 32:1 mux. Its low bits ARE the bank and the row: the consumer
//      slices the registered copy, which is why no separate routing output
//      exists here.
//   3. BROADCAST MERGE. serve = every residual lane whose word EQUALS the
//      registered leader word. A load's read butterfly runs in duplicate mode,
//      so all of them capture the one bank word for free; a store's merge
//      collapses them onto one write.
//
// THE DUPLICATE-WORD STORE WINNER IS NOT ELECTED HERE. Every served lane
// addresses one location and only their data differs, so a store needs the
// highest-indexed served lane — but electing it on top of the serve half's cone
// is more than one period, so the consumer elects it a rank later, off the
// REGISTERED serve mask. This cell's job ends at naming the step.
//
// There is deliberately NO per-bank parallel service. Serving one distinct
// word per election is what makes the slow path the fast datapath run serially:
// one shared read row, one bank enabled, one write record routed. A step that
// served several banks at once would need per-bank rows and per-bank selects
// back, which is the structure this datapath exists without.
//
// Guarantees, structural rather than checked: with `lw_word` the registered
// `leader_word` of the same residual, serve is a subset of residual; residual
// != 0 implies serve != 0 (the leader always serves itself); and iterating
// `residual <= residual & ~serve` retires each DISTINCT word exactly once, so
// the election count is the distinct-word count over the active lanes.
//
// OUT-OF-RANGE LANES PARTICIPATE. `lane_word` is the FULL word index of every
// lane, range-checked nowhere in the election: an out-of-range lane leads and
// merges like any other, exactly as it does in the sim, so the step count is
// bit-exact. Suppressing the bank access — returning 0 for a load, dropping a
// store (spec §5.7's clamp-tolerant no-fault path) — is the consumer's job,
// and `leader_oob` is what it needs to do it. Every merged lane carries the
// leader's word, so one verdict per step is the right granularity. `lane_oob`
// comes IN rather than being computed here because the range rule belongs to
// the consumer, which owns the scratchpad's address geometry. Inactive lanes
// (§2.6) are excluded by never entering `residual`.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module smem_serial_drain (
    // Step state, read by BOTH halves (COMBINATIONAL: the consumer's committed
    // drain state, unchanged across the two cycles of one election).
    // residual: lanes not yet served. lane_word: lane i's word index
    // (byte_addr >> 2) at [i*WORD_IDX_W +: WORD_IDX_W]. lane_oob: lane i's
    // word lies outside the scratchpad.
    input  logic [smem_pkg::LANES-1:0]                      residual,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0] lane_word,
    input  logic [smem_pkg::LANES-1:0]                      lane_oob,

    // GATHER half out (COMBINATIONAL). The word this election serves and its
    // range verdict, meaningful only while residual is non-empty; both read
    // zero on an empty residual. The consumer registers them.
    output logic [smem_pkg::WORD_IDX_W-1:0]                 leader_word,
    output logic                                            leader_oob,

    // SERVE half in (COMBINATIONAL: the consumer's REGISTERED `leader_word`
    // from the previous cycle — see the two-halves note above).
    input  logic [smem_pkg::WORD_IDX_W-1:0]                 lw_word,

    // SERVE half out (COMBINATIONAL): the lanes this election retires — the
    // leader plus its merges.
    output logic [smem_pkg::LANES-1:0]                      serve
);

    localparam int LANES  = smem_pkg::LANES;         // 32
    localparam int WIDX_W = smem_pkg::WORD_IDX_W;    // 30

    // ---- GATHER: leader election -------------------------------------------
    logic [LANES-1:0] leader_oh;

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gi;
    genvar gw;
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_leader
        if (gi == 0) begin : g_first
            assign leader_oh[gi] = residual[0];
        end else begin : g_rest
            assign leader_oh[gi] = residual[gi] && (residual[gi-1:0] == '0);
        end
    end
    endgenerate

    // ---- GATHER: the leader's word, as an AND-OR over the one-hot ----------
    generate
    for (gw = 0; gw < WIDX_W; gw++) begin : g_leader_word
        logic [LANES-1:0] word_col;
        for (gi = 0; gi < LANES; gi++) begin : g_word_col
            assign word_col[gi] = lane_word[gi*WIDX_W + gw];
        end
        assign leader_word[gw] = |(leader_oh & word_col);
    end
    endgenerate

    assign leader_oob = |(leader_oh & lane_oob);

    // ---- SERVE: broadcast merge against the REGISTERED leader word ---------
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_serve
        assign serve[gi] = residual[gi]
                        && (lane_word[gi*WIDX_W +: WIDX_W] == lw_word);
    end
    endgenerate

endmodule
