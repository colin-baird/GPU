// smem_serial_drain — one step of the scratchpad's word-serial drain (spec
// §5.7). Purely combinational: given the lanes still to be served (`residual`)
// and every lane's word index, it names the ONE distinct word this cycle
// serves, the lanes it retires, and the bank routing that retires them. The
// consumer supplies the state — it registers residual <= residual & ~serve
// once per cycle — so one instance serves one bank cycle and an access drains
// in exactly its DISTINCT-WORD count of cycles.
//
// Sim mirror: smem_distinct_word_count() (sim timing/shared_memory_unit.cpp)
// is the single source of truth for the COUNT this cell must reproduce; one
// evaluation of this module is one iteration of its lowest-holder rule. The
// sim counts functionally and moves no data; this cell also produces the
// routing that moves it.
//
// ---------------------------------------------------------------------
// ONE WORD PER CYCLE, BY DESIGN
//
// The step is a leader election over words, not over banks:
//
//   1. LEADER. The lowest-indexed residual lane, a priority encode over the
//      residual mask alone. Lowest-index leadership is a property of the
//      formula rather than of a sweep direction a reader has to trace.
//   2. LEADER WORD. The leader's 30-bit word index, selected by AND-ORing the
//      word columns against the leader's one-hot — 30 one-bit reductions, not
//      a 30-bit 32:1 mux.
//   3. BROADCAST MERGE. serve = every residual lane whose word EQUALS the
//      leader word. A load's read butterfly runs in duplicate mode, so all of
//      them capture the one bank word for free; a store's merge collapses them
//      onto one write.
//   4. WINNER. The highest-indexed served lane, for a store. Every served lane
//      addresses the same location and only their data differs: the functional
//      model applies a warp's stores in ASCENDING lane order, so the last
//      write standing is the highest-indexed merged lane's — the golden-model
//      behavior this datapath reproduces. The
//      ascending sweep below names exactly that lane — a priority encode over
//      1-bit terms, not a data mux.
//
// There is deliberately NO per-bank parallel service. Serving one distinct
// word per cycle is what makes the slow path the fast datapath run serially:
// one shared read row, one bank enabled, one write record routed. A step that
// served several banks at once would need per-bank rows and per-bank selects
// back, which is the structure this datapath exists without.
//
// Guarantees, structural rather than checked: serve is a subset of residual;
// residual != 0 implies serve != 0 (the leader always serves itself); and
// iterating residual <= residual & ~serve retires each DISTINCT word exactly
// once, so the step count is the distinct-word count over the active lanes.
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
    // Step inputs (COMBINATIONAL: the consumer's committed drain state).
    // residual: lanes not yet served. lane_word: lane i's word index
    // (byte_addr >> 2) at [i*WORD_IDX_W +: WORD_IDX_W]. lane_oob: lane i's
    // word lies outside the scratchpad.
    input  logic [smem_pkg::LANES-1:0]                      residual,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0] lane_word,
    input  logic [smem_pkg::LANES-1:0]                      lane_oob,

    // Lanes retiring this step (COMBINATIONAL: the leader plus its merges).
    output logic [smem_pkg::LANES-1:0]                      serve,

    // The step's routing (COMBINATIONAL). Meaningful only while residual is
    // non-empty; all outputs read zero on an empty residual.
    output logic [smem_pkg::BANK_SEL_W-1:0]                 leader_bank,
    output logic [smem_pkg::BANK_ROW_W-1:0]                 leader_row,
    output logic                                            leader_oob,
    // The store winner: the highest-indexed served lane.
    output logic [smem_pkg::BANK_SEL_W-1:0]                 winner
);

    localparam int LANES  = smem_pkg::LANES;         // 32
    localparam int WIDX_W = smem_pkg::WORD_IDX_W;    // 30
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;    // 5
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;    // 8

    // ---- leader election ----------------------------------------------------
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

    // ---- the leader's word, as an AND-OR over the one-hot -------------------
    logic [WIDX_W-1:0] leader_word;
    generate
    for (gw = 0; gw < WIDX_W; gw++) begin : g_leader_word
        logic [LANES-1:0] word_col;
        for (gi = 0; gi < LANES; gi++) begin : g_word_col
            assign word_col[gi] = lane_word[gi*WIDX_W + gw];
        end
        assign leader_word[gw] = |(leader_oh & word_col);
    end
    endgenerate

    assign leader_bank = leader_word[SEL_W-1:0];
    assign leader_row  = leader_word[SEL_W +: ROW_W];
    assign leader_oob  = |(leader_oh & lane_oob);

    // ---- broadcast merge ----------------------------------------------------
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_serve
        assign serve[gi] = residual[gi]
                        && (lane_word[gi*WIDX_W +: WIDX_W] == leader_word);
    end
    endgenerate

    // ---- store winner -------------------------------------------------------
    always_comb begin
        winner = '0;
        for (int i = 0; i < LANES; i++) begin
            if (serve[i]) begin
                winner = i[SEL_W-1:0];
            end
        end
    end

endmodule
