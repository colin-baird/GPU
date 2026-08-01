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
// The step (spec §5.7's bank-conflict serialization)
//
//   1. LEADER ELECTION. Each bank takes the LOWEST-INDEXED residual lane that
//      maps to it. bank = word[BANK_SEL_W-1:0], so the lane's own word picks
//      its bank; a bank with no residual lane elects nobody. The choice of
//      leader cannot change the number of steps — a bank's residual words are
//      retired one distinct word per step whichever lane speaks for it — but
//      lowest-index is what the sim picks, so this cell picks it too and the
//      per-step masks match, not just their count.
//   2. BROADCAST MERGE. Every residual lane whose word equals a leader's word
//      retires with that leader. Because bank is a field OF the word, two
//      lanes with the same word are necessarily in the same bank, so comparing
//      a lane's FULL word against its own bank's leader is exactly the sim's
//      "the lane's bank was served this cycle AND that bank's served word is
//      the lane's word" test — the full-word compare subsumes the bank
//      compare. Lanes whose bank is claimed by a DIFFERENT word stay residual
//      and are deferred; that deferral is the conflict.
//
// Guarantees, structural rather than checked: serve is a subset of residual;
// residual != 0 implies serve != 0 (the lowest residual lane always leads its
// own bank, so at least one lane retires); and each selected bank retires
// exactly one distinct word, so no bank is asked for two rows in a cycle.
//
// CYCLE EQUALITY. Iterating residual <= residual & ~serve empties the mask in
// max-over-banks(distinct words mapping to that bank, after broadcast merge,
// over the active lanes) steps — which is the definition of spec §5.7's
// bank-conflict degree, and therefore of the unit occupancy
// shared_mem_bram_latency_cycles + bank_conflict_degree that the timing model
// charges. Nothing else in the drain path is allowed to add or drop a step.
//
// OUT-OF-RANGE LANES PARTICIPATE. `lane_word` is the FULL word index of every
// lane, range-checked nowhere here: an out-of-range lane elects and merges
// like any other, exactly as it does in the sim, so the step count is
// bit-exact. Suppressing the bank access for such a lane — returning 0 for a
// load, dropping a store (spec §5.7's clamp-tolerant no-fault path) — is the
// consumer's job, done from the routing this cell hands it. Likewise inactive
// lanes (§2.6): they are excluded by never entering `residual`.
//
// The consumer decodes `bank_sel` into bank enables and `bank_row` into the
// bank array's row port. `bank_word` is the elected leader's full word,
// offered so the consumer can range-check the elected word without re-muxing
// 32 words by leader index; `bank_row` is its in-range row field, offered so
// the address port needs no re-slicing. Both are pure wiring off the same
// elected register. `bank_lane` names the leader lane — informational: the
// capture crossbar routes by each served lane's OWN bank field, and the
// store-data winner is the highest-indexed merged lane (the functional
// model's ascending apply order), so neither datapath steers by the leader.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module smem_conflict_drain (
    // Step inputs (COMBINATIONAL: the consumer's committed drain state).
    // residual: lanes not yet served. lane_word: lane i's word index
    // (byte_addr >> 2) at [i*WORD_IDX_W +: WORD_IDX_W], meaningful for every
    // residual lane.
    input  logic [smem_pkg::LANES-1:0]                        residual,
    input  logic [smem_pkg::LANES*smem_pkg::WORD_IDX_W-1:0]   lane_word,

    // Lanes retiring this step (COMBINATIONAL: leaders plus their merges).
    output logic [smem_pkg::LANES-1:0]                        serve,

    // Per-bank routing for this step (COMBINATIONAL). Valid only for banks
    // set in bank_sel; every other bank's slices read zero.
    output logic [smem_pkg::BANKS-1:0]                        bank_sel,
    output logic [smem_pkg::BANKS*smem_pkg::WORD_IDX_W-1:0]   bank_word,
    output logic [smem_pkg::BANKS*smem_pkg::BANK_ROW_W-1:0]   bank_row,
    output logic [smem_pkg::BANKS*smem_pkg::LANE_W-1:0]       bank_lane
);

    localparam int LANES  = smem_pkg::LANES;       // 32
    localparam int BANKS  = smem_pkg::BANKS;       // 32
    localparam int WORD_W = smem_pkg::WORD_IDX_W;  // 30
    localparam int SEL_W  = smem_pkg::BANK_SEL_W;  // 5
    localparam int ROW_W  = smem_pkg::BANK_ROW_W;  // 8
    localparam int LANE_W = smem_pkg::LANE_W;      // 5

    // ---- per-lane views ----------------------------------------------------
    logic [WORD_W-1:0] lane_w [LANES];
    logic [SEL_W-1:0]  lane_b [LANES];

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gl;
    genvar gb;
    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane
        assign lane_w[gl] = lane_word[gl*WORD_W +: WORD_W];
        assign lane_b[gl] = lane_w[gl][SEL_W-1:0];
    end
    endgenerate

    // ---- the step ----------------------------------------------------------
    // Both sweeps run in one block, in order: the merge sweep reads the
    // election's result, which is what makes a merged lane's leader already
    // final when it is compared against.
    logic [WORD_W-1:0] sel_word [BANKS];
    logic [LANE_W-1:0] sel_lane [BANKS];

    always_comb begin
        serve    = '0;
        bank_sel = '0;
        for (int b = 0; b < BANKS; b++) begin
            sel_word[b] = '0;
            sel_lane[b] = '0;
        end

        // Leader election, ascending so the lowest-indexed residual lane in a
        // bank claims it.
        for (int i = 0; i < LANES; i++) begin
            if (residual[i] && !bank_sel[lane_b[i]]) begin
                bank_sel[lane_b[i]] = 1'b1;
                sel_word[lane_b[i]] = lane_w[i];
                sel_lane[lane_b[i]] = i[LANE_W-1:0];
                serve[i]            = 1'b1;
            end
        end

        // Broadcast merge: same word as the lane's own bank leader.
        for (int i = 0; i < LANES; i++) begin
            if (residual[i] && !serve[i] && bank_sel[lane_b[i]]
                && (sel_word[lane_b[i]] == lane_w[i])) begin
                serve[i] = 1'b1;
            end
        end
    end

    // ---- flattened routing out ---------------------------------------------
    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
        assign bank_word[gb*WORD_W +: WORD_W] = sel_word[gb];
        assign bank_row [gb*ROW_W  +: ROW_W ] = sel_word[gb][SEL_W +: ROW_W];
        assign bank_lane[gb*LANE_W +: LANE_W] = sel_lane[gb];
    end
    endgenerate

endmodule
