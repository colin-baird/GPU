// scoreboard — the §8 state block as one registered unit: the per-(warp,
// register) GPRF PENDING bits and the three per-warp OUTSTANDING counters
// (tensor §4.6.1, copy §4.6.2, LSU §5.2/§5.2.1). Sim mirror: `Scoreboard`
// (sim/include/gpu_sim/timing/scoreboard.h) — the whole `ScoreboardBits` POD
// held in one `Reg<>`, which is exactly the set of flops this module holds.
//
// THE UNIT IS DELIBERATELY DUMB. Every architectural decision about WHETHER a
// bit should be set lives in the warp scheduler, on the issue side of this
// module's set face: the §4.3 RAW/WAW eligibility conjunction, the `has_rd &&
// rd != 0` arming rule, and §8's fully-inactive-global-load suppression are
// all scheduler logic that simply does not assert `sb_set_en`. What this
// module owns is the STORAGE and its timing: staged inputs during cycle N,
// latched at N's edge, visible to the scheduler's scan on N+1. That is §8's
// "clears are visible to the scheduler at the next cycle boundary" and its
// peer for sets, and it is why the scheduler's minimum RAW latency is one
// cycle (§4.7 "No forwarding").
//
// NO STALL PIN — BY DESIGN (§8, §4.7, timing_discipline row 8). This module
// has no `wb_stall_q` input at all: THE SCOREBOARD COMMITS UN-GATED. Every
// flop below updates on every cycle, frozen or not. The reasoning is the
// writeback arbiter's own, applied to the block that arbiter writes into: the
// arbiter keeps taking the port through a freeze (that is the point of the
// stall), and clearing the pending bit is part of the write it commits. The
// three counter families follow the same rule (rows 22/26/28/29) — a
// completion pulse stands for its one cycle whether or not that cycle is
// frozen, and its consumer's commit is never skipped, so each pulse is
// consumed EXACTLY once and never deferred. The composition is safe in the
// other direction too: an increment can never arrive on a FROZEN cycle,
// because increments happen at issue and issue is held by the freeze, so a
// frozen cycle carries decrements only. On the ARBITRATION cycle — the cycle
// the stall equation is computed, one edge before the domain freezes — an
// increment and a decrement CAN coincide: issue still runs there while a
// completion is being preempted. That is well-formed here because the two
// faces name independent state (a set names the issuing warp's rd, a clear
// names the committed writeback's dest, and §4.3 forbids issuing an op whose
// rd is already pending) and the counter families take both deltas in the
// same expression, so the sums compose.
//
// x0 IS EXCLUDED ON BOTH FACES (§7, §4.7). Register 0 is never pending: a set
// naming reg 0 is a no-op, and a clear naming dest 0 is a no-op. The CLEAR
// side's test is OURS, not the arbiter's — `wb_arbiter` pulses `cmt_valid_q`
// for an x0 winner too (it grants and commits the decision, and only
// suppresses the GPRF write drive), so a scoreboard that trusted the pulse
// alone would clear a bit that belongs to nobody. Bit 0 of every warp's
// pending word is consequently a constant zero; the scheduler's x0 read needs
// no special case.
//
// COMPLETION FACES — three families, five decrement edges. Their producers'
// classifications differ and the port comments carry each one, but the
// difference is invisible here: this module treats every input as "presented
// during cycle N, applied at N's edge". A same-cycle increment and decrement
// for one warp COMPOSE — both land in the same next value, exactly as the
// sim's two `next_mut()` writes to one counter do — and the LSU family's THREE
// decrement edges compose with each other and with an increment the same way
// (delta in [-3, +1]). The summing form below is what gives that composition;
// it is not an incidental style choice, and rewriting the counter update as a
// priority of mutually-exclusive arms would silently lose coincident edges.
//
// NO SATURATION LOGIC (§8, §3). The three counters are plain 8-bit wrapping
// adders. Each is bounded by the ISSUE GATE that refuses at its cap — the
// tensor and copy FIFO-occupancy gates and the per-warp `gather_entries`
// memory gate (§4.3) — and every one of those caps is held <= 255 by
// configuration validation, so no legal configuration can reach the wrap. A
// clamp here would be dead logic that hides a scheduler bug rather than
// surfacing it.
module scoreboard #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,
    parameter int unsigned NUM_REGS  = issue_pkg::NUM_REGS,
    parameter int unsigned DEST_W    = issue_pkg::DEST_W,
    parameter int unsigned CNT_W     = issue_pkg::OUTSTANDING_W
) (
    input  logic                clk,
    input  logic                rst_n,

    // ---- GPRF pending set face (§8, §4.3) ---------------------------------
    // From the warp scheduler at issue, REGISTERED-forward style: presented
    // during cycle N alongside the issue decision, latched at N's edge,
    // visible on `pending_q` from N+1. A set naming register 0 is discarded
    // here (the x0 rule); every other arming condition is the scheduler's.
    input  logic                sb_set_en,
    input  logic [WARP_W-1:0]   sb_set_warp,
    input  logic [DEST_W-1:0]   sb_set_reg,

    // ---- GPRF pending clear face (§8, §4.7) -------------------------------
    // Pin-for-pin `wb_arbiter`'s committed-writeback pulse (REGISTERED
    // forward; that module's registers never freeze). Clears
    // (cmt_warp_q, cmt_dest_q) when `cmt_valid_q && cmt_dest_q != 0` — the
    // x0 test is this module's, see the header.
    input  logic                cmt_valid_q,
    input  logic [WARP_W-1:0]   cmt_warp_q,
    input  logic [DEST_W-1:0]   cmt_dest_q,

    // ---- outstanding-TENSOR counter faces (§4.6.1, §8) --------------------
    // Increment: the scheduler at the issue of a TMEM writer (TMMA / TMEMLD /
    // TMEMZ). Decrement: `tensor_cmd_fe`'s completion, COMBINATIONAL backward
    // (timing_discipline row 22) — the orchestrator's FIFO head retires at
    // most one op per cycle, so the pulse is at most one warp wide.
    input  logic                tinc_en,
    input  logic [WARP_W-1:0]   tinc_warp,
    input  logic                tcomp_valid,
    input  logic [WARP_W-1:0]   tcomp_warp,

    // ---- outstanding-COPY counter faces (§2.7, §4.6.2, §8) ----------------
    // Increment: the scheduler at CPASYNC issue. Decrement: `copy_engine`'s
    // descriptor-completion pulse (its last scratchpad write committing),
    // REGISTERED forward (row 26) and already un-gated at its producer.
    // Completions serialize through the engine's single command-FIFO head, so
    // at most one fires per cycle. Gates exactly one instruction: CPWAIT.
    input  logic                cinc_en,
    input  logic [WARP_W-1:0]   cinc_warp,
    input  logic                ccomp_valid_q,
    input  logic [WARP_W-1:0]   ccomp_warp_q,

    // ---- outstanding-LSU counter faces (§4.3, §5.2, §5.2.1, §8) -----------
    // Increment: the scheduler at the issue of a GLOBAL load or store (a
    // shared-memory op takes the scratchpad FIFO and reaches neither
    // structure, so it never counts). THREE decrement edges, the three ways a
    // global entry can end:
    //   gdec_*  the gather file's WRITEBACK RELEASE, and that alone — a load's
    //           packet being taken by the arbiter. COMBINATIONAL backward
    //           (row 28): the release is known within the cycle the arbiter
    //           grants it, and the gather file publishes no release pin, so
    //           the composition folds the grant itself into this edge.
    //   gxd_*   the gather file's §5.2.1 x0 DROP: a load whose `rd` is `x0`
    //           and which had at least one live lane assembles in full and is
    //           then released WITHOUT EVER PRESENTING, so its entry ends at an
    //           event `gdec_*` cannot see. REGISTERED forward and
    //           FREEZE-EXEMPT — `lsu_gather_file` has no stall input, and the
    //           pulse stands on the drop's own cycle whether or not the
    //           freeze domain is frozen. Omitting this arm leaks one count
    //           per such load and wedges the warp's §4.3 gate at
    //           `gather_entries` of them.
    //   eret_*  the coalescing unit's ENTRY-RETIRE pulse (row 29), REGISTERED
    //           forward — the only completion a store has, and the only one a
    //           fully inactive load has. It names a warp and carries NO
    //           destination register, which is exactly why §8 suppresses the
    //           pending set for a fully inactive global load: the counter
    //           still counts that op and this edge still releases it, but no
    //           `cmt_*` clear will ever come for a bit set on its behalf.
    // The three edges partition the entries — a live-lane load ends at gdec_*
    // or gxd_*, never both; a store or a fully inactive entry ends at eret_* —
    // but they are INDEPENDENT IN TIME: any pair of them can fire on the same
    // cycle, for the same warp or for different warps, alongside an increment.
    input  logic                linc_en,
    input  logic [WARP_W-1:0]   linc_warp,
    input  logic                gdec_valid,
    input  logic [WARP_W-1:0]   gdec_warp,
    input  logic                gxd_valid_q,
    input  logic [WARP_W-1:0]   gxd_warp_q,
    input  logic                eret_valid_q,
    input  logic [WARP_W-1:0]   eret_warp_q,

    // ---- committed state out (§4.3, §8) -----------------------------------
    // REGISTERED forward: the committed planes, warp-major. The scheduler's
    // reads are combinational indexes INTO registered state (rs1/rs2/rd into
    // a warp's pending word; a counter compare against TWAIT/CPWAIT's
    // threshold or the gather budget) — never a wire race with a producer.
    // Bit 0 of every pending word is a constant zero (see header).
    output logic [NUM_WARPS-1:0][NUM_REGS-1:0] pending_q,
    // REGISTERED forward, same cycle and same value as `pending_q`: the READ
    // COPY for the scheduler's ELIG rank. One replica row per warp, sharing
    // the master's D-input, so the fitter can place each row beside the only
    // cone that reads it — warp gw's six 32:1 index muxes (two face entries x
    // rs1/rs2/rd) — while the master stays with its shared write decoders and
    // the exports every other consumer reads. `dont_merge` is LOAD-BEARING:
    // the two banks are bit-identical by construction and synthesis would
    // otherwise fold them back into one bank beside the write side.
    (* dont_merge *) output logic [NUM_WARPS-1:0][NUM_REGS-1:0] pending_x_q,
    output logic [NUM_WARPS-1:0][CNT_W-1:0]    outstanding_tensor_q,
    output logic [NUM_WARPS-1:0][CNT_W-1:0]    outstanding_copy_q,
    output logic [NUM_WARPS-1:0][CNT_W-1:0]    outstanding_lsu_q
);

    // Width-exact unit constants (no bare literals in the arithmetic below).
    localparam logic [CNT_W-1:0]     CNT_ONE  = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [NUM_WARPS-1:0] WARP_ONE = {{(NUM_WARPS-1){1'b0}}, 1'b1};
    localparam logic [NUM_REGS-1:0]  REG_ONE  = {{(NUM_REGS-1){1'b0}}, 1'b1};

    // ---- x0-qualified enables (§7, §4.7) -----------------------------------
    logic set_arm;
    logic clr_arm;
    assign set_arm = sb_set_en   && (sb_set_reg != {DEST_W{1'b0}});
    assign clr_arm = cmt_valid_q && (cmt_dest_q != {DEST_W{1'b0}});

    // ---- warp one-hots -----------------------------------------------------
    // Every face is at most one warp wide per cycle, so a shift decode is the
    // whole selection network; no priority or arbitration exists here.
    logic [NUM_WARPS-1:0] set_warp_oh;
    logic [NUM_WARPS-1:0] clr_warp_oh;
    logic [NUM_WARPS-1:0] tinc_oh;
    logic [NUM_WARPS-1:0] tdec_oh;
    logic [NUM_WARPS-1:0] cinc_oh;
    logic [NUM_WARPS-1:0] cdec_oh;
    logic [NUM_WARPS-1:0] linc_oh;
    logic [NUM_WARPS-1:0] gdec_oh;
    logic [NUM_WARPS-1:0] gxd_oh;
    logic [NUM_WARPS-1:0] edec_oh;

    assign set_warp_oh = set_arm      ? (WARP_ONE << sb_set_warp)  : {NUM_WARPS{1'b0}};
    assign clr_warp_oh = clr_arm      ? (WARP_ONE << cmt_warp_q)   : {NUM_WARPS{1'b0}};
    assign tinc_oh     = tinc_en      ? (WARP_ONE << tinc_warp)    : {NUM_WARPS{1'b0}};
    assign tdec_oh     = tcomp_valid  ? (WARP_ONE << tcomp_warp)   : {NUM_WARPS{1'b0}};
    assign cinc_oh     = cinc_en      ? (WARP_ONE << cinc_warp)    : {NUM_WARPS{1'b0}};
    assign cdec_oh     = ccomp_valid_q ? (WARP_ONE << ccomp_warp_q)  : {NUM_WARPS{1'b0}};
    assign linc_oh     = linc_en      ? (WARP_ONE << linc_warp)    : {NUM_WARPS{1'b0}};
    assign gdec_oh     = gdec_valid   ? (WARP_ONE << gdec_warp)    : {NUM_WARPS{1'b0}};
    assign gxd_oh      = gxd_valid_q  ? (WARP_ONE << gxd_warp_q)   : {NUM_WARPS{1'b0}};
    assign edec_oh     = eret_valid_q ? (WARP_ONE << eret_warp_q)  : {NUM_WARPS{1'b0}};

    // ---- register one-hots (the pending plane's column select) -------------
    // Zero when the face is disarmed, so a set/clear naming register 0 writes
    // nothing anywhere and bit 0 of every warp's word can never leave reset.
    logic [NUM_REGS-1:0] set_reg_oh;
    logic [NUM_REGS-1:0] clr_reg_oh;
    assign set_reg_oh = set_arm ? (REG_ONE << sb_set_reg) : {NUM_REGS{1'b0}};
    assign clr_reg_oh = clr_arm ? (REG_ONE << cmt_dest_q) : {NUM_REGS{1'b0}};

    // ---- GPRF pending plane (§8) -------------------------------------------
    // Clear then set, so a same-cycle set and clear of ONE (warp, register)
    // resolves SET-WINS: the clear belongs to the older writer that just
    // committed, the set to the newer writer just issued, and the newer one
    // is still outstanding. The case is unreachable under §4.3's WAW gate —
    // the scheduler scans committed state, so a warp whose `rd` is pending is
    // ineligible and cannot produce that set on the same cycle the bit is
    // being cleared — but the resolution is written down rather than left to
    // assignment order.
    //
    // The next value, factored out so the master bank and the scheduler's read
    // copy take ONE D-cone between them: the clear-then-set network is built
    // once and fans out to both, which is what makes the copy free of logic
    // and identical bit for bit.
    logic [NUM_WARPS-1:0][NUM_REGS-1:0] pending_d;
    always_comb begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            pending_d[w] =
                (pending_q[w] & ~(clr_warp_oh[w] ? clr_reg_oh : {NUM_REGS{1'b0}}))
                | (set_warp_oh[w] ? set_reg_oh : {NUM_REGS{1'b0}});
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pending_q   <= '0;
            pending_x_q <= '0;
        end else begin
            pending_q   <= pending_d;
            pending_x_q <= pending_d;
        end
    end

    // ---- the three outstanding-counter families (§8) -----------------------
    // One block: the three counter files update together under one shape, and
    // the whole point of the family is that they are peers. Each next value is
    // committed + (its increment) - (its decrements) in one expression, which
    // is what makes a same-cycle increment and decrement compose.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            outstanding_tensor_q <= '0;
            outstanding_copy_q   <= '0;
            outstanding_lsu_q    <= '0;
        end else begin
            for (int unsigned w = 0; w < NUM_WARPS; w++) begin
                outstanding_tensor_q[w] <= outstanding_tensor_q[w]
                    + (tinc_oh[w] ? CNT_ONE : {CNT_W{1'b0}})
                    - (tdec_oh[w] ? CNT_ONE : {CNT_W{1'b0}});
                outstanding_copy_q[w] <= outstanding_copy_q[w]
                    + (cinc_oh[w] ? CNT_ONE : {CNT_W{1'b0}})
                    - (cdec_oh[w] ? CNT_ONE : {CNT_W{1'b0}});
                outstanding_lsu_q[w] <= outstanding_lsu_q[w]
                    + (linc_oh[w] ? CNT_ONE : {CNT_W{1'b0}})
                    - (gdec_oh[w] ? CNT_ONE : {CNT_W{1'b0}})
                    - (gxd_oh[w]  ? CNT_ONE : {CNT_W{1'b0}})
                    - (edec_oh[w] ? CNT_ONE : {CNT_W{1'b0}});
            end
        end
    end

endmodule
