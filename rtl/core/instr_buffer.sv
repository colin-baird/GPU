// instr_buffer — the §4.2 per-warp instruction buffer, the whole set of them
// as one unit: NUM_WARPS independent FIFOs of DEPTH entries sitting between
// the decode stage and the §4.3 warp scheduler. Sim mirror:
// `InstructionBuffer` (sim/include/gpu_sim/timing/instruction_buffer.h), of
// which `WarpState` owns one per warp — the same aggregate, one module here
// because the head face the scheduler consumes is a single flattened
// per-warp vector.
//
// Three faces, each with its timing_discipline.md classification:
//
//   PUSH (REGISTERED forward, from decode). One entry per cycle, naming its
//   target warp. It lands in the lowest free slot of that warp.
//
//   HEAD (REGISTERED forward, to the scheduler). TWO entries per warp —
//   `hd0_*` the head, `hd1_*` the one behind it — because the issue path is
//   three ranks and a one-deep face would let a warp issue only every other
//   cycle; `issue_pkg`'s header states that contract in full. Each entry
//   vector is flattened warp-major, warp w occupying bits
//   [w*IB_ENTRY_W +: IB_ENTRY_W], which is the shape `warp_scheduler`
//   unpacks.
//
//   POP / FLUSH (backward). `hd_pop` is the scheduler's one-cycle per-warp
//   pulse, applied at the same edge it is presented on (COMBINATIONAL).
//   `flush_oh` is the §4.2 branch redirect as a REGISTERED one-hot-or-zero
//   produced at the front-end boundary: the named warp's buffer is flushed in
//   the cycle the vector stands, and the vector IS the per-warp flush enable,
//   so no compare stands anywhere on that path.
//
//   §8 PRE-READ (a rank of its own). The plane read that used to happen at
//   push time now happens a cycle earlier, off the fetch register, because
//   the decode rank puts two levels of masked OR between the rank's flops and
//   the pushed entry's register fields and an indexed read of the plane
//   behind those does not close. See THE PENDING-SOURCE BITS below.
//
// ---------------------------------------------------------------------
// WHY SHIFT-STYLE, AND WHY THAT IS LOAD-BEARING
//
// The entries of a warp are held in a PACKED array whose slot 0 is always
// the head: a pop shifts every entry one place toward slot 0, and a push
// writes the lowest slot the shift leaves free. The head face is therefore a
// pure wire off slot 0's and slot 1's flops, and the only selection network
// in the unit sits on the WRITE side.
//
// The alternative — a pointer FIFO with a head index — would put a
// DEPTH-to-1, IB_ENTRY_W-wide read mux between the storage and the head
// face. That face feeds the scheduler's eligibility conjunction directly,
// eight warps wide, and that cone is the unit's critical path; a read mux in
// front of it is added to a path with no room for it. Pushing the mux to the
// write side puts it on a path fed by a registered decode output whose only
// consumer is a flop input.
//
// The cost is stated plainly: every entry flop of a warp is re-written on
// that warp's pop, so the storage is DEPTH * IB_ENTRY_W flops per warp with
// ONE three-way one-hot select apiece — write, shift, hold — rather than a
// single-write RAM-like array. At the default geometry that is
// 8 * 3 * 110 = 2,640 entry flops plus the 24 valid bits, and one level of
// selection is all that stands between the push face and any of them.
//
// ---------------------------------------------------------------------
// THE PACKED INVARIANT, AND WHAT FALLS OUT OF IT
//
// A warp's valid bits are always contiguous from slot 0: the reachable
// states are 000, 100, 110, 111. Every transition preserves it — the shift
// drops slot 0 from a contiguous set, the write targets the first free slot,
// and a flush zeroes the whole set. Three properties follow BY CONSTRUCTION,
// with no logic asserting them:
//
//   - `hd0` is slot 0 and `hd1` is slot 1, always. The producer contract the
//     issue-side TBs assert on every cycle — whatever stood at `hd1` on the
//     cycle `hd_pop` pulsed stands at `hd0` on the next — is exactly what a
//     one-place shift does.
//   - A warp holding one instruction presents it as `hd0` with `hd1`
//     invalid; an empty warp presents both invalid.
//   - `full_q` is slot DEPTH-1's valid bit, a bare flop output, and `occ_d`
//     — the whole NEXT-STATE valid array, exported for the §4.2 fetch scan —
//     is the same net that feeds those flops. Contiguity makes `occ_d[w][k-1]`
//     mean exactly "warp w will hold at least k entries next cycle", so a
//     consumer that has to ask about room for more than one instruction asks
//     with a bit index and no arithmetic.
//
// ---------------------------------------------------------------------
// THE PENDING-SOURCE BITS THAT RIDE WITH EACH ENTRY (§8, §4.3)
//
// Beside every stored entry the buffer keeps three bits — one per register
// field the §4.3 RAW/WAW conjunction reads (`rs1`, `rs2`, `rd`) — holding
// that field's §8 PENDING bit. The issue stage's eligibility read is then a
// bare read of the head face, where it was three 32:1 muxes into the
// scoreboard's pending plane on the widest cone in the tree.
//
// THE CONTRACT, exactly. `pend_q[w][k][f]` during cycle t is
//
//     (pending(t-1) & ~clr(t-1)) [w][entry.f]
//
// — the scoreboard's pending word as committed at t-1, with the clear that
// lands at the t-1 -> t edge applied, and WITHOUT the set that lands at that
// same edge. The issue stage supplies the missing set itself: it holds the
// previous cycle's set port per warp, and its `pend | set_prev` OR reproduces
// the scoreboard's clear-then-set order (set wins) exactly.
//
// WHY IT CAN BE MAINTAINED AT ALL. The pending word moves through ONE set
// port (one warp, one register per cycle) and ONE clear port; a slot's
// contents move by hold, by shift-from-k+1, or by a push. So each bit is one
// AND-OR of its own previous value against two register compares — three
// slots by three fields per warp — and a PUSHED entry arrives with its three
// bits already formed, on `push_pend_bits`.
//
// WHERE THE PLANE IS READ. Exactly once, at the PRE-READ RANK below, one
// indexed read per instruction word — never at push time. The decode stage
// carries what that read returns through its own staging slots and hands the
// finished triple back on the push face; `decode_unit`'s header states the
// contract, its induction and the three cases it has to satisfy. The split
// exists because both selects of a push-time read are late: the warp select
// would ride behind decode's push mux and the register select behind two
// levels of the decode map's masked ORs, and the read ends at every pending
// flop of the warp.
//
// THE PRE-READ RANK. `pre_take` marks the cycle a word enters decode's rank;
// `pre_warp` and the three RAW register fields of that word (`pre_rs1_ix`,
// `pre_rs2_ix`, `pre_rd_ix` — no decode applied, since the form is not known
// yet) address the read. The warp select `pending_q[pre_warp]` and the
// clear mask are pure flop logic and resolve early. The register select is
// the only part launched by the instruction image's read register, and it is
// held to TWO adaptive-LUT levels by doing a 16:1 per half of the register
// file and DEFERRING the fifth field bit: the rank exports both halves per
// field and decode picks between them the next cycle. What each captured bit
// carries is `(pending(c) & ~clr(c))` at that register — the clear of the
// pre-read cycle is applied HERE, at the plane word, which is why no delayed
// copy of the clear port is needed on either side.
//
// THE INDUCTION, all three cases, for a slot whose value at t satisfies the
// contract:
//
//   HOLD   the slot's entry is unchanged, and
//          pending(t) & ~clr(t) = ((pending(t-1) & ~clr(t-1)) | set(t-1))
//                                 & ~clr(t)
//                               = (pend_q(t) | set_prev(t)) & ~clr(t)
//          which is `upd_k` below, with `set_prev` the set port of t-1.
//   SHIFT  slot k takes slot k+1's entry, so it takes `upd_{k+1}` — the same
//          expression evaluated against slot k+1's OWN fields.
//   PUSH   the entry is new, so its bits are READ: `pending_q` presented
//          during t IS pending(t), which already contains set(t-1), so the
//          push read takes the clear and MUST NOT take `set_prev` — applying
//          it would double-count the set already in the word.
//
// RESET zeroes the bits; a FLUSH leaves them, exactly as it leaves the entry
// data, because validity gates every read of the face and a slot re-entering
// the valid set is either pushed (read) or shifted into from a valid slot
// (carried). Register 0 of every pending word is a constant zero and both
// faces discard a register-0 name, so a field reading x0 tracks zero forever.
//
// ---------------------------------------------------------------------
// `full_q` is COMMITTED state read start-of-cycle, with NO same-cycle pop
// credit — a warp that is full at the start of a cycle reports full for that
// whole cycle even if the scheduler pops it. That conservatism is the sim's
// `is_full()` and it is what makes the decode-side backpressure test a read
// of a flop rather than a function of the scheduler's decision.
//
// ---------------------------------------------------------------------
// SAME-CYCLE PRIORITY (§4.2)
//
// FLUSH BEATS BOTH. A push and a pop presented on the same cycle as a flush
// of that warp are discarded with the rest of the warp's state: the redirect
// means every instruction the warp holds is wrong-path, and the entry decode
// was about to push came from the same wrong path. (Decode drops its own
// staged entries of that warp off the same registered one-hot, so in the
// machine no such push is presented at all; the priority below is what makes
// the unit's behavior defined regardless.)
//
// Otherwise the pop and the push COMPOSE in one edge, pop first: the shift
// frees a slot and the push lands in it. A warp at DEPTH-1 entries that pops
// and pushes on one cycle therefore stays at DEPTH-1.
//
// A push presented while that warp's `full_q` is set is a producer-contract
// violation — decode's backpressure exists precisely to prevent it. The
// behavior is defined rather than left to chance: the write targets the
// lowest slot free AFTER the shift, so such a push is accepted if a
// same-cycle pop freed a slot and silently dropped if none is free. Nothing
// downstream depends on which; what matters is that no entry is ever
// overwritten and the packed invariant survives.
module instr_buffer #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,
    // Spec §4.2's parameterizable buffer depth (default 3). DEPTH >= 2: the
    // head face is two entries deep, so a shallower buffer cannot present it.
    parameter int unsigned DEPTH     = 3
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // ---- decode push face in (REGISTERED forward, §4.2) --------------------
    // One decoded instruction per cycle from the decode stage, naming the warp
    // it belongs to. Gated upstream by `full_q` below.
    input  logic                                       push_valid,
    input  logic [WARP_W-1:0]                          push_warp,
    input  issue_pkg::ib_entry_t                       push_entry,
    // The §8 pending bits of the pushed entry's three register fields, formed
    // by the decode stage from this unit's own pre-read rank and maintained
    // by it across the staging slots (header). What arrives here is
    // `(pending(N) & ~clr(N))` at those fields, which is exactly what the
    // written slot must carry during N+1.
    input  logic [issue_pkg::IB_PEND_W-1:0]            push_pend_bits,

    // ---- scoreboard pending source in (§8) --------------------------------
    // What the pending bits beside each entry are maintained from (header).
    // `pending_q` is `scoreboard`'s committed plane, REGISTERED forward, read
    // ONLY by the pre-read rank below — one indexed read per instruction
    // word, a full cycle ahead of the push that consumes it.
    input  logic [NUM_WARPS-1:0][issue_pkg::NUM_REGS-1:0] pending_q,
    // The clear port EXACTLY as the scoreboard sees it (`wb_arbiter`'s
    // committed-writeback pulse, REGISTERED forward), including the §7 x0
    // discard the scoreboard applies to it: a clear naming register 0 is a
    // no-op there and must be a no-op here.
    input  logic                                       cmt_valid_q,
    input  logic [WARP_W-1:0]                          cmt_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               cmt_dest_q,
    // The PREVIOUS cycle's set port (REGISTERED forward): the issue stage's
    // `sb_set_*` face registered once, under the same x0 arm rule. It is the
    // set the scoreboard applied at the last edge, which the contract above
    // deliberately leaves out of `pend_q` and folds in here instead.
    input  logic                                       set_prev_valid_q,
    input  logic [WARP_W-1:0]                          set_prev_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               set_prev_reg_q,

    // ---- §8 pre-read rank (REGISTERED forward, from/to decode) ------------
    // `pre_take` is decode's `fd_take`: the cycle the word standing on the
    // fetch register enters its rank, and the enable of this rank. `pre_warp`
    // and the three RAW register fields of the same word address the read;
    // they are instruction-word bits with no decode applied, because the form
    // is not known until the cycle after (header). Only the LOW DEST_W-1 bits
    // of each field arrive: this rank reads both halves of the register file
    // unconditionally and hands both back — index [k] is register
    // {k, field[DEST_W-2:0]} — so the top field bit is decode's to apply, one
    // adaptive-LUT level after the flops instead of a third level on the
    // instruction image's own launch.
    input  logic                                       pre_take,
    input  logic [WARP_W-1:0]                          pre_warp,
    input  logic [issue_pkg::DEST_W-2:0]               pre_rs1_ix,
    input  logic [issue_pkg::DEST_W-2:0]               pre_rs2_ix,
    input  logic [issue_pkg::DEST_W-2:0]               pre_rd_ix,
    output logic [1:0]                                 pre_rs1_h_q,
    output logic [1:0]                                 pre_rs2_h_q,
    output logic [1:0]                                 pre_rd_h_q,

    // ---- two-deep head face out (REGISTERED forward, §4.2/§4.3) -----------
    // Pin-for-pin `issue_cluster`'s head-face inputs. Flattened warp-major:
    // warp w occupies bits [w*issue_pkg::IB_ENTRY_W +: issue_pkg::IB_ENTRY_W]
    // of each entry vector. An entry vector's contents are meaningful only
    // while its valid bit is set.
    output logic [NUM_WARPS-1:0]                       hd0_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    output logic [NUM_WARPS-1:0]                       hd1_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 pending bits of the two head entries' register fields, flattened
    // warp-major on the same footing as the entry vectors: warp w occupies
    // bits [w*issue_pkg::IB_PEND_W +: issue_pkg::IB_PEND_W], indexed by
    // `issue_pkg::IB_PEND_RS1` / `_RS2` / `_RD`. Meaningful only while the
    // matching valid bit is set, and read only together with its entry.
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd0_pend_q,
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd1_pend_q,

    // ---- decode backpressure out (REGISTERED forward, §4.2) ---------------
    // Committed per-warp fullness, read start-of-cycle by decode; a set bit
    // holds decode's pending entry and stalls fetch. No same-cycle pop credit
    // (header).
    output logic [NUM_WARPS-1:0]                       full_q,

    // ---- next-state occupancy out (COMBINATIONAL, §4.2) -------------------
    // The whole per-warp NEXT-STATE valid array, slot 0 = head: the same net
    // that feeds `valid_q`, exported for the fetch stage's eligibility scan.
    //
    // The scan needs the array because it is asking a question `full_q`
    // cannot answer. A warp can already be owed instructions that have left
    // the stream and not yet reached a slot — one in decode's rank, one in
    // its pending slot, one standing in the fetch register — and each of those
    // will take a slot ahead of anything fetched now. The room test is
    // therefore "at least DEPTH - n free", n being what is in flight to that
    // warp, and the packed invariant turns it into the single bit
    // `occ_d[w][DEPTH-1-n]`.
    //
    // It is the NEXT state rather than the committed one because the consumer
    // computes its eligibility one cycle ahead: a scan deciding at cycle N
    // what may be fetched at N+1 must read the occupancy N+1 will present,
    // and every push and pop of cycle N is already in this net. `full_q`
    // above stays COMMITTED — it is decode's backpressure test, which reads
    // start-of-cycle state by §4.2 — so the two exports deliberately describe
    // different cycles.
    output logic [NUM_WARPS-1:0][DEPTH-1:0]            occ_d,

    // ---- backward control in (COMBINATIONAL backward) ---------------------
    // `hd_pop` is `issue_cluster`'s pop pulse — the warp the §4.3 scan
    // selected, advancing that warp's pair by one at this cycle's edge; at
    // most one bit is set in the machine, but nothing here depends on that.
    input  logic [NUM_WARPS-1:0]                       hd_pop,
    // The §4.2 branch redirect as a REGISTERED one-hot-or-zero: clears the
    // named warp's valids at this cycle's edge and beats a same-cycle push
    // and pop. It IS the per-warp flush enable, so no compare and no decode
    // stands between the vector and the valid flops.
    input  logic [NUM_WARPS-1:0]                       flush_oh
);

    // Body aliases: qualify once (rtl_coding_standard.md § Imports).
    localparam int unsigned ENT_W  = issue_pkg::IB_ENTRY_W;
    localparam int unsigned PEND_W = issue_pkg::IB_PEND_W;
    localparam int unsigned P_RS1  = issue_pkg::IB_PEND_RS1;
    localparam int unsigned P_RS2  = issue_pkg::IB_PEND_RS2;
    localparam int unsigned P_RD   = issue_pkg::IB_PEND_RD;
    localparam int unsigned REG_W  = issue_pkg::DEST_W;
    localparam int unsigned NREGS  = issue_pkg::NUM_REGS;

    localparam logic [NUM_WARPS-1:0] WARP_ONE = {{(NUM_WARPS-1){1'b0}}, 1'b1};

    // ---- state: the packed per-warp entry arrays --------------------------
    logic [NUM_WARPS-1:0][DEPTH-1:0]            valid_q;
    logic [NUM_WARPS-1:0][DEPTH-1:0][ENT_W-1:0] entry_q;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            valid_d;
    logic [NUM_WARPS-1:0][DEPTH-1:0][ENT_W-1:0] entry_d;

    // The §8 pending bits that ride with each stored entry (header), and the
    // maintained value each slot would take if it held its entry: the shift
    // and the hold both read this array, one slot apart.
    logic [NUM_WARPS-1:0][DEPTH-1:0][PEND_W-1:0] pend_q;
    logic [NUM_WARPS-1:0][DEPTH-1:0][PEND_W-1:0] pend_d;
    logic [NUM_WARPS-1:0][DEPTH-1:0][PEND_W-1:0] pend_upd;

    // The free-slot select, the post-shift valid image and the per-bit select
    // terms the next-state AND-OR reads.
    logic [NUM_WARPS-1:0][DEPTH-1:0]            wr_oh_hold;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            wr_oh_pop;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            wr_oh;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            v_shift;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            wr_sel;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            mv_sel;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            hold_sel;
    logic [NUM_WARPS-1:0][DEPTH-1:0][ENT_W-1:0] mv_src;

    logic [NUM_WARPS-1:0]                       push_here;
    logic [NUM_WARPS-1:0]                       flush_here;
    logic [ENT_W-1:0]                           push_bits;

    // The entry travels as an opaque vector from here down: no member of
    // `ib_entry_t` is read anywhere in this unit, which is why the storage is
    // a plain packed array rather than an array of structs.
    assign push_bits = push_entry;

    assign push_here  = push_valid ? (WARP_ONE << push_warp)
                                   : {NUM_WARPS{1'b0}};
    // The redirect arrives already decoded, so the flush enable is the port.
    assign flush_here = flush_oh;

    // ---- the write select, with both pop cases precomputed ----------------
    // `wr_oh` names the lowest slot this cycle's shifted image leaves free —
    // one-hot when a slot is free, all-zero when the warp is full, which is
    // what the packed invariant buys.
    //
    // BOTH answers are computed straight off the COMMITTED valid bits and
    // `hd_pop` selects between them. The scan is a function of registered
    // state whichever way it is written, so building a shifted image first and
    // scanning THAT puts the pop in series ahead of the scan, ahead of the
    // per-warp push decode, and ahead of a 110-bit mux — four ranks on the
    // path that ends at every entry flop the warp owns. Selecting between two
    // ready answers costs one.
    always_comb begin
        wr_oh_hold = '0;
        wr_oh_pop  = '0;
        wr_oh      = '0;
        v_shift    = '0;
        wr_sel     = '0;
        mv_sel     = '0;
        hold_sel   = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            wr_oh_hold[w][0] = ~valid_q[w][0];
            wr_oh_pop[w][0]  = ~valid_q[w][1];
            for (int unsigned i = 1; i < DEPTH; i++) begin
                wr_oh_hold[w][i] = ~valid_q[w][i] & valid_q[w][i-1];
                if (i == DEPTH - 1) begin
                    // A pop always empties the top slot, so it is the lowest
                    // free one exactly when the entry that shifts into the
                    // slot below it was there to shift.
                    wr_oh_pop[w][i] = valid_q[w][DEPTH-1];
                end else begin
                    wr_oh_pop[w][i] = ~valid_q[w][i+1] & valid_q[w][i];
                end
            end
            for (int unsigned i = 0; i < DEPTH; i++) begin
                v_shift[w][i] = hd_pop[w] ? ((i == DEPTH - 1)
                                             ? 1'b0 : valid_q[w][i+1])
                                          : valid_q[w][i];
                wr_oh[w][i]   = hd_pop[w] ? wr_oh_pop[w][i]
                                          : wr_oh_hold[w][i];
                // The three cases are disjoint and exhaustive by construction:
                // a slot is written, or it takes the entry above it, or it
                // keeps what it holds.
                wr_sel[w][i]   =  push_here[w] & wr_oh[w][i];
                mv_sel[w][i]   = ~wr_sel[w][i] &  hd_pop[w];
                hold_sel[w][i] = ~wr_sel[w][i] & ~hd_pop[w];
            end
        end
    end

    // The shift source: slot i+1 for every slot but the top, whose data is
    // left alone on a pop (its valid is what makes it free, and holding the
    // stale bits saves a mux to constant). Pure rewiring — the top slot's
    // shift and hold sources are the same net, so its select collapses.
    always_comb begin
        mv_src = entry_q;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            for (int unsigned i = 0; i < DEPTH - 1; i++) begin
                mv_src[w][i] = entry_q[w][i+1];
            end
        end
    end

    // ---- the pending bits' maintenance (§8, header) -----------------------
    // The two faces' x0 discards, mirroring `scoreboard`'s own arm rules
    // (§7) pin for pin: a set or a clear naming register 0 is a no-op there,
    // so it must be a no-op here or a field reading x0 would false-block.
    logic set_arm;
    logic clr_arm;
    assign set_arm = set_prev_valid_q && (set_prev_reg_q != {REG_W{1'b0}});
    assign clr_arm = cmt_valid_q      && (cmt_dest_q     != {REG_W{1'b0}});

    logic [NUM_WARPS-1:0] set_here;
    logic [NUM_WARPS-1:0] clr_here;
    assign set_here = set_arm ? (WARP_ONE << set_prev_warp_q)
                             : {NUM_WARPS{1'b0}};
    assign clr_here = clr_arm ? (WARP_ONE << cmt_warp_q)
                             : {NUM_WARPS{1'b0}};

    // ---- the §8 pre-read rank: THE ONE INDEXED READ OF THE PLANE ----------
    // The word's three RAW register fields out of its warp's committed word,
    // one cycle before the push that consumes them (header). `set_prev` is
    // deliberately absent — `pending_q` presented this cycle ALREADY contains
    // that set, and applying it again would be a double count — while the
    // CLEAR of this cycle is applied here, at the plane word, so what leaves
    // the rank is `(pending & ~clr)` as of the pre-read cycle: exactly the
    // contract a staged entry owes on its first cycle.
    //
    // The two selects are deliberately unequal. The warp select and the clear
    // mask read flops only and resolve early, well before the instruction
    // image's read register presents its data; the register select is the
    // only part that path launches, and it is ONE 16:1 per half of the
    // register file — 16 data plus four select bits, two adaptive-LUT levels
    // and no more — with the fifth field bit deferred to the consumer.
    logic [NREGS-1:0]     pre_word;
    logic                 pre_clr_w;
    logic [NREGS-1:0]     pre_clr_oh;
    logic [NREGS-1:0]     pre_word_c;
    logic [NREGS/2-1:0]   pre_half_lo;
    logic [NREGS/2-1:0]   pre_half_hi;
    logic [1:0]           pre_rs1_h_d;
    logic [1:0]           pre_rs2_h_d;
    logic [1:0]           pre_rd_h_d;

    assign pre_word    = pending_q[pre_warp];
    assign pre_clr_w   = clr_arm && (cmt_warp_q == pre_warp);
    assign pre_clr_oh  = pre_clr_w
                       ? ({{(NREGS-1){1'b0}}, 1'b1} << cmt_dest_q)
                       : {NREGS{1'b0}};
    assign pre_word_c  = pre_word & ~pre_clr_oh;

    assign pre_half_lo = pre_word_c[NREGS/2-1:0];
    assign pre_half_hi = pre_word_c[NREGS-1:NREGS/2];

    assign pre_rs1_h_d = {pre_half_hi[pre_rs1_ix], pre_half_lo[pre_rs1_ix]};
    assign pre_rs2_h_d = {pre_half_hi[pre_rs2_ix], pre_half_lo[pre_rs2_ix]};
    assign pre_rd_h_d  = {pre_half_hi[pre_rd_ix],  pre_half_lo[pre_rd_ix]};

    // no-reset: the captured halves are consumed only on the first cycle of
    // the decode rank's occupancy, which its own reset-cleared valid and
    // freshness bits qualify.
    always_ff @(posedge clk) begin
        if (pre_take) begin
            pre_rs1_h_q <= pre_rs1_h_d;
            pre_rs2_h_q <= pre_rs2_h_d;
            pre_rd_h_q  <= pre_rd_h_d;
        end
    end

    // Per slot, the value its bits take if it keeps its entry: three compares
    // of the slot's OWN fields against the two ports. A slot that shifts down
    // takes the slot above's copy of this, which is why it is an array rather
    // than folded into the next-state select.
    logic [NUM_WARPS-1:0][DEPTH-1:0] unused_slot_bits;

    genvar gpw;
    genvar gpk;
    generate
    for (gpw = 0; gpw < NUM_WARPS; gpw++) begin : g_pend_w
        for (gpk = 0; gpk < DEPTH; gpk++) begin : g_pend_k
            // The slot's entry as a SCALAR struct: a member select of an
            // ARRAY ELEMENT is outside the frontend-intersection subset
            // (rtl_coding_standard.md § The subset is pinned empirically),
            // and the fields no compare reads are sunk rather than waived.
            issue_pkg::ib_entry_t se;
            assign se = entry_q[gpw][gpk];
            assign unused_slot_bits[gpw][gpk] = ^se;

            assign pend_upd[gpw][gpk][P_RS1] =
                (pend_q[gpw][gpk][P_RS1]
                 || (set_here[gpw] && (set_prev_reg_q == se.rs1)))
                && !(clr_here[gpw] && (cmt_dest_q == se.rs1));
            assign pend_upd[gpw][gpk][P_RS2] =
                (pend_q[gpw][gpk][P_RS2]
                 || (set_here[gpw] && (set_prev_reg_q == se.rs2)))
                && !(clr_here[gpw] && (cmt_dest_q == se.rs2));
            assign pend_upd[gpw][gpk][P_RD] =
                (pend_q[gpw][gpk][P_RD]
                 || (set_here[gpw] && (set_prev_reg_q == se.rd)))
                && !(clr_here[gpw] && (cmt_dest_q == se.rd));
        end
    end
    endgenerate

    // ---- next state: ONE three-way one-hot select per bit -----------------
    // The header's same-cycle priority is carried by the select terms rather
    // than by statement order, which is what collapses the shift and the write
    // into a single level of selection in front of the flop:
    //
    //   - a pop and a push COMPOSE because `wr_oh` was computed against the
    //     shifted image, so the write lands in the slot the shift frees;
    //   - FLUSH BEATS BOTH because it masks the valid bits outright, and the
    //     valid bits are the whole truth about what a warp holds. It touches
    //     no entry data: a flushed slot may still take this cycle's write,
    //     and the bits land in a slot nothing will read.
    always_comb begin
        valid_d = '0;
        entry_d = '0;
        pend_d  = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            for (int unsigned i = 0; i < DEPTH; i++) begin
                valid_d[w][i] = ~flush_here[w] &
                                (v_shift[w][i] | wr_sel[w][i]);
                entry_d[w][i] = ({ENT_W{wr_sel[w][i]}}   & push_bits)
                              | ({ENT_W{mv_sel[w][i]}}   & mv_src[w][i])
                              | ({ENT_W{hold_sel[w][i]}} & entry_q[w][i]);
                // The pending bits take the SAME three-way select as the
                // entry they describe, so the two can never separate: a
                // written slot takes the pushed triple, a shifted slot takes
                // slot i+1's maintained value, a held slot takes its own. The
                // top slot's shift source is itself, exactly as `mv_src`
                // leaves its data alone.
                pend_d[w][i] = ({PEND_W{wr_sel[w][i]}}   & push_pend_bits)
                             | ({PEND_W{mv_sel[w][i]}}   & ((i == DEPTH - 1)
                                                            ? pend_upd[w][i]
                                                            : pend_upd[w][i+1]))
                             | ({PEND_W{hold_sel[w][i]}} & pend_upd[w][i]);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_q <= '0;
        end else begin
            valid_q <= valid_d;
        end
    end

    // no-reset: entry_q[w][i] is consumed only while valid_q[w][i] (reset) is
    // set — the head face's entry vectors are qualified by hd0_valid_q /
    // hd1_valid_q, and full_q reads valids alone. Per-warp clock enable: a
    // warp's entries can only change on its own pop or its own push, so the
    // enable below is behavior-identical to an unconditional update.
    always_ff @(posedge clk) begin
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (hd_pop[w] || push_here[w]) begin
                entry_q[w] <= entry_d[w];
            end
        end
    end

    // The pending bits carry NO clock enable where `entry_q` carries one: the
    // scoreboard commits UN-GATED (§8), so a slot's bits move on cycles the
    // slot itself does not — through a freeze, and for every warp at once.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pend_q <= '0;
        end else begin
            pend_q <= pend_d;
        end
    end

    // ---- the head face: bare flop reads, no selection ---------------------
    // The point of the shift structure. Slot 0 is the head and slot 1 the
    // entry behind it for every reachable state, so the face is fan-out.
    genvar gw;
    generate
    for (gw = 0; gw < NUM_WARPS; gw++) begin : g_face
        assign hd0_valid_q[gw]                = valid_q[gw][0];
        assign hd1_valid_q[gw]                = valid_q[gw][1];
        assign hd0_entry_q[gw*ENT_W +: ENT_W] = entry_q[gw][0];
        assign hd1_entry_q[gw*ENT_W +: ENT_W] = entry_q[gw][1];
        assign hd0_pend_q[gw*PEND_W +: PEND_W] = pend_q[gw][0];
        assign hd1_pend_q[gw*PEND_W +: PEND_W] = pend_q[gw][1];
        assign full_q[gw]                     = valid_q[gw][DEPTH-1];
    end
    endgenerate

    // The occupancy face is the next-state valid array itself: one net, no
    // logic and no storage of its own, taken from the same expression that
    // feeds every valid flop, so it cannot drift from what those flops take.
    // `full_q` above reads the COMMITTED flops instead — a different cycle,
    // deliberately, because decode's backpressure and the fetch scan ask
    // different questions (port comments).
    assign occ_d = valid_d;

endmodule
