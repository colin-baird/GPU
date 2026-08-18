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
//   POP / FLUSH (COMBINATIONAL backward). `hd_pop` is the scheduler's
//   one-cycle per-warp pulse, applied at the same edge it is presented on.
//   `flush_valid`/`flush_warp` is the branch redirect resolved on the ALU
//   (§4.2 "Branch handling" point 3: the redirected warp's buffer is flushed
//   in the same cycle the redirect is asserted).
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
// 8 * 3 * 109 = 2,616 entry flops plus the 24 valid bits, and one level of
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
//   - `full_q` is slot DEPTH-1's valid bit, a bare flop output, and `occ_q`
//     — the whole valid array, exported for the §4.2 fetch scan — is the rest
//     of the same flops. Contiguity makes `occ_q[w][k-1]` mean exactly "warp w
//     holds at least k entries", so a consumer that has to ask about room for
//     more than one instruction asks with a bit index and no arithmetic.
//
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
// was about to push came from the same wrong path.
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

    // ---- two-deep head face out (REGISTERED forward, §4.2/§4.3) -----------
    // Pin-for-pin `issue_cluster`'s head-face inputs. Flattened warp-major:
    // warp w occupies bits [w*issue_pkg::IB_ENTRY_W +: issue_pkg::IB_ENTRY_W]
    // of each entry vector. An entry vector's contents are meaningful only
    // while its valid bit is set.
    output logic [NUM_WARPS-1:0]                       hd0_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    output logic [NUM_WARPS-1:0]                       hd1_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,

    // ---- decode backpressure out (REGISTERED forward, §4.2) ---------------
    // Committed per-warp fullness, read start-of-cycle by decode; a set bit
    // holds decode's pending entry and stalls fetch. No same-cycle pop credit
    // (header).
    output logic [NUM_WARPS-1:0]                       full_q,

    // ---- committed occupancy out (REGISTERED forward, §4.2) ---------------
    // The whole per-warp valid array behind `full_q`, slot 0 = head, read
    // start-of-cycle by the fetch stage's eligibility scan under the same
    // no-credit rule (header): `full_q` is `occ_q[w][DEPTH-1]`.
    //
    // The scan needs the rest of the array because it is asking a question
    // `full_q` cannot answer. A warp can already be owed instructions that
    // have left the stream and not yet reached a slot — one standing in
    // decode's pending register, one standing in the fetch register — and
    // each of those will take a slot ahead of anything fetched now. The room
    // test is therefore "at least DEPTH - n free", n being what is in flight
    // to that warp, and the packed invariant turns it into the single bit
    // `occ_q[w][DEPTH-1-n]`. `full_q` alone is the n = 0 case.
    output logic [NUM_WARPS-1:0][DEPTH-1:0]            occ_q,

    // ---- backward control in (COMBINATIONAL backward) ---------------------
    // `hd_pop` is `issue_cluster`'s pop pulse — the warp the §4.3 scan
    // selected, advancing that warp's pair by one at this cycle's edge; at
    // most one bit is set in the machine, but nothing here depends on that.
    input  logic [NUM_WARPS-1:0]                       hd_pop,
    // The §4.2 branch redirect, `issue_cluster`'s `rdr_valid`/`rdr_warp`:
    // clears the named warp's valids at this cycle's edge and beats a
    // same-cycle push and pop.
    input  logic                                       flush_valid,
    input  logic [WARP_W-1:0]                          flush_warp
);

    // Body aliases: qualify once (rtl_coding_standard.md § Imports).
    localparam int unsigned ENT_W = issue_pkg::IB_ENTRY_W;

    localparam logic [NUM_WARPS-1:0] WARP_ONE = {{(NUM_WARPS-1){1'b0}}, 1'b1};

    // ---- state: the packed per-warp entry arrays --------------------------
    logic [NUM_WARPS-1:0][DEPTH-1:0]            valid_q;
    logic [NUM_WARPS-1:0][DEPTH-1:0][ENT_W-1:0] entry_q;
    logic [NUM_WARPS-1:0][DEPTH-1:0]            valid_d;
    logic [NUM_WARPS-1:0][DEPTH-1:0][ENT_W-1:0] entry_d;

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

    assign push_here  = push_valid  ? (WARP_ONE << push_warp)
                                    : {NUM_WARPS{1'b0}};
    assign flush_here = flush_valid ? (WARP_ONE << flush_warp)
                                    : {NUM_WARPS{1'b0}};

    // ---- the write select, with both pop cases precomputed ----------------
    // `wr_oh` names the lowest slot this cycle's shifted image leaves free —
    // one-hot when a slot is free, all-zero when the warp is full, which is
    // what the packed invariant buys.
    //
    // BOTH answers are computed straight off the COMMITTED valid bits and
    // `hd_pop` selects between them. The scan is a function of registered
    // state whichever way it is written, so building a shifted image first and
    // scanning THAT puts the pop in series ahead of the scan, ahead of the
    // per-warp push decode, and ahead of a 109-bit mux — four ranks on the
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
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            for (int unsigned i = 0; i < DEPTH; i++) begin
                valid_d[w][i] = ~flush_here[w] &
                                (v_shift[w][i] | wr_sel[w][i]);
                entry_d[w][i] = ({ENT_W{wr_sel[w][i]}}   & push_bits)
                              | ({ENT_W{mv_sel[w][i]}}   & mv_src[w][i])
                              | ({ENT_W{hold_sel[w][i]}} & entry_q[w][i]);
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
        assign full_q[gw]                     = valid_q[gw][DEPTH-1];
    end
    endgenerate

    // The occupancy face is the valid array itself: one net, no logic, no
    // storage of its own. `full_q` above selects the top bit of the same
    // flops rather than reading this port, so the two exports are the same
    // state by construction and cannot drift apart.
    assign occ_q = valid_q;

endmodule
