// l1_tag_array — the L1 data cache's tag store and its lookup pipeline (spec
// §5.3 *Tag array — registered, fill-priority arbitration*, and the tag
// install of §5.3.1's two fill paths). One direct-mapped tag per set, one
// valid bit per set, one lookup port and one install port, and the
// fill-priority arbitration between them.
//
// It answers exactly one question — "is the line this command addresses
// resident?" — and owns exactly one piece of state, the tag/valid entry per
// set. Everything else the §5.3 flows need lives above it: the address split
// (the controller does AGEN and hands over a set index and a tag), the MSHRs
// and their chains (§5.3.1), the pins, the write buffer, and the line data
// itself (`l1_data_array`, which is address-agnostic by construction and
// cannot know whether a line is resident).
//
// Sim mirror: `L1Cache`'s `tags_` (sim/src/timing/cache.cpp —
// `Reg<std::vector<CacheTag>>`, the whole vector one register), the tag
// install in `complete_fill()`, and the fill-conflict early return at the top
// of `process_load()` / `process_store()` keyed on the `fill_installed_set_`
// wire, whose refusals are counted by `fill_conflict_retry_cycles`. The sim
// carries no line data and no tag RAM; it is the authority on WHICH command
// is refused on which cycle, and this unit is where that rule becomes a
// comparator and a synchronous RAM. Two things in the sim's `CacheTag` are
// deliberately NOT here — see WHAT THE VECTOR DOES NOT CARRY below.
//
// ---------------------------------------------------------------------
// GEOMETRY AND THE ADDRESS SPLIT
//
// Direct-mapped, `LINES` sets of `LINE_BYTES` bytes. A byte address splits
// into { tag, set, offset } with the offset lowest, so the set index is
// `addr[$clog2(LINE_BYTES) +: $clog2(LINES)]` and the tag is everything
// above. At the shipped shape (spec §5.3's 32 KB as 256 x 128 B over a 32-bit
// address space) that is 7 offset bits, 8 set bits and a **17-BIT TAG** — the
// stored word this unit is built around.
//
// The split itself is the CONTROLLER's: this unit takes `cmd_set_q` and
// `cmd_tag_q` already separated, exactly as `l1_data_array` takes a row index
// and never an address. The parameters are here anyway because the tag WIDTH
// is derived from them, and deriving it in one place is what keeps the two
// units' geometry from drifting apart silently.
//
// ---------------------------------------------------------------------
// THE CYCLE CONTRACT — the schedule this unit is pinned to
//
// Writing N for the cycle a lookup is PRESENTED (the cycle its `cmd_valid_q`
// / `cmd_set_q` / `cmd_tag_q` stand on the controller's flop outputs):
//
//   N     PRESENT AND DECIDE. `cmd_stall` resolves combinationally from the
//         two registered command groups. If it is low the lookup is ACCEPTED:
//         the tag RAM's read is issued at the edge ending N, and the set's
//         valid bit is sampled out of the fabric vector at that same edge.
//         Both therefore see the tag state AT THE START OF CYCLE N. An
//         install presented on this same cycle writes at this same edge and
//         is visible to every lookup presented at N+1 or later.
//   N+1   COMPARE. The RAM presents the resident tag on its read register
//         (`OUTPUT_REG = 0`, a one-cycle read). One TAG_W-wide equality
//         against the staged request tag, ANDed with the staged valid bit,
//         terminating in the result rank. Nothing else is in this cone.
//   N+2   PUBLISH. `lu_valid_q` pulses for exactly one cycle, carrying
//         `lu_hit_q`, `lu_line_valid_q` and `lu_rtag_q`.
//
// A lookup may be presented EVERY cycle: the two stages are a pipeline, not
// an occupancy, so the unit sustains one lookup per cycle indefinitely and
// results emerge in presentation order. There is no reordering and no
// variable latency, which is why the unit carries no opaque request tag: a
// response is identifiable by its fixed distance from the command that
// produced it, and per-command metadata rides the controller's own pipeline
// instead of being copied through this one.
//
// THE ARCHITECTURAL CYCLE OF A LOOKUP IS N. That is the cycle whose tag state
// decides it, the cycle the fill-priority rule arbitrates, and the cycle a
// refused command is charged. N+1 and N+2 are where the answer is computed
// and published.
//
// WHERE THE SPEC'S "SAME CYCLE" LANDS. §5.3 fixes the DECISION POINT, not the
// delivery: "every lookup in a given cycle resolves its hit/miss decision
// against the tag state latched at the start of that cycle; a fill installs
// its tag for the next cycle". A synchronous RAM cannot present a read result
// in the cycle its read is issued, so the compare and the publication
// necessarily trail — but that is a delivery schedule, not a different
// decision. The state this unit decides against IS the state at the start of
// cycle N, and nothing can slip between the decision and the state it read:
// the only install that could is the one writing at edge N, and `cmd_stall`
// refuses that command outright. A fill presented at N likewise becomes the
// set's state from N+1 on, which is the spec's second clause verbatim. §5.3
// carries an RTL note recording this mapping.
//
// ---------------------------------------------------------------------
// THE FILL ALWAYS WINS, AND THE RDW CORNER IS UNREACHABLE
//
// `prim_ram_sdp`'s MIXED-PORT read-during-write is DONT_CARE: a read accepted
// on the same edge as a write to the SAME address returns an UNDEFINED word.
// Reads and writes to DIFFERENT addresses are unconditionally defined — the
// wrapper's two ports are independent — so exactly one coincidence is
// undefined, and this unit refuses exactly that one:
//
//     cmd_stall = ins_valid_q && (cmd_set_q == ins_set_q)
//
// Different-set installs and lookups proceed concurrently at full rate; a
// same-set pair costs the command one cycle and the fill nothing.
//
// ONE COMPARATOR IS ENOUGH, and the reason is structural rather than lucky:
// AN INSTALL IS A SINGLE-EDGE WRITE. A lookup's only exposure to the array is
// the read it issues at the edge ending its own presentation cycle, so a read
// edge and a write edge can coincide on exactly one cycle — the one where
// both commands are presented together. A lookup that is past that edge holds
// its tag in the RAM's read register, which the wrapper's hold semantics
// update on an accepted read and on nothing else, so an install at a LATER
// edge cannot reach it: the compare stage needs no term of its own. This is
// where the unit differs from the `cmd_port_conflict` pattern it otherwise
// mirrors — `l1_data_array` needs a term per stage because a SCATTER there
// has array writes outstanding across three of them, and an install here has
// them outstanding for one edge.
//
// THE PHYSICAL AND THE ARCHITECTURAL HALVES OF THE RULE ARE THE SAME EVENT,
// which is why one wire serves both. The fill's tag is the state of that set
// from N+1 on, so a lookup decided at N against the pre-fill state would
// report a stale verdict for a set the fill has already claimed — and the
// same edge is the one whose RDW is undefined. §5.3 resolves both by
// rejecting the command.
//
// WHY THE FILL'S TAG IS NOT BYPASSED INTO THE COMPARE. It could be: the
// install's set and tag stand on registered inputs during cycle N, so a
// same-set lookup's post-fill verdict is `cmd_tag_q == ins_tag_q` with the
// valid bit forced — no RAM read, no refusal, one mux. §5.3 forbids it in as
// many words: the reject-and-retry contract "replaces the earlier implicit
// 'write-first tag array' assumption (a lookup seeing a same-cycle fill) with
// an explicit one-cycle command retry". The retry is not a concession to the
// RAM, it is load-bearing upstream — §5.3.1's registered MSHR file is safe
// only because no command reaches `find_chain_tail` in a cycle a primary for
// its set is freed, and that is precisely the cycle this wire refuses.
// Bypassing would re-open the orphaned-secondary hang while looking like an
// optimization.
//
// THE REFUSAL IS THE BACKWARD WIRE, AND IT HAS TO BE. §5.3 charges the racing
// command "one cycle later, when it reads the committed post-fill tags", and
// the timing model charges the same: `fill_conflict_retry_cycles` counts one
// cycle per refusal and the coalescer re-stages within the same tick, so the
// retried command reaches the tags at N+1. A REGISTERED retry output would
// reach the controller at N+1 and be re-presented at N+2 — two cycles, a
// cycle-level divergence from both the spec sentence and the timing model —
// so the refusal travels as a COMBINATIONAL BACKWARD wire, computed from two
// registered inputs and consumed the same cycle by the controller's
// command-hold. That is the discipline's own shape for back-pressure
// (`timing_discipline.md`; `l1_data_array`'s `cmd_stall` is its sibling), and
// it is the ONLY backward term this unit has: there is no occupancy, no
// capacity and no structural busy here. A lookup is accepted on every cycle
// `cmd_stall` is low, and an install is accepted unconditionally on every
// cycle, forever.
//
// OBSERVABILITY. A cycle carrying a presented command with `cmd_stall` high
// is the RTL counterpart of one `fill_conflict_retry_cycles` increment. The
// controller owns the counter; this unit owns the rule.
//
// ---------------------------------------------------------------------
// THE VALID BITS ARE A FABRIC REGISTER VECTOR, NOT PART OF THE RAM WORD
//
// One `logic [LINES-1:0] valid_q`, cleared by reset in a single cycle. The
// reason is BULK INVALIDATION: block RAM has no reset — `prim_ram_sdp`'s
// artifact 4 documents its all-zero state as a POWER-UP property, not a
// resettable one — so a valid bit living inside the RAM word would make
// "invalidate every line" a `LINES`-cycle sweep that must additionally
// arbitrate for the write port against fills. In fabric it is one cycle and
// no port at all. The price is `LINES` flops and one `LINES`:1 read mux of a
// single bit.
//
// THE TAG AND ITS VALID BIT ARE ONE LOGICAL ENTRY SPLIT ACROSS TWO PHYSICAL
// STRUCTURES, and this unit reads BOTH at cycle N — the RAM through its
// accepted read, the vector through a combinational index into flop outputs —
// so a single flop carries the valid bit forward and the set index never has
// to travel. Reading the vector in the COMPARE cycle instead would be
// functionally EQUIVALENT, and only because of the refusal: the two readings
// differ by exactly those installs committed at edge N, and a same-set
// install at edge N is the one `cmd_stall` refuses. Reading at N is the
// cheaper and shallower of the two correct choices — it stores 1 bit rather
// than SET_W, and it leaves the LINES:1 read mux alone in the presentation
// cycle instead of in parallel with the compare cycle's other cone (the RAM's
// flow-through Tco plus the tag equality). That the choice is safe at all
// rests on `cmd_stall`, which is worth saying out loud: delete the refusal
// and BOTH readings break, in different ways.
//
// THE INSTALL SIDE IS UNCONDITIONAL AND ATOMIC: the RAM write and the
// valid-bit set commit at the same edge, so no consumer can observe a new tag
// under a stale valid bit or a set valid bit over a stale tag. Splitting them
// by even one cycle is visible to the very next lookup.
//
// WHAT THE VECTOR DOES NOT CARRY. The `pinned` bit of the sim's `CacheTag` is
// NOT here. §5.3.1's pin is the OR of a chain pin and a per-set
// outstanding-write count; both are owned and updated by the cache controller
// on cycles that have nothing to do with a tag lookup, and neither is read by
// one. What a pin decision needs from the tags is whether the set currently
// holds a DIFFERENT line, which is exactly `lu_line_valid_q` and `lu_hit_q` —
// and `lu_rtag_q` reconstructs the resident line address for §5.3.1's
// pin-stall trace event.
//
// INVALIDATION OUTSIDE RESET: THE EPOCH BOUNDARY, AND NOTHING ELSE. There is
// still no cache invalidate INSTRUCTION — §5.3's RTL note is explicit that L1
// validity is cleared by MECHANISMS, never by an ISA operation — and there are
// exactly two of them: kernel launch (§6.8) and `GBARRIER` release (§4.9.1).
// Reset covers the launch half under this harness's one-launch-per-power-up
// contract; the release half is the `flash_inv` input below, which clears the
// whole vector in a single cycle. That is precisely the property this
// structure was chosen for, and it is the whole of the addition: one input,
// one clear, no port, no sweep.
//
// ---------------------------------------------------------------------
// AN INSTALL MAY TARGET AN ALREADY-VALID SET
//
// That is the ordinary conflict-miss replacement (§5.3 *Allocation policy*:
// allocate on any miss): the direct-mapped set's single entry takes the new
// tag, and the line it replaced is simply gone. There is nothing to write
// back — the cache is WRITE-THROUGH, so every stored byte has already been
// queued to external memory — and eviction of a line whose write-through is
// still in flight is prevented ABOVE this unit by §5.3.1's write-ack pin,
// never by anything here. An install is therefore never refused, never
// conditional on the current contents, and never inspects them.
//
// ---------------------------------------------------------------------
// WHY OUTPUT_REG IS 0
//
// A ONE-CYCLE READ, with the block's own output register bypassed. Three
// independent reasons, any one sufficient:
//
//   - SCHEDULE. The read's consumer is a TAG_W equality plus one AND
//     terminating in a flop — two logic levels. `OUTPUT_REG = 1` would buy
//     that cone a cycle of margin it does not need and charge every L1 access
//     a cycle it does: the verdict would land at N+3, on the path a load's
//     hit latency is made of. This is the opposite trade from
//     `l1_bank_array`, where the register is pinned to 1 because its
//     consumer is a 32-way AND-OR extraction across 1,024 bits.
//   - FREEZE. `prim_ram_sdp`'s read pipeline has no clock enable, so at
//     `OUTPUT_REG = 1` its second stage advances on every edge and a datum
//     can be pushed through by a cycle that accepted nothing. At
//     `OUTPUT_REG = 0` the wrapper's only read state is the one register an
//     accepted read updates, which holds indefinitely otherwise — the same
//     argument `tensor_mem` and `smem_bank_array` make, and what keeps this
//     unit safe under any future §4.7 freeze without a wrapper change.
//   - FIT. The configuration is fit-confirmed: P6 (`rtl-tensor-mem`) placed
//     64 `OUTPUT_REG = 0` instances and P14 the scratchpad's 16, both at one
//     block per 256-deep instance-equivalent, so the block count asserted
//     below rests on measured ground rather than on the datasheet alone.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS (unguarded — the producer owns them)
//
//   - `cmd_valid_q` is presented only from the controller's flops, and is
//     low while `rst_n` is low. A command presented on a cycle `cmd_stall`
//     is high is REFUSED, not queued: the controller must hold it and
//     re-present it (there is no internal replay).
//   - `ins_valid_q` is likewise a flop output and low during reset (the RAM
//     has no reset; a write during reset would land). It is accepted
//     unconditionally whenever asserted.
//   - `cmd_set_q` / `ins_set_q` are direct-mapped set indices, and
//     `cmd_tag_q` / `ins_tag_q` the corresponding address tags, both already
//     split out of the byte address by the controller.
//   - At most one install is presented per cycle; the fill port's
//     one-line-per-cycle cap (§5.3 *Fill-port cadence*) is the controller's
//     to enforce.
module l1_tag_array #(
    // Byte-address width the tag is cut from.
    parameter int unsigned ADDR_W     = 32,
    // Cache lines (direct-mapped sets). 256 x 128 B = spec §5.3's 32 KB.
    parameter int unsigned LINES      = 256,
    // Bytes per cache line; fixes the offset field.
    parameter int unsigned LINE_BYTES = 128
) (
    input  logic                                                     clk,
    input  logic                                                     rst_n,

    // Lookup command in (REGISTERED forward: the cache controller's flop
    // outputs). Accepted on any cycle `cmd_stall` is low; one lookup may be
    // accepted per cycle.
    input  logic                                                     cmd_valid_q,
    input  logic [$clog2(LINES)-1:0]                                 cmd_set_q,
    input  logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0]       cmd_tag_q,

    // Fill install in (REGISTERED forward). Never refused — the fill always
    // wins (§5.3). Writes the tag and sets the set's valid bit at the same
    // edge, over whatever the set held.
    input  logic                                                     ins_valid_q,
    input  logic [$clog2(LINES)-1:0]                                 ins_set_q,
    input  logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0]       ins_tag_q,

    // Flash invalidate in (REGISTERED forward, one cycle wide): §4.9.1's
    // release event, which clears EVERY set's valid bit at this cycle's edge.
    // It outranks a same-cycle install by construction — the release condition
    // requires the SM to be drained, so no fill can be in flight when it
    // arrives, and giving the epoch boundary the priority costs one term and
    // removes the question. The tag RAM is untouched: a tag under a clear
    // valid bit is unreadable, so nothing has to be rewritten.
    input  logic                                                     flash_inv,

    // Lookup response out (REGISTERED forward). Valid for one cycle, TWO
    // cycles after the presentation cycle of an accepted lookup; responses
    // are in presentation order at one per cycle.
    output logic                                                     lu_valid_q,
    // 1 = the addressed line is resident (the set was valid AND its tag
    // matched, both as of the lookup's own presentation cycle).
    output logic                                                     lu_hit_q,
    // The set's valid bit as sampled at the lookup's cycle. A miss with this
    // clear is an install into an empty set; a miss with it set is a
    // conflict miss over the line `lu_rtag_q` names (§5.3.1's pin check and
    // pin-stall trace event).
    output logic                                                     lu_line_valid_q,
    // The resident tag the compare ran against. Meaningless when
    // `lu_line_valid_q` is clear.
    output logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0]       lu_rtag_q,

    // Backward control (COMBINATIONAL: driven by this unit, read by the cache
    // controller the same cycle). Asserted = the PRESENTED command cannot be
    // accepted this cycle because a fill is installing into its set; the
    // controller holds it and re-presents it next cycle, when it reads the
    // committed post-fill tags (§5.3). It is a function of `cmd_set_q` and of
    // the install group only — NOT of `cmd_valid_q` — so it can be
    // interrogated for a hypothetical command, and the controller must not
    // derive `cmd_set_q` combinationally from it, which would loop.
    output logic                                                     cmd_stall
);

    localparam int unsigned SET_W = $clog2(LINES);
    localparam int unsigned OFF_W = $clog2(LINE_BYTES);
    localparam int unsigned TAG_W = ADDR_W - SET_W - OFF_W;

    // Elaboration guards. Static-assert idiom (as in `l1_data_array`): an
    // instance of a module that does not exist, so a violated guard fails
    // elaboration under the assertion's NAME and costs nothing when it holds.
    localparam int BAD_LINE_COUNT = ((1 << SET_W) != LINES) ? 1 : 0;
    localparam int BAD_LINE_BYTES = ((1 << OFF_W) != LINE_BYTES) ? 1 : 0;
    localparam int BAD_TAG_WIDTH  = (ADDR_W <= (SET_W + OFF_W)) ? 1 : 0;
    generate
    if (BAD_LINE_COUNT != 0) begin : g_line_count_guard
        l1_tag_array_lines_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_LINE_BYTES != 0) begin : g_line_bytes_guard
        l1_tag_array_line_bytes_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_width_guard
        l1_tag_array_address_must_leave_at_least_one_tag_bit u_static_assert ();
    end
    endgenerate

    // ---- the fill-priority rule (cycle N) ----------------------------------
    // The whole of it: one SET_W equality, qualified by the install's own
    // valid. See THE FILL ALWAYS WINS for why no further stage needs a term.
    logic lookup_accept;

    assign cmd_stall     = ins_valid_q && (cmd_set_q == ins_set_q);
    assign lookup_accept = cmd_valid_q && !cmd_stall;

    // ---- the valid vector --------------------------------------------------
    // Fabric flops, so reset — and §4.9.1's release — clears every line in one
    // cycle (see THE VALID BITS ARE A FABRIC REGISTER VECTOR). Those two are
    // the only clears; there is no invalidate instruction.
    logic [LINES-1:0] valid_q;

    always_ff @(posedge clk) begin
        if (!rst_n || flash_inv) begin
            valid_q <= '0;
        end else if (ins_valid_q) begin
            valid_q[ins_set_q] <= 1'b1;
        end
    end

    // ---- the tag store -----------------------------------------------------
    // One `prim_ram_sdp` (contract rule 2: the tags are storage, so they live
    // in a wrapper). A tag is written WHOLE, so this is the plain wrapper and
    // not the byte-enabled sibling. The read is issued on the lookup's own
    // presentation cycle and its data stands on `rtag_q` for the compare
    // cycle; a cycle that accepts no lookup updates nothing, so the value
    // holds — which is why the compare stage needs no copy of it.
    logic [TAG_W-1:0] rtag_q;

    prim_ram_sdp #(
        .WIDTH     (TAG_W),
        .DEPTH     (LINES),
        .OUTPUT_REG(0)              // see the header: 1-cycle read
    ) u_tags (
        .clk    (clk),
        .wen    (ins_valid_q),
        .waddr  (ins_set_q),
        .wdata  (ins_tag_q),
        .ren    (lookup_accept),
        .raddr  (cmd_set_q),
        .rdata_q(rtag_q)
    );

    // ---- the compare stage's rank (loaded at the edge ending cycle N) ------
    // The request tag travels with its lookup, and the set's valid bit is
    // sampled HERE rather than in the compare cycle: one flop instead of a
    // travelling set index, and the vector's read mux alone in this cycle
    // rather than beside the compare (see the header — the two readings are
    // equivalent, and only because `cmd_stall` refuses the same-edge install).
    logic             s2_valid_q;
    logic             s2_lvalid_q;
    logic [TAG_W-1:0] s2_tag_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            s2_valid_q <= 1'b0;
        end else begin
            s2_valid_q <= lookup_accept;
        end
    end

    // no-reset: the rank is read only while s2_valid_q (reset) is set, and is
    // loaded in full by every accepted lookup.
    always_ff @(posedge clk) begin
        if (lookup_accept) begin
            s2_lvalid_q <= valid_q[cmd_set_q];
            s2_tag_q    <= cmd_tag_q;
        end
    end

    // ---- COMPARE (cycle N+1) -----------------------------------------------
    logic hit;

    assign hit = s2_lvalid_q && (rtag_q == s2_tag_q);

    // ---- the result rank ---------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            lu_valid_q <= 1'b0;
        end else begin
            lu_valid_q <= s2_valid_q;
        end
    end

    // no-reset: the result rank is read only when lu_valid_q (reset) is set.
    // `lu_rtag_q` is re-registered here rather than published straight off the
    // RAM's read register so every output of this unit stands on one schedule
    // — the RAM's register belongs to the compare cycle and is reloaded by the
    // next accepted lookup, one cycle before this rank would have been read.
    always_ff @(posedge clk) begin
        if (s2_valid_q) begin
            lu_hit_q        <= hit;
            lu_line_valid_q <= s2_lvalid_q;
            lu_rtag_q       <= rtag_q;
        end
    end

endmodule
