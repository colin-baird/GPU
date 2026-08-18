// instr_mem — the SM's instruction memory (spec §4.1, restated by §5.5): a
// preloaded BRAM, read-only at runtime, with a second write port used only
// while the host loads the program. One fetch per cycle serves all warps,
// which is why a single read port suffices: §4.2's round-robin scan picks at
// most one warp per cycle, so the whole SM issues at most one instruction
// read per cycle no matter how many warps are resident.
//
// Sim mirror: `gpu_sim::InstructionMemory` (sim/include/gpu_sim/functional/
// memory.h) — its `instructions_` vector is this array, its `write()` is the
// load port, and its `read_relaxed()` is the fetch read. The sim's model is a
// combinational lookup; here the read is registered (see THE READ IS ONE
// CYCLE below), which is what makes the storage an M10K rather than fabric.
//
// This module owns storage and nothing else. It holds no PC, performs no
// address translation, and has no notion of a warp: §4.2's fetch stage picks
// the warp, slices the word address out of that warp's PC, and drives the
// read port. Everything below is a consequence of that division.
//
// ---------------------------------------------------------------------
// THE ADDRESS IS A WORD INDEX, AND A PAST-THE-END PC ALIASES
//
// `raddr` / `waddr` are indices into an array of `WORDS` 32-bit instructions,
// not byte addresses: an RV32 instruction is 4 bytes (§4.1), so a PC's word
// index is `pc[$clog2(WORDS)+1:2]` and the slice is the producer's to take.
// Taking only those bits means a PC past the end of the image WRAPS into the
// image rather than reading past it — the sim's `read_relaxed()` instead
// returns 0 for an out-of-range index. Both answers are architecturally inert
// on the speculative path (§4.2: fetch has no fault role, and a wrong-path
// word is squashed by the redirect flush before it can issue), and the
// difference is confined to the committed-path runaway case §4.8.2 registers
// as panic cause 0x8 — which is detected at issue, not here, and which this
// module has no port to signal.
//
// ---------------------------------------------------------------------
// STORAGE: ONE prim_ram_sdp, AND WHAT THIS INSTANTIATION RELIES ON
//
// Contract rule 2 — no inferred RAM outside rtl/prim/ — so the array is a
// `prim_ram_sdp` instance and this module declares no memory of its own. The
// wrapper's simple-dual-port shape is exactly §4.1's structure: one read port
// for fetch, one write port for the load, one clock.
//
// RELIED ON, from the wrapper's artifact-4 semantics:
//
//   - POWER-UP CONTENTS AND OUTPUT ARE ZERO (CV-52002 Table 2-4). This is
//     LOAD-BEARING, not incidental: a word the host never loaded reads
//     0x0000_0000, which is not a legal RV32 encoding and therefore decodes
//     to `INVALID` (§2). That is precisely the value the sim's
//     `read_relaxed()` hands back for an out-of-range fetch, so unwritten
//     memory behaves identically in both implementations, and an `INVALID`
//     reaching the committed path panics at issue as cause 0x2 (§4.8) rather
//     than executing something arbitrary. It also means no reset port: BRAM
//     contents are not resettable, the power-up value IS the initial state,
//     and there is no other state element in this module to reset.
//   - THE READ IS ONE CYCLE, at `OUTPUT_REG = 0` (the block's own output
//     register bypassed): a read accepted at the edge ending cycle N presents
//     its word on `rdata_q` for the whole of cycle N+1. That single register
//     IS §4.2's fetch→decode register for the instruction word, so the fetch
//     stage stores the word nowhere — it carries only the sideband (valid,
//     warp, PC) alongside it.
//   - THE READ REGISTER HOLDS WHILE `ren` IS LOW. `rdata_q` is updated by an
//     accepted read and by nothing else — not by a moving `raddr`, not by a
//     write, not by anything. This is the other half of why `ren` is on the
//     port list: §4.2's decode backpressure ("no new instruction is fetched
//     and no warp PC is updated until the decode stage commits the pending
//     instruction") becomes, at this boundary, simply dropping `ren` — the
//     held instruction word stays on `rdata_q` for as long as the stall
//     lasts, at the cost of no extra flop and no capture-enable of its own.
//
// NOT RELIED ON:
//
//   - THE SAME-ADDRESS READ-DURING-WRITE CASE, which the wrapper documents as
//     UNDEFINED (mixed-port RDW is "don't care" on an M10K, and Quartus does
//     not even analyze the path). It is UNREACHABLE here by construction
//     rather than refused by logic: §4.1 makes the write port a load-time
//     port that is "idle during execution", so `we` and `ren` are never
//     asserted in the same cycle by the intended producers at all — let alone
//     at the same address. Different-address concurrency is fully defined by
//     the wrapper and is not restricted here, so a future overlapping-load
//     scheme needs no change to this module, only the same-address exclusion.
//
// ---------------------------------------------------------------------
// RESOURCE PREDICTION (falsifiable, stated before the fit)
//
// At the §4.1 default of `WORDS = 2048`: 2048 x 32 = 65,536 storage bits.
// `prim_ram_sdp`'s pinned shape is 256 x 32 in simple-dual-port mode, which
// is one M10K at 8,192 of its 10,240 bits — the ×32 SDP mode is 256 deep
// (CV-52002 Table 2-7), so depth is what the fitter must cascade. 65,536 /
// 8,192 = 8, and the fill is 100% at every block, so:
//
//     8 M10K, 0 MLAB, 0 DSP.
//
// This matches the IMEM row of resources/fpga_resource_budget.md (2048 × 32b
// / 8 KB / 8 blocks / 100%) exactly, which is the point: that row is a
// geometry estimate until a fit report agrees with it, and this instantiation
// is what makes it checkable. Any other block count from the fit falsifies
// either the estimate or this instantiation, and the depth cascade is the
// first thing to look at.
module instr_mem #(
    // Instruction words held. §4.1's default 8 KB image = 2048 RV32 words.
    // Need not be a power of two; the address width follows $clog2 either
    // way, and a non-power-of-two image simply leaves the tail of the top
    // block unaddressable.
    parameter int unsigned WORDS = 2048
) (
    input  logic                      clk,

    // Program load in (REGISTERED forward). §4.1's second BRAM port, used
    // only while the host loads the program and idle during execution. Its
    // eventual producer is the §6.7 DMA engine, writing sequential words from
    // address 0; today the harness drives it. Accepted unconditionally on
    // every cycle `we` is high — there is no backpressure and nothing to
    // refuse. No reset qualification: the RAM has no reset, so a write during
    // reset would land, and the producer must hold `we` low until it means it.
    input  logic                      we,
    input  logic [$clog2(WORDS)-1:0]  waddr,
    input  logic [31:0]               wdata,

    // Fetch read in (REGISTERED forward: the §4.2 fetch stage's flop
    // outputs). `ren` accepts a read at this cycle's edge; `raddr` is the
    // selected warp's PC word index. Dropping `ren` accepts nothing and
    // therefore holds `rdata_q` — the backpressure hold, see the header.
    input  logic                      ren,
    input  logic [$clog2(WORDS)-1:0]  raddr,

    // Fetch word out (REGISTERED forward). The word of the read accepted one
    // cycle earlier; §4.2's fetch→decode register for the instruction word.
    output logic [31:0]               rdata_q
);

    // Elaboration guard. Static-assert idiom (as in `l1_tag_array`): an
    // instance of a module that does not exist, so a violated guard fails
    // elaboration under the assertion's NAME and costs nothing when it holds.
    // One word cannot be addressed ($clog2(1) = 0) and cannot hold a program.
    localparam int BAD_WORD_COUNT = (WORDS < 2) ? 1 : 0;
    generate
    if (BAD_WORD_COUNT != 0) begin : g_word_count_guard
        instr_mem_words_must_be_at_least_two u_static_assert ();
    end
    endgenerate

    // The image. One `prim_ram_sdp` (contract rule 2), whole-word writes so
    // this is the plain wrapper rather than its byte-enabled sibling, and
    // `OUTPUT_REG = 0` because the wrapper's single read register is the
    // fetch→decode register itself — a second one would put an extra cycle
    // into every warp's fetch-to-decode distance and buy a cone that is one
    // decode away from a flop nothing.
    prim_ram_sdp #(
        .WIDTH     (32),
        .DEPTH     (WORDS),
        .OUTPUT_REG(0)              // see the header: 1-cycle read
    ) u_image (
        .clk    (clk),
        .wen    (we),
        .waddr  (waddr),
        .wdata  (wdata),
        .ren    (ren),
        .raddr  (raddr),
        .rdata_q(rdata_q)
    );

endmodule
