// instr_mem — the SM's instruction image: a preloaded block RAM with one fetch read port and
// one load-time write port. It holds no PC and has no notion of a warp.
//
// Spec: §4.1 (restated by §5.5), §4.2. A single read port suffices because §4.2's scan picks
// at most one warp per cycle.
// Sim mirror: `gpu_sim::InstructionMemory` (sim/include/gpu_sim/functional/memory.h): its
// `write()` is the load port and `read_relaxed()` the fetch read. The sim's read is a
// combinational lookup; here it is registered.
//
// Ports:
//   we / waddr / wdata   REGISTERED forward in: the image load, accepted unconditionally.
//   ren / raddr          COMBINATIONAL forward in, off fetch_unit's flops (the pick-steered `nxt_q`
//                        mux and `!hold`); captured by the RAM's read register.
//   rdata_q              REGISTERED forward out: §4.2's fetch→decode register for the word.
//
// Addresses are word indices (§4.1: instructions are 4 bytes); the producer slices the PC. A
// PC past the end of the image wraps into it, where the sim's `read_relaxed()` returns 0.
// Both are inert on the speculative path (§4.2); a committed-path runaway is §4.8.2's cause
// 0x8, registered at issue, and this module has no port to signal it.
//
// Invariants (relied on from `prim_ram_sdp`'s documented semantics):
//   1. Power-up contents and output are zero. 0x0000_0000 decodes to INVALID (§2), the same
//      word the sim returns past the end, so an unloaded word panics at issue (cause 0x2,
//      §4.8) rather than executing. No reset: the power-up value is the initial state.
//   2. A read accepted at the edge ending cycle N presents its word for all of cycle N+1.
//   3. `rdata_q` changes only on an accepted read, so dropping `ren` is §4.2's decode
//      backpressure hold.
//   4. Same-address read-during-write is undefined in the wrapper and inert here: the image is
//      loaded only with no warp resident (§4.1), so a word read during a load is marked absent
//      by fetch (`fd_valid_q` low) and never consumed.
module instr_mem #(
    // §4.1's default 32 KB image = 8192 RV32 words. A non-power-of-two value leaves the top
    // of the index range unaddressable.
    parameter int unsigned WORDS = 8192
) (
    input  logic                      clk,

    // Program load in (REGISTERED forward, §4.1). Producer: `load_bridge` under `cl_core`, or
    // the SM harness. Accepted on every cycle `we` is high, including during reset, so the
    // producer holds `we` low until it means it.
    input  logic                      we,
    input  logic [$clog2(WORDS)-1:0]  waddr,
    input  logic [31:0]               wdata,

    // Fetch read in (COMBINATIONAL forward, off fetch_unit's flops). `ren` accepts a read at
    // this edge; `raddr` is the selected warp's PC word index.
    input  logic                      ren,
    input  logic [$clog2(WORDS)-1:0]  raddr,

    // Fetch word out (REGISTERED forward): the word of the read accepted one cycle earlier.
    output logic [31:0]               rdata_q
);

    // Static-assert idiom: instancing an undefined module fails elaboration under its name.
    // One word cannot be addressed ($clog2(1) = 0).
    localparam int BAD_WORD_COUNT = (WORDS < 2) ? 1 : 0;
    generate
    if (BAD_WORD_COUNT != 0) begin : g_word_count_guard
        instr_mem_words_must_be_at_least_two u_static_assert ();
    end
    endgenerate

    // Whole-word writes, so the plain wrapper. `OUTPUT_REG = 0`: the wrapper's one read
    // register is the fetch→decode register; a second would add a cycle to every fetch.
    prim_ram_sdp #(
        .WIDTH     (32),
        .DEPTH     (WORDS),
        .OUTPUT_REG(0)              // 1-cycle read (invariant 2)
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
