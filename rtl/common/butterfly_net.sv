// butterfly_net — a STAGES-stage 2:1 routing network over 2**STAGES payload
// positions. No storage of its own beyond the optional pipeline cuts described
// below, and no project vocabulary: it speaks in positions, payload width and
// per-stage controls only, which is what puts it in rtl/common/
// (rtl_coding_standard.md § The rtl/common/ reuse rule).
//
// Stage k touches ONLY position bit k, under a 2-bit control {mode, value}:
//
//   mode = 0, XOR(v)    out[p] = in[p ^ (v << k)]
//                       A permutation: the whole network in this mode realizes
//                       out[p] = in[p ^ V] for the assembled value vector V.
//
//   mode = 1, FORCE(v)  Output position bit k is forced to v, so the two
//                       halves of the bit collapse into one. What the collapse
//                       does depends on MERGE:
//
//     MERGE = 0 (duplicate)  out[p] = in[(p & ~(1<<k)) | (v << k)]
//                       Both halves take the v half's payload — one source
//                       broadcast to two destinations.
//
//     MERGE = 1 (merge)  The payload carries a valid bit at VALID_BIT. The
//                       RECEIVING half (p's bit k equals v) takes the HI
//                       source if that source is valid, else the LO source;
//                       the other half emits valid = 0 and a don't-care
//                       payload. Two sources collapse into one destination,
//                       and validity picks which.
//
// STAGE ORDER IS LOW BIT FIRST, HIGH BIT LAST, and it is load-bearing for
// MERGE = 1. Each merge stage prefers its HI source, so the LAST stage applied
// is the most significant discriminator: with stage k handling position bit k
// in increasing k, a chain of merge stages delivers the HIGHEST-INDEXED valid
// source position of the collapsed group. That is exactly the duplicate-store
// winner the functional model defines (it applies a warp's stores in
// ascending lane order, so the last write standing is the highest-indexed
// lane). A hi-first pick under a high-bit-first stage order would select a
// different position — the two conventions are one decision, not two.
//
// The controls are GLOBAL per stage: a position's select is a 2-LUT function
// of {mode, value} and the position's own hardwired index bit, which is what
// keeps the network to 2 * STAGES levels of 2:1 muxing with no per-position
// decode.
//
// The unreached family — a stage whose two halves want DIFFERENT sources — is
// outside this network by construction. Deciding whether a mapping lies in the
// realizable family is the caller's job, and so is what to do when it does
// not.
//
// ---------------------------------------------------------------------
// PIPELINE CUTS (INPUT_REG and PIPE_MASK)
//
// A 32-position network's stage chain plus the interconnect that spans its
// position columns is more than one 150 MHz period at the widths the
// scratchpad's write side uses, so the stage chain is CUTTABLE. Bit k of
// PIPE_MASK places a register row AFTER stage k, splitting the chain into
// segments: each segment applies its own stages combinationally and hands off
// to the next through flops.
//
// INPUT_REG places one more row BEFORE stage 0. It is the same construct at
// position "before the first stage" — the cut whose downstream segment is the
// whole chain — and it exists because the segment a caller feeds the network
// from is often the loaded one: the mux ranks that select what enters the
// network then own a period of their own, and stage 0 moves into the middle
// segment with the stages that follow it.
//
// Total latency is INPUT_REG + $countones(PIPE_MASK) cycles, and the default
// (INPUT_REG = 0, PIPE_MASK = 0) is the pure combinational network.
//
// A cut registers the FULL payload together with the per-stage controls the
// remaining stages have not consumed yet, so a control change TRAVELS WITH ITS
// PAYLOAD: back-to-back vectors under different controls each come out routed
// by their own. At the input rank the not-yet-consumed controls are ALL of
// them. Nothing else changes — the stage order, the merge steering and
// therefore the winner semantics above are properties of the stage chain, and
// where the chain is cut does not touch them.
//
// The cut rows carry NO reset, which is the tree's no-reset payload-register
// idiom: a routed payload is qualified by the valid bit it carries (MERGE = 1)
// or by the consumer's own enables (MERGE = 0), never by the register's
// power-up value. `clk` is therefore the only added port, and at INPUT_REG = 0
// with PIPE_MASK = 0 nothing reads it.
module butterfly_net #(
    // Payload bits per position.
    parameter int unsigned WIDTH     = 32,
    // Position count is 2**STAGES; one control pair per stage.
    parameter int unsigned STAGES    = 5,
    // 0: a forced stage duplicates. 1: a forced stage merges on VALID_BIT.
    parameter bit          MERGE     = 1'b0,
    // Index of the payload's valid bit. Read only when MERGE.
    parameter int unsigned VALID_BIT = 0,
    // 1 = a register row BEFORE stage 0, capturing the payload and every
    // per-stage control. Adds one cycle to the latency below.
    parameter bit          INPUT_REG = 1'b0,
    // Bit k set = a register row AFTER stage k.
    // Latency = INPUT_REG + $countones(PIPE_MASK).
    parameter int unsigned PIPE_MASK = 0
) (
    // Clock. UNUSEDSIGNAL waiver: only the input rank and the PIPE_MASK
    // register rows read it, and the default build has neither.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                           clk,
    /* verilator lint_on UNUSEDSIGNAL */

    // Payload in (COMBINATIONAL forward: position p at [p*WIDTH +: WIDTH]).
    input  logic [(1 << STAGES)*WIDTH-1:0] in_data,

    // Per-stage controls (COMBINATIONAL forward: bit k belongs to stage k,
    // which is position bit k — see the stage-order note above). A cut carries
    // the not-yet-consumed bits alongside the payload they steer.
    input  logic [STAGES-1:0]              ctrl_mode,
    input  logic [STAGES-1:0]              ctrl_value,

    // Payload out (same packing as in_data; COMBINATIONAL forward when the
    // network carries no rows, else REGISTERED INPUT_REG +
    // $countones(PIPE_MASK) cycles behind).
    output logic [(1 << STAGES)*WIDTH-1:0] out_data
);

    localparam int POS = 1 << STAGES;

    // The valid bit must lie inside the payload. Static assert idiom: an
    // instance of a module that does not exist, so a violated guard fails
    // elaboration under the assertion's NAME (Verilator MODMISSING, Quartus
    // error 12006) and costs nothing when it holds. Referencing VALID_BIT here
    // also keeps it read in the MERGE = 0 build, where nothing else reads it.
    localparam int VALID_BIT_OUTSIDE_PAYLOAD = (VALID_BIT < WIDTH) ? 0 : 1;
    generate
    if (VALID_BIT_OUTSIDE_PAYLOAD != 0) begin : g_valid_bit_guard
        butterfly_net_valid_bit_must_lie_inside_width u_static_assert ();
    end
    endgenerate

    // node[k] is the vector entering stage k; node[STAGES] is the result.
    // sout[k] is stage k's own combinational result, before k's optional cut.
    logic [POS*WIDTH-1:0] node [STAGES+1];
    logic [POS*WIDTH-1:0] sout [STAGES];

    // The controls AS THEY ARRIVE at stage k. Identical to the input ports
    // until a cut re-times them; from there they are the registered copy that
    // travelled with the payload.
    logic [STAGES-1:0] cmode  [STAGES+1];
    logic [STAGES-1:0] cvalue [STAGES+1];

    assign out_data = node[STAGES];

    // The optional INPUT rank: the cut at position "before stage 0", so the
    // controls it carries alongside the payload are the full set — no stage
    // has consumed any of them yet. Same no-reset idiom as the stage cuts.
    generate
    if (INPUT_REG) begin : g_in_reg
        logic [POS*WIDTH-1:0] in_q;
        logic [STAGES-1:0]    in_cmode_q;
        logic [STAGES-1:0]    in_cvalue_q;

        always_ff @(posedge clk) begin
            in_q        <= in_data;
            in_cmode_q  <= ctrl_mode;
            in_cvalue_q <= ctrl_value;
        end

        assign node[0]   = in_q;
        assign cmode[0]  = in_cmode_q;
        assign cvalue[0] = in_cvalue_q;
    end else begin : g_in_flow
        assign node[0]   = in_data;
        assign cmode[0]  = ctrl_mode;
        assign cvalue[0] = ctrl_value;
    end
    endgenerate

    // genvars declared outside the loop headers: Quartus Lite rejects the
    // inline form (multi-frontend subset rule).
    genvar gs;
    genvar gp;
    generate
    for (gs = 0; gs < STAGES; gs++) begin : g_stage
        for (gp = 0; gp < POS; gp++) begin : g_pos
            // The three constant neighbours of this position at this stage.
            localparam int PART_P = gp ^ (1 << gs);
            localparam int LO_P   = gp & ~(1 << gs);
            localparam int HI_P   = gp | (1 << gs);
            localparam int POS_BIT = (gp >> gs) & 1;

            if (MERGE == 1'b0) begin : g_dup
                assign sout[gs][gp*WIDTH +: WIDTH] =
                    cmode[gs][gs]
                        ? (cvalue[gs][gs] ? node[gs][HI_P*WIDTH +: WIDTH]
                                          : node[gs][LO_P*WIDTH +: WIDTH])
                        : (cvalue[gs][gs] ? node[gs][PART_P*WIDTH +: WIDTH]
                                          : node[gs][gp*WIDTH +: WIDTH]);
            end else begin : g_merge
                // This position receives the collapsed pair iff its own index
                // bit equals the forced value.
                logic             recv;
                logic             hi_valid;
                logic [WIDTH-1:0] merged;

                assign recv = (POS_BIT != 0) ? cvalue[gs][gs] : !cvalue[gs][gs];
                assign hi_valid = node[gs][HI_P*WIDTH + VALID_BIT];

                always_comb begin
                    merged = node[gs][gp*WIDTH +: WIDTH];   // default first
                    if (!cmode[gs][gs]) begin
                        merged = cvalue[gs][gs]
                                     ? node[gs][PART_P*WIDTH +: WIDTH]
                                     : node[gs][gp*WIDTH +: WIDTH];
                    end else if (recv) begin
                        merged = hi_valid ? node[gs][HI_P*WIDTH +: WIDTH]
                                          : node[gs][LO_P*WIDTH +: WIDTH];
                    end else begin
                        merged            = node[gs][gp*WIDTH +: WIDTH];
                        merged[VALID_BIT] = 1'b0;
                    end
                end

                assign sout[gs][gp*WIDTH +: WIDTH] = merged;
            end
        end

        // The optional cut after this stage. Payload and the controls the
        // remaining stages still owe travel together, so a downstream stage
        // always steers the vector it was issued with.
        if (((PIPE_MASK >> gs) & 32'd1) != 32'd0) begin : g_cut
            logic [POS*WIDTH-1:0] pipe_q;
            logic [STAGES-1:0]    cmode_q;
            logic [STAGES-1:0]    cvalue_q;

            // no-reset: the routed payload is qualified downstream by the
            // valid bit it carries (MERGE = 1) or by the consumer's own
            // enables (MERGE = 0), never by a power-up value.
            always_ff @(posedge clk) begin
                pipe_q   <= sout[gs];
                cmode_q  <= cmode[gs];
                cvalue_q <= cvalue[gs];
            end

            assign node[gs+1]   = pipe_q;
            assign cmode[gs+1]  = cmode_q;
            assign cvalue[gs+1] = cvalue_q;
        end else begin : g_flow
            assign node[gs+1]   = sout[gs];
            assign cmode[gs+1]  = cmode[gs];
            assign cvalue[gs+1] = cvalue[gs];
        end
    end
    endgenerate

endmodule
