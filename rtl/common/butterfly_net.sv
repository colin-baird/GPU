// butterfly_net: a STAGES-stage network of 2:1 muxes over 2**STAGES payload positions, steered
// by one global {mode, value} control pair per stage, with optional pipeline cuts.
// Spec: §5.7 (the scratchpad's per-bit XOR/force routing family and duplicate-store winner).
// No sim counterpart.
//
// Stage k acts on position bit k only:
//   mode 0, XOR(v):            out[p] = in[p ^ (v << k)]
//   mode 1, FORCE(v), MERGE 0: out[p] = in[(p & ~(1 << k)) | (v << k)] (the v half duplicates)
//   mode 1, FORCE(v), MERGE 1: the half whose bit k equals v takes the HI source if its
//                              VALID_BIT is set, else the LO source; the other half emits
//                              VALID_BIT = 0 and a don't-care payload.
// Deciding whether a mapping lies in this family, and what to do when it does not, is the
// caller's job.
//
// Ports: in_data, ctrl_mode, ctrl_value are COMBINATIONAL forward (control bit k steers stage
// k); out_data is COMBINATIONAL forward with no cuts, else REGISTERED
// INPUT_REG + $countones(PIPE_MASK) cycles later. Only the cut rows read clk.
// Parameters: VALID_BIT < WIDTH (elaboration-guarded). PIPE_MASK bit k cuts after stage k;
// INPUT_REG cuts before stage 0.
//
// Invariants:
// 1. Stages apply low bit first and each merge prefers HI, so a merge chain delivers the
//    highest-indexed valid source of its group (§5.7); reversing either choice breaks it.
// 2. A cut registers the payload with its unconsumed controls; cut placement changes latency
//    only, never routing.
// 3. Cut rows hold no reset: the payload is qualified by VALID_BIT (MERGE 1) or by the
//    consumer's enables (MERGE 0).
module butterfly_net #(
    // Payload bits per position.
    parameter int unsigned WIDTH     = 32,
    // Position count is 2**STAGES; one control pair per stage.
    parameter int unsigned STAGES    = 5,
    // 0: a forced stage duplicates. 1: a forced stage merges on VALID_BIT.
    parameter bit          MERGE     = 1'b0,
    // Index of the payload's valid bit. Read only when MERGE.
    parameter int unsigned VALID_BIT = 0,
    // 1 = a register row BEFORE stage 0, capturing the payload and every control.
    parameter bit          INPUT_REG = 1'b0,
    // Bit k set = a register row AFTER stage k.
    parameter int unsigned PIPE_MASK = 0
) (
    // Clock. UNUSEDSIGNAL waiver: only the input rank and the PIPE_MASK
    // register rows read it, and the default build has neither.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                           clk,
    /* verilator lint_on UNUSEDSIGNAL */

    // Payload in (COMBINATIONAL forward: position p at [p*WIDTH +: WIDTH]).
    input  logic [(1 << STAGES)*WIDTH-1:0] in_data,

    // Per-stage controls (COMBINATIONAL forward: bit k steers stage k, which acts
    // on position bit k).
    input  logic [STAGES-1:0]              ctrl_mode,
    input  logic [STAGES-1:0]              ctrl_value,

    // Payload out (same packing as in_data; timing per the header).
    output logic [(1 << STAGES)*WIDTH-1:0] out_data
);

    localparam int POS = 1 << STAGES;

    // Static assert: VALID_BIT lies inside the payload; a violation fails elaboration on
    // the missing module's name. This also keeps VALID_BIT read when MERGE = 0.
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

    // The controls as they arrive at stage k: the input ports until a cut, then the
    // registered copy that travelled with the payload.
    logic [STAGES-1:0] cmode  [STAGES+1];
    logic [STAGES-1:0] cvalue [STAGES+1];

    assign out_data = node[STAGES];

    // Optional input rank: the cut before stage 0, carrying every control. No reset,
    // as for the stage cuts.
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

    // genvars outside the loop headers: rtl_coding_standard.md § The subset is pinned
    // empirically.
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

        // Optional cut after this stage: payload and unconsumed controls travel together.
        if (((PIPE_MASK >> gs) & 32'd1) != 32'd0) begin : g_cut
            logic [POS*WIDTH-1:0] pipe_q;
            logic [STAGES-1:0]    cmode_q;
            logic [STAGES-1:0]    cvalue_q;

            // no-reset: payload qualified by VALID_BIT (MERGE 1) or consumer enables (MERGE 0).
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
