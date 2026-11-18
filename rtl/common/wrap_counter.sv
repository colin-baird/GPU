// wrap_counter: an enable-gated up-counter that resets to zero and wraps from LAST to zero.
// No governing spec section (generic block); no sim counterpart.
//
// Ports: en advances the count one step; count_q is REGISTERED forward.
// Parameters: WIDTH >= 1; LAST < 2**WIDTH (guarded).
// Invariant: count_q stays within [0, LAST] and changes only when en is high.
module wrap_counter #(
    parameter int unsigned WIDTH = 4,
    parameter int unsigned LAST  = 15
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             en,
    output logic [WIDTH-1:0] count_q
);
    localparam int BAD_WIDTH = (WIDTH < 1) ? 1 : 0;
    localparam int BAD_LAST  = ((WIDTH < 32) && (LAST >= (32'd1 << WIDTH))) ? 1 : 0;
    if (BAD_WIDTH != 0) begin : g_width_guard
        $error("wrap_counter: WIDTH must be >= 1");
    end
    if (BAD_LAST != 0) begin : g_last_guard
        $error("wrap_counter: LAST must be < 2**WIDTH");
    end

    localparam int unsigned       ONE_I    = 1;
    localparam logic [WIDTH-1:0]  ONE      = ONE_I[WIDTH-1:0];
    localparam logic [WIDTH-1:0]  LAST_VAL = LAST[WIDTH-1:0];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            count_q <= '0;
        end else if (en) begin
            count_q <= (count_q == LAST_VAL) ? '0 : count_q + ONE;
        end
    end

endmodule
