// skid_reg: a registered output stage with a one-entry skid, for a producer gated by a
// registered stop. No governing spec section; no sim counterpart.
// Ports: in_valid stays low while in_stop_q (REGISTERED backward) is high; out_*_q REGISTERED
// forward; out_stall COMBINATIONAL backward.
// Invariants: out_* hold while stalled; order is strict; nothing taken is dropped.
module skid_reg #(
    parameter int unsigned WIDTH = 8
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             in_valid,
    input  logic [WIDTH-1:0] in_data,
    output logic             in_stop_q,
    output logic             out_valid_q,
    output logic [WIDTH-1:0] out_data_q,
    input  logic             out_stall
);
    logic             sk_valid_q;
    logic [WIDTH-1:0] sk_data_q;

    assign in_stop_q = sk_valid_q;

    logic out_accept;
    assign out_accept = out_valid_q && !out_stall;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid_q <= 1'b0;
            sk_valid_q  <= 1'b0;
        end else if (sk_valid_q) begin
            if (out_accept) begin
                out_valid_q <= 1'b1;
                sk_valid_q  <= 1'b0;
            end
        end else if (!out_valid_q || out_accept) begin
            out_valid_q <= in_valid;
        end else begin
            sk_valid_q <= in_valid;
        end
    end

    // no-reset: each register is consumed only under its valid.
    always_ff @(posedge clk) begin
        if (sk_valid_q) begin
            if (out_accept) out_data_q <= sk_data_q;
        end else if (!out_valid_q || out_accept) begin
            out_data_q <= in_data;
        end else begin
            sk_data_q <= in_data;
        end
    end

endmodule
