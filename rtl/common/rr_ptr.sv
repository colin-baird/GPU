// rr_ptr: a round-robin pointer over N slots, N <= 2**W (guarded), not necessarily a power
// of two. Consumers: the §4.2 fetch and §4.3 issue scans; no sim counterpart.
//
//     ptr_adv = (ptr_q + 1) mod N;   ptr_q <= (!rst_n || clr) ? 0 : adv ? ptr_adv : ptr_q
//
// Ports: adv, clr in; ptr_q out, REGISTERED; ptr_adv out, COMBINATIONAL off ptr_q.
module rr_ptr #(
    parameter int unsigned N = 8,
    parameter int unsigned W = 3
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         adv,
    input  logic         clr,
    output logic [W-1:0] ptr_q,
    output logic [W-1:0] ptr_adv
);

    // Static assert: a violation fails elaboration on the missing module's name.
    localparam int BAD_N = ((N < 1) || (N > (1 << W))) ? 1 : 0;
    generate
    if (BAD_N != 0) begin : g_n_guard
        rr_ptr_n_out_of_range u_static_assert ();
    end
    endgenerate

    localparam logic [W:0]   ONE = 1;
    localparam logic [W:0]   N_X = (W+1)'(N);
    localparam logic [W-1:0] N_S = W'(N);

    logic [W:0]   sum;
    logic [W-1:0] wrap;
    assign sum     = {1'b0, ptr_q} + ONE;
    assign wrap    = sum[W-1:0] - N_S;
    assign ptr_adv = (sum >= N_X) ? wrap : sum[W-1:0];

    always_ff @(posedge clk) begin
        if (!rst_n || clr) ptr_q <= '0;
        else if (adv)      ptr_q <= ptr_adv;
    end

endmodule
