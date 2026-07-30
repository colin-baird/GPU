// tb_top_tensor_array_tmem — TESTBENCH-ONLY harness top wiring the shipped
// systolic array (rtl/core/tensor_array.sv) into the Tensor Memory unit
// (rtl/core/tensor_mem.sv): the "wire it as the destination" cluster DUT.
//
// This file is never synthesized and is not part of any unit's canonical file
// list, which is why it may live under rtl/tb/ rather than rtl/core/ — the
// glue it contains is the FUTURE ORCHESTRATOR's job, not a design module. The
// C++ TB plays that orchestrator: it drives the weight/activation streams, and
// per cycle it supplies the base row and column half of whichever tile's
// output rows are currently leaving the array, which the glue below turns into
// the absolute effective row tensor_mem accumulates into.
//
// The orchestrator's other obligation is the §4.3 TMEMRD parity issue-gate:
// tensor_mem publishes no drain-parity lookahead (it only sees rows as they
// arrive), so the C++ TB computes the two-cycle-ahead parity from its own job
// schedule and gates its TMEMRD traffic with it. That gate-obeying traffic
// never sees rd_stall is the invariant this cluster exists to check.
//
// The overwrite port and the zero sweep are tied off: they belong to
// TMEMLD/TMEMZ and the launch hook, neither of which the array feeds. The
// tensor_mem unit TB covers them.
module tb_top_tensor_array_tmem (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // Array input streams (REGISTERED forward from the future staging buffer).
    input  logic                                       w_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]     w_row_data_q,
    input  logic                                       a_row_valid_q,
    input  logic [tensor_pkg::TENSOR_ROW_BITS-1:0]     a_row_data_q,

    // Orchestrator glue (REGISTERED forward from the TB): the TMEM row base
    // and column half of the tile whose rows are exiting this cycle.
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]          acc_row_base_q,
    input  logic                                       acc_half_sel_q,

    // TMEMRD port.
    input  logic                                       rd_valid_q,
    input  logic [tensor_pkg::TMEM_ROW_W-1:0]          rd_row_q,
    output logic                                       rd_stall,
    output logic                                       rd_data_valid_q,
    output logic [tensor_pkg::TMEM_FULL_ROW_BITS-1:0]  rd_data_q,

    // Array observability + TMEM completion pulses.
    output logic                                       out_row_valid_q,
    output logic [3:0]                                 out_row_idx_q,
    output logic                                       out_row_last_q,
    output logic                                       acc_commit_valid_q,
    output logic                                       acc_commit_last_q,

    // Backward control (COMBINATIONAL: one freeze wire for both units).
    input  logic                                       stall
);

    logic [tensor_pkg::TENSOR_OUT_ROW_BITS-1:0] out_row_data_q;

    tensor_array u_array (
        .clk            (clk),
        .rst_n          (rst_n),
        .w_row_valid_q  (w_row_valid_q),
        .w_row_data_q   (w_row_data_q),
        .a_row_valid_q  (a_row_valid_q),
        .a_row_data_q   (a_row_data_q),
        .out_row_valid_q(out_row_valid_q),
        .out_row_idx_q  (out_row_idx_q),
        .out_row_last_q (out_row_last_q),
        .out_row_data_q (out_row_data_q),
        .stall          (stall)
    );

    // Absolute effective row = the tile's base + the row index leaving the
    // array this cycle (spec §2.2: a TMMA's 16 output rows land at 16
    // consecutive TMEM rows from its effective row).
    logic [tensor_pkg::TMEM_ROW_W-1:0] acc_row;
    assign acc_row = acc_row_base_q
                   + {{(tensor_pkg::TMEM_ROW_W-4){1'b0}}, out_row_idx_q};

    logic ovw_commit_valid_q;
    logic zero_busy_q;

    tensor_mem u_tmem (
        .clk               (clk),
        .rst_n             (rst_n),
        .acc_valid_q       (out_row_valid_q),
        .acc_row_q         (acc_row),
        .acc_half_q        (acc_half_sel_q),
        .acc_last_q        (out_row_last_q),
        .acc_data_q        (out_row_data_q),
        .ovw_valid_q       (1'b0),
        .ovw_row_q         ('0),
        .ovw_data_q        ('0),
        .rd_valid_q        (rd_valid_q),
        .rd_row_q          (rd_row_q),
        .zero_start        (1'b0),
        .rd_data_valid_q   (rd_data_valid_q),
        .rd_data_q         (rd_data_q),
        .acc_commit_valid_q(acc_commit_valid_q),
        .acc_commit_last_q (acc_commit_last_q),
        .ovw_commit_valid_q(ovw_commit_valid_q),
        .zero_busy_q       (zero_busy_q),
        .rd_stall          (rd_stall),
        .stall             (stall)
    );

    // Tied-off outputs have no consumer in this harness; the reduction keeps
    // the unused-signal lint precise about intent (tensor_array's precedent).
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_tieoff;
    /* verilator lint_on UNUSEDSIGNAL */
    always_comb unused_tieoff = ovw_commit_valid_q ^ zero_busy_q;

endmodule
