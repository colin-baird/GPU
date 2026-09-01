// Blackbox stub (Verilator lint/sim only) for Xilinx's XPM asynchronous-reset CDC macro.
// SIM/LINT ONLY; the real macro comes from the XPM libraries Vivado loads.
// Modelled as a plain two-flop synchronizer of the deassertion edge, which
// is what the macro is.
module xpm_cdc_async_rst
#(
  parameter integer DEST_SYNC_FF    = 4,
  parameter integer INIT_SYNC_FF    = 0,
  parameter integer RST_ACTIVE_HIGH = 0
)
(
  input  logic src_arst,
  input  logic dest_clk,
  output logic dest_arst
);

  logic [1:0] sync_q;

  always_ff @(posedge dest_clk or negedge src_arst)
    if (!src_arst) sync_q <= 2'b00;
    else           sync_q <= {sync_q[0], 1'b1};

  assign dest_arst = sync_q[1];

  logic unused_sink;
  assign unused_sink = ^{DEST_SYNC_FF[0], INIT_SYNC_FF[0], RST_ACTIVE_HIGH[0]};

endmodule
