// Blackbox stub (Verilator lint/sim only) for the HDK's `sync` two-flop
// synchronizer, which `cl_gpu_hbm_wrapper` uses to bring its APB and AXI resets
// and the HBM initialization-done pair across domains. The real source
// (`shell_stable/design/sh_ddr/synth/sync.v`) is encrypted and is read by
// the Vivado flow's common synthesis header; this stub carries the port
// list and the obvious behaviour.
module sync
#(
  parameter integer WIDTH = 1
)
(
  input  logic             clk,
  input  logic             rst_n,
  input  logic [WIDTH-1:0] in,
  output logic [WIDTH-1:0] sync_out
);

  logic [WIDTH-1:0] meta_q;
  logic [WIDTH-1:0] sync_q;

  always_ff @(posedge clk)
    if (!rst_n) begin
      meta_q <= '0;
      sync_q <= '0;
    end else begin
      meta_q <= in;
      sync_q <= meta_q;
    end

  assign sync_out = sync_q;

endmodule
