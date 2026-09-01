// Blackbox stub (Verilator lint/sim only) for the HDK's shared `cl_hbm_mmcm`
// clocking IP, which `cl_gpu_hbm_wrapper` instantiates to make the 450 MHz
// AXI clock. SIM/LINT ONLY.
//
// The port list MIRRORS THE SHIPPED .xci, which is a ONE-OUTPUT MMCM taking a
// 100 MHz input (`PRIM_IN_FREQ = 100`, `NUM_OUT_CLKS = 1`,
// `CLKOUT1_REQUESTED_OUT_FREQ = 450`, `CLKOUT2_USED = false`). There is no
// `clk_out2` and no `resetn` on the generated netlist -- do not add them back
// to make some other wrapper elaborate, because the point of this stub is to
// fail exactly where the real IP would.
//
// The clock output is driven from the input so a lint pass sees a driver; no
// frequency behaviour is modelled here. Timing lives in the Vivado flow.
module cl_hbm_mmcm
(
  input  logic clk_in1,
  output logic clk_out1,
  output logic locked
);

  assign clk_out1 = clk_in1;
  assign locked   = 1'b1;

endmodule
