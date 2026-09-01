// Blackbox stub (Verilator lint/sim only) for the HDK's `sh_ddr` block. SIM/LINT ONLY: the
// real source is encrypted and is read by the Vivado flow's common synthesis
// header, so this stub carries only the port list -- transcribed from the
// HDK's own `unused_ddr_template.inc` instantiation and `cl_ports.vh` widths.
//
// This CL instantiates it at DDR_PRESENT = 0, where the controller is absent
// and the block exists to terminate the DDR4 pins and answer the shell's
// stat bus, so a behaviour-free stub loses nothing at lint scope.
module sh_ddr
#(
  parameter integer DDR_PRESENT = 1
)
(
  input  logic          clk,
  input  logic          rst_n,
  input  logic          stat_clk,
  input  logic          stat_rst_n,

  input  logic          CLK_DIMM_DP,
  input  logic          CLK_DIMM_DN,
  output logic          M_ACT_N,
  output logic [17:0]   M_MA,
  output logic  [1:0]   M_BA,
  output logic  [1:0]   M_BG,
  output logic  [1:0]   M_CKE,
  output logic  [1:0]   M_ODT,
  output logic  [1:0]   M_CS_N,
  output logic  [1:0]   M_CLK_DN,
  output logic  [1:0]   M_CLK_DP,
  output logic          M_PAR,
  inout  wire  [63:0]   M_DQ,
  inout  wire   [7:0]   M_ECC,
  inout  wire  [17:0]   M_DQS_DP,
  inout  wire  [17:0]   M_DQS_DN,
  output logic          cl_RST_DIMM_N,

  input  logic [15:0]   cl_sh_ddr_axi_awid,
  input  logic [63:0]   cl_sh_ddr_axi_awaddr,
  input  logic  [7:0]   cl_sh_ddr_axi_awlen,
  input  logic  [2:0]   cl_sh_ddr_axi_awsize,
  input  logic          cl_sh_ddr_axi_awvalid,
  input  logic  [1:0]   cl_sh_ddr_axi_awburst,
  input  logic          cl_sh_ddr_axi_awuser,
  output logic          cl_sh_ddr_axi_awready,
  input  logic [511:0]  cl_sh_ddr_axi_wdata,
  input  logic [63:0]   cl_sh_ddr_axi_wstrb,
  input  logic          cl_sh_ddr_axi_wlast,
  input  logic          cl_sh_ddr_axi_wvalid,
  output logic          cl_sh_ddr_axi_wready,
  output logic [15:0]   cl_sh_ddr_axi_bid,
  output logic  [1:0]   cl_sh_ddr_axi_bresp,
  output logic          cl_sh_ddr_axi_bvalid,
  input  logic          cl_sh_ddr_axi_bready,
  input  logic [15:0]   cl_sh_ddr_axi_arid,
  input  logic [63:0]   cl_sh_ddr_axi_araddr,
  input  logic  [7:0]   cl_sh_ddr_axi_arlen,
  input  logic  [2:0]   cl_sh_ddr_axi_arsize,
  input  logic          cl_sh_ddr_axi_arvalid,
  input  logic  [1:0]   cl_sh_ddr_axi_arburst,
  input  logic          cl_sh_ddr_axi_aruser,
  output logic          cl_sh_ddr_axi_arready,
  output logic [15:0]   cl_sh_ddr_axi_rid,
  output logic [511:0]  cl_sh_ddr_axi_rdata,
  output logic  [1:0]   cl_sh_ddr_axi_rresp,
  output logic          cl_sh_ddr_axi_rlast,
  output logic          cl_sh_ddr_axi_rvalid,
  input  logic          cl_sh_ddr_axi_rready,

  input  logic  [7:0]   sh_ddr_stat_bus_addr,
  input  logic [31:0]   sh_ddr_stat_bus_wdata,
  input  logic          sh_ddr_stat_bus_wr,
  input  logic          sh_ddr_stat_bus_rd,
  output logic          sh_ddr_stat_bus_ack,
  output logic [31:0]   sh_ddr_stat_bus_rdata,

  output logic  [7:0]   ddr_sh_stat_int,
  output logic          sh_cl_ddr_is_ready
);

  assign M_DQ     = 64'bz;
  assign M_ECC    = 8'bz;
  assign M_DQS_DP = 18'bz;
  assign M_DQS_DN = 18'bz;

  always_comb begin
    M_ACT_N               = 1'b0;
    M_MA                  = 18'b0;
    M_BA                  = 2'b0;
    M_BG                  = 2'b0;
    M_CKE                 = 2'b0;
    M_ODT                 = 2'b0;
    M_CS_N                = 2'b0;
    M_CLK_DN              = 2'b0;
    M_CLK_DP              = 2'b0;
    M_PAR                 = 1'b0;
    cl_RST_DIMM_N         = 1'b0;
    cl_sh_ddr_axi_awready = 1'b0;
    cl_sh_ddr_axi_wready  = 1'b0;
    cl_sh_ddr_axi_bid     = 16'b0;
    cl_sh_ddr_axi_bresp   = 2'b0;
    cl_sh_ddr_axi_bvalid  = 1'b0;
    cl_sh_ddr_axi_arready = 1'b0;
    cl_sh_ddr_axi_rid     = 16'b0;
    cl_sh_ddr_axi_rdata   = 512'b0;
    cl_sh_ddr_axi_rresp   = 2'b0;
    cl_sh_ddr_axi_rlast   = 1'b0;
    cl_sh_ddr_axi_rvalid  = 1'b0;
    sh_ddr_stat_bus_ack   = 1'b1;
    sh_ddr_stat_bus_rdata = 32'b0;
    ddr_sh_stat_int       = 8'b0;
    sh_cl_ddr_is_ready    = 1'b0;
  end

endmodule
