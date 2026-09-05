// cl_gpu_soc — the AWS F2 vendor wrapper around `cl_core`: the shell
// interfaces, the HBM IP, and nothing else. This file lives OUTSIDE the
// synthesizable tree's rules by location, exactly as `cl_core`'s header
// says it must: `rtl/cl/` is vendor-flow land, so the primitive-wrapper
// discipline (no vendor IP outside `rtl/prim/`) does not reach here, and
// the Xilinx IP instantiated below — the HBM controller behind
// `cl_gpu_hbm_wrapper`, the AXI register slices, the XPM reset synchronizers —
// is deliberately kept on this side of the boundary so that the Verilator
// build and the Vivado build share one portable core.
//
// WIRING ONLY. Every architectural contract lives in a `cl_core` member
// (spec §6.1 control plane, §6.7 image window, §6.8 host data window,
// §5.6.2 memory path); the platform this plugs into is described in
// `resources/aws_f2_target.md`. What this file owns:
//
//   - The shell boundary (`cl_ports.vh`), its reset and FLR idioms, the
//     PCIe ID straps, and a tie-off for every face we do not use
//     (pcim, sda, irq, dma-full, status, PCIe EP/RP, virtual JTAG).
//   - `sh_ddr` at DDR_PRESENT = 0. Mandatory even unused: the DDR4 pins
//     must terminate somewhere, and the shell's DDR stat bus must answer.
//   - The HBM IP behind `cl_gpu_hbm_wrapper`, which owns the controller, its
//     reset ladders, the shell's 100 MHz `clk_hbm_ref` as the reference and
//     APB clock, the MMCM that makes the 450 MHz AXI clock from it, and the
//     monitor APB export back to the shell. The wrapper's `o_hbm_ready`
//     (initialization done, already in the 250 MHz domain) becomes
//     `cl_core`'s `hbm_ready` and lights virtual LED 0.
//   - `cl_core` on the shell's 250 MHz `clk_main_a0`, with the HBM AXI
//     planes on the wrapper's 450 MHz domain.
//
// THE TWO HOST FACES.
//   ocl (AppPF BAR0, AXI4-Lite) reaches `soc_csr` through two
//   `axi_register_slice_light` stages, the same SLR-descent idiom as
//   dma_pcis: the shell's ocl master sits on the die above the control
//   plane's, and one slice per side of the boundary makes both directions
//   of the crossing flop-to-flop (a single slice would leave one
//   direction's ready as a LUT on the crossing wire). Only the low 12
//   address bits are carried, so the 4 KB register file ALIASES throughout
//   BAR0 — accepted deliberately: there is exactly one master on this face
//   and it is our own host software.
//   dma_pcis (AppPF BAR4, AXI4-512) reaches `cl_core`'s `ld` face through
//   two `axi_register_slice` stages, the HDK's SLR-descent idiom. There is
//   no DMA engine behind BAR4 on this shell — it is a host-mapped window,
//   and both of ours hang off it: `LD_WIN_BIT` = 36 puts the image-load
//   window below the 64 GiB line and the 16 GB HBM data window above it.
//
// THE 32 HBM PLANES. `cl_core` presents NUM_SMS × 4 AXI3 master planes;
// plane (s, c) lands on IP port 4s + c — the per-SM pseudo-channel
// affinity `resources/aws_f2_target.md` commits to, and the index mapping
// through the wrapper is 1:1 (it drives `AXI_ii` from its own input index
// ii). Each plane crosses through one
// `cl_axi3_256b_reg_slice` in the 450 MHz domain: timing insurance, and
// the vehicle for the SLR descent to the HBM stacks at the bottom of
// SLR0. The wrapper drives the IP's AxSIZE itself and has no WID input
// (write interleave depth 1), so the plane's `wid` is dropped at the
// slice's master side.
module cl_gpu_soc
(
  `include "cl_ports.vh"
);

`include "cl_id_defines.vh"
`include "cl_gpu_soc_defines.vh"

  // ---------------------------------------------------------------------
  // Geometry
  // ---------------------------------------------------------------------
  localparam int unsigned NUM_SMS     = `CL_NUM_SMS;
  localparam int unsigned NUM_CH      = 4;
  localparam int unsigned NUM_PORTS   = NUM_SMS * NUM_CH;

  // The shell's dma_pcis IDs are 16 bits wide; the load path reflects IDs
  // rather than interpreting them, so this is a pure width strap.
  localparam int unsigned LD_ID_W     = 16;

  localparam int unsigned AXI_ADDR_W  = 34;   // 16 GB of HBM
  localparam int unsigned AXI_ID_W    = 6;    // the HBM IP's ID width
  localparam int unsigned AXI_DATA_W  = 256;  // one pseudo-channel port

  // Default AXI qualifiers for the register-slice IPs' pins that no face on
  // either side models. Burst type is NOT among them: the shell's real
  // aw/arburst rides the slices into the window blocks, whose §6.7 admission
  // screen rejects non-INCR bursts.
  localparam logic [3:0] DEF_AXCACHE  = 4'd3;   // bufferable, modifiable
  localparam logic       DEF_AXLOCK   = 1'd0;   // normal access
  localparam logic [2:0] DEF_AXPROT   = 3'd2;   // unprivileged, non-secure
  localparam logic [3:0] DEF_AXQOS    = 4'd0;
  localparam logic [3:0] DEF_AXREGION = 4'd0;

  // ---------------------------------------------------------------------
  // Resets. The shell's rst_main_n is asynchronous to everything; each
  // consumer gets its own synchronizer plus a pipe stage ladder, the HDK
  // idiom, so no single reset net has to reach across the die. The two
  // host descents get one ladder PER SLICE: the floorplan pins slice 0 of
  // each pair on the shell's die and slice 1 on the control plane's, so a
  // shared ladder would be the crossing reset net the descent exists to
  // remove.
  // ---------------------------------------------------------------------
  logic core_rst_n_sync;
  logic core_rst_n;
  logic ddr_rst_n_sync;
  logic ddr_rst_n;
  logic hbm_rst_n_sync;
  logic hbm_rst_n;
  logic pcis0_rst_n_sync;
  logic pcis0_rst_n;
  logic pcis1_rst_n_sync;
  logic pcis1_rst_n;
  logic ocl0_rst_n_sync;
  logic ocl0_rst_n;
  logic ocl1_rst_n_sync;
  logic ocl1_rst_n;

  xpm_cdc_async_rst CDC_ASYNC_RST_N_CORE
  (
    .src_arst               (rst_main_n               ),
    .dest_clk               (clk_main_a0              ),
    .dest_arst              (core_rst_n_sync          )
  );

  xpm_cdc_async_rst CDC_ASYNC_RST_N_DDR
  (
    .src_arst               (rst_main_n               ),
    .dest_clk               (clk_main_a0              ),
    .dest_arst              (ddr_rst_n_sync           )
  );

  xpm_cdc_async_rst CDC_ASYNC_RST_N_HBM
  (
    .src_arst               (rst_main_n               ),
    .dest_clk               (clk_main_a0              ),
    .dest_arst              (hbm_rst_n_sync           )
  );

  xpm_cdc_async_rst CDC_ASYNC_RST_N_PCIS0
  (
    .src_arst               (rst_main_n               ),
    .dest_clk               (clk_main_a0              ),
    .dest_arst              (pcis0_rst_n_sync         )
  );
  xpm_cdc_async_rst CDC_ASYNC_RST_N_PCIS1
  (
    .src_arst               (rst_main_n               ),
    .dest_clk               (clk_main_a0              ),
    .dest_arst              (pcis1_rst_n_sync         )
  );
  xpm_cdc_async_rst CDC_ASYNC_RST_N_OCL0
  (
    .src_arst               (rst_main_n               ),
    .dest_clk               (clk_main_a0              ),
    .dest_arst              (ocl0_rst_n_sync          )
  );
  xpm_cdc_async_rst CDC_ASYNC_RST_N_OCL1
  (
    .src_arst               (rst_main_n               ),
    .dest_clk               (clk_main_a0              ),
    .dest_arst              (ocl1_rst_n_sync          )
  );

  lib_pipe #(.WIDTH(1), .STAGES(4)) PIPE_RST_N_CORE
  (.clk(clk_main_a0), .rst_n(1'b1), .in_bus(core_rst_n_sync), .out_bus(core_rst_n));

  lib_pipe #(.WIDTH(1), .STAGES(4)) PIPE_RST_N_DDR
  (.clk(clk_main_a0), .rst_n(1'b1), .in_bus(ddr_rst_n_sync), .out_bus(ddr_rst_n));

  lib_pipe #(.WIDTH(1), .STAGES(4)) PIPE_RST_N_HBM
  (.clk(clk_main_a0), .rst_n(1'b1), .in_bus(hbm_rst_n_sync), .out_bus(hbm_rst_n));

  lib_pipe #(.WIDTH(1), .STAGES(4)) PIPE_RST_N_PCIS0
  (.clk(clk_main_a0), .rst_n(1'b1), .in_bus(pcis0_rst_n_sync), .out_bus(pcis0_rst_n));

  lib_pipe #(.WIDTH(1), .STAGES(4)) PIPE_RST_N_PCIS1
  (.clk(clk_main_a0), .rst_n(1'b1), .in_bus(pcis1_rst_n_sync), .out_bus(pcis1_rst_n));

  lib_pipe #(.WIDTH(1), .STAGES(4)) PIPE_RST_N_OCL0
  (.clk(clk_main_a0), .rst_n(1'b1), .in_bus(ocl0_rst_n_sync), .out_bus(ocl0_rst_n));

  lib_pipe #(.WIDTH(1), .STAGES(4)) PIPE_RST_N_OCL1
  (.clk(clk_main_a0), .rst_n(1'b1), .in_bus(ocl1_rst_n_sync), .out_bus(ocl1_rst_n));

  // ---------------------------------------------------------------------
  // Globals: PCIe ID straps, virtual LEDs, status, DMA-full
  // ---------------------------------------------------------------------
  logic hbm_ready;

  always_ff @(posedge clk_main_a0) begin
    cl_sh_id0 <= `CL_SH_ID0;
    cl_sh_id1 <= `CL_SH_ID1;
  end

  always_comb begin
    // LED 0 is HBM initialization done -- the one bit worth having without
    // a working host interface. STATUS.HBM_READY carries the same bit.
    cl_sh_status_vled = 16'(hbm_ready);
    cl_sh_status0     = 32'b0;
    cl_sh_status1     = 32'b0;
    cl_sh_status2     = 32'b0;
    cl_sh_dma_wr_full = 1'b0;
    cl_sh_dma_rd_full = 1'b0;
  end

  // ---------------------------------------------------------------------
  // Function level reset: register the assertion and pulse done.
  // ---------------------------------------------------------------------
  logic sh_cl_flr_assert_q;

  always_ff @(posedge clk_main_a0)
    if (!core_rst_n) begin
      sh_cl_flr_assert_q <= 1'b0;
      cl_sh_flr_done     <= 1'b0;
    end else begin
      sh_cl_flr_assert_q <= sh_cl_flr_assert;
      cl_sh_flr_done     <= sh_cl_flr_assert_q && !cl_sh_flr_done;
    end

  // ---------------------------------------------------------------------
  // Unused shell faces. A tied-off slave face must still refuse cleanly
  // rather than hang its interconnect, which is why the ready/valid pins
  // are driven low rather than left dark.
  // ---------------------------------------------------------------------

  // PCIe master (pcim): no CL-mastered host traffic.
  always_comb begin
    cl_sh_pcim_awid    = 16'b0;
    cl_sh_pcim_awaddr  = 64'b0;
    cl_sh_pcim_awlen   = 8'b0;
    cl_sh_pcim_awsize  = 3'b0;
    cl_sh_pcim_awburst = 2'b0;
    cl_sh_pcim_awcache = 4'b0;
    cl_sh_pcim_awlock  = 1'b0;
    cl_sh_pcim_awprot  = 3'b0;
    cl_sh_pcim_awqos   = 4'b0;
    cl_sh_pcim_awuser  = 55'b0;
    cl_sh_pcim_awvalid = 1'b0;

    cl_sh_pcim_wid     = 16'b0;
    cl_sh_pcim_wdata   = 512'b0;
    cl_sh_pcim_wstrb   = 64'b0;
    cl_sh_pcim_wlast   = 1'b0;
    cl_sh_pcim_wuser   = 64'b0;
    cl_sh_pcim_wvalid  = 1'b0;

    cl_sh_pcim_bready  = 1'b0;

    cl_sh_pcim_arid    = 16'b0;
    cl_sh_pcim_araddr  = 64'b0;
    cl_sh_pcim_arlen   = 8'b0;
    cl_sh_pcim_arsize  = 3'b0;
    cl_sh_pcim_arburst = 2'b0;
    cl_sh_pcim_arcache = 4'b0;
    cl_sh_pcim_arlock  = 1'b0;
    cl_sh_pcim_arprot  = 3'b0;
    cl_sh_pcim_arqos   = 4'b0;
    cl_sh_pcim_aruser  = 55'b0;
    cl_sh_pcim_arvalid = 1'b0;

    cl_sh_pcim_rready  = 1'b0;
  end

  // ManagementPF BAR4 (sda): unused.
  always_comb begin
    cl_sda_awready = 1'b0;
    cl_sda_wready  = 1'b0;
    cl_sda_bresp   = 2'b0;
    cl_sda_bvalid  = 1'b0;
    cl_sda_arready = 1'b0;
    cl_sda_rdata   = 32'b0;
    cl_sda_rresp   = 2'b0;
    cl_sda_rvalid  = 1'b0;
  end

  // User interrupts: the control plane is polled, not interrupt-driven.
  always_comb cl_sh_apppf_irq_req = 16'b0;

  // Virtual JTAG: no debug bridge in this CL.
  always_comb tdo = 1'b0;

  // The shell's PCIe endpoint / root-port test transceivers are unused.
  always_comb begin
    PCIE_EP_TXP    = 8'b0;
    PCIE_EP_TXN    = 8'b0;
    PCIE_RP_PERSTN = 1'b0;
    PCIE_RP_TXP    = 8'b0;
    PCIE_RP_TXN    = 8'b0;
  end

  // ---------------------------------------------------------------------
  // sh_ddr with the controller removed. The DDR4 pins terminate here and
  // the shell's stat bus is answered from the CL, which is required even
  // with DDR_PRESENT = 0 or the stat interface hangs.
  // ---------------------------------------------------------------------
  logic         ddr_tie_zero;
  logic [ 15:0] ddr_tie_zero_id;
  logic [ 63:0] ddr_tie_zero_addr;
  logic [  7:0] ddr_tie_zero_len;
  logic [511:0] ddr_tie_zero_data;
  logic [ 63:0] ddr_tie_zero_strb;

  always_comb begin
    ddr_tie_zero      = 1'b0;
    ddr_tie_zero_id   = 16'b0;
    ddr_tie_zero_addr = 64'b0;
    ddr_tie_zero_len  = 8'b0;
    ddr_tie_zero_data = 512'b0;
    ddr_tie_zero_strb = 64'b0;
  end

  sh_ddr
  #(
    .DDR_PRESENT               (0                            )
  )
  SH_DDR
  (
    .clk                       (clk_main_a0                  ),
    .rst_n                     (ddr_rst_n                    ),
    .stat_clk                  (clk_main_a0                  ),
    .stat_rst_n                (ddr_rst_n                    ),
    .CLK_DIMM_DP               (CLK_DIMM_DP                  ),
    .CLK_DIMM_DN               (CLK_DIMM_DN                  ),
    .M_ACT_N                   (M_ACT_N                      ),
    .M_MA                      (M_MA                         ),
    .M_BA                      (M_BA                         ),
    .M_BG                      (M_BG                         ),
    .M_CKE                     (M_CKE                        ),
    .M_ODT                     (M_ODT                        ),
    .M_CS_N                    (M_CS_N                       ),
    .M_CLK_DN                  (M_CLK_DN                     ),
    .M_CLK_DP                  (M_CLK_DP                     ),
    .M_PAR                     (M_PAR                        ),
    .M_DQ                      (M_DQ                         ),
    .M_ECC                     (M_ECC                        ),
    .M_DQS_DP                  (M_DQS_DP                     ),
    .M_DQS_DN                  (M_DQS_DN                     ),
    .cl_RST_DIMM_N             (RST_DIMM_N                   ),
    .cl_sh_ddr_axi_awid        (ddr_tie_zero_id              ),
    .cl_sh_ddr_axi_awaddr      (ddr_tie_zero_addr            ),
    .cl_sh_ddr_axi_awlen       (ddr_tie_zero_len             ),
    .cl_sh_ddr_axi_awsize      (3'd6                         ),
    .cl_sh_ddr_axi_awvalid     (ddr_tie_zero                 ),
    .cl_sh_ddr_axi_awburst     (2'b01                        ),
    .cl_sh_ddr_axi_awuser      (1'd0                         ),
    .cl_sh_ddr_axi_awready     (                             ),
    .cl_sh_ddr_axi_wdata       (ddr_tie_zero_data            ),
    .cl_sh_ddr_axi_wstrb       (ddr_tie_zero_strb            ),
    .cl_sh_ddr_axi_wlast       (ddr_tie_zero                 ),
    .cl_sh_ddr_axi_wvalid      (ddr_tie_zero                 ),
    .cl_sh_ddr_axi_wready      (                             ),
    .cl_sh_ddr_axi_bid         (                             ),
    .cl_sh_ddr_axi_bresp       (                             ),
    .cl_sh_ddr_axi_bvalid      (                             ),
    .cl_sh_ddr_axi_bready      (ddr_tie_zero                 ),
    .cl_sh_ddr_axi_arid        (ddr_tie_zero_id              ),
    .cl_sh_ddr_axi_araddr      (ddr_tie_zero_addr            ),
    .cl_sh_ddr_axi_arlen       (ddr_tie_zero_len             ),
    .cl_sh_ddr_axi_arsize      (3'd6                         ),
    .cl_sh_ddr_axi_arvalid     (ddr_tie_zero                 ),
    .cl_sh_ddr_axi_arburst     (2'b01                        ),
    .cl_sh_ddr_axi_aruser      (1'd0                         ),
    .cl_sh_ddr_axi_arready     (                             ),
    .cl_sh_ddr_axi_rid         (                             ),
    .cl_sh_ddr_axi_rdata       (                             ),
    .cl_sh_ddr_axi_rresp       (                             ),
    .cl_sh_ddr_axi_rlast       (                             ),
    .cl_sh_ddr_axi_rvalid      (                             ),
    .cl_sh_ddr_axi_rready      (ddr_tie_zero                 ),
    .sh_ddr_stat_bus_addr      (8'd0                         ),
    .sh_ddr_stat_bus_wdata     (32'd0                        ),
    .sh_ddr_stat_bus_wr        (1'd0                         ),
    .sh_ddr_stat_bus_rd        (1'd0                         ),
    .sh_ddr_stat_bus_ack       (                             ),
    .sh_ddr_stat_bus_rdata     (                             ),
    .ddr_sh_stat_int           (                             ),
    .sh_cl_ddr_is_ready        (                             )
  );

  always_comb begin
    cl_sh_ddr_stat_ack   = 1'd1;
    cl_sh_ddr_stat_rdata = 32'd0;
    cl_sh_ddr_stat_int   = 8'd0;
  end

  // ---------------------------------------------------------------------
  // The HBM IP. The wrapper takes the shell's 100 MHz `clk_hbm_ref` as the
  // IP's reference and APB clock and its own MMCM makes the 450 MHz AXI
  // clock from it; the reset ladders into both domains are the wrapper's,
  // and so is the monitor APB it hands back to the shell. Its stats
  // interface (an HBM soft reset and an initialization-status read) is
  // unused and quiesced -- the one status bit we need is `o_hbm_ready`,
  // which the wrapper has already brought into the 250 MHz domain.
  // ---------------------------------------------------------------------
  logic clk_hbm_axi;
  logic rst_hbm_axi_n;
  logic rst_hbm_apb_n;
  logic [7:0] hbm_stat_int;

  cfg_bus_t hbm_stat_bus();

  always_comb begin
    hbm_stat_bus.addr  = 32'b0;
    hbm_stat_bus.wdata = 32'b0;
    hbm_stat_bus.wr    = 1'b0;
    hbm_stat_bus.rd    = 1'b0;
    hbm_stat_bus.user  = 3'b0;
  end

  // The plane arrays the wrapper takes, one entry per HBM AXI port. Plane
  // (s, c) is written at index 4s + c below.
  logic [AXI_ADDR_W-1:0]   hbm_araddr  [0:NUM_PORTS-1];
  logic [1:0]              hbm_arburst [0:NUM_PORTS-1];
  logic [AXI_ID_W-1:0]     hbm_arid    [0:NUM_PORTS-1];
  logic [3:0]              hbm_arlen   [0:NUM_PORTS-1];
  logic [2:0]              hbm_arsize  [0:NUM_PORTS-1];
  logic                    hbm_arvalid [0:NUM_PORTS-1];
  logic                    hbm_arready [0:NUM_PORTS-1];
  logic [AXI_ADDR_W-1:0]   hbm_awaddr  [0:NUM_PORTS-1];
  logic [1:0]              hbm_awburst [0:NUM_PORTS-1];
  logic [AXI_ID_W-1:0]     hbm_awid    [0:NUM_PORTS-1];
  logic [3:0]              hbm_awlen   [0:NUM_PORTS-1];
  logic [2:0]              hbm_awsize  [0:NUM_PORTS-1];
  logic                    hbm_awvalid [0:NUM_PORTS-1];
  logic                    hbm_awready [0:NUM_PORTS-1];
  logic [AXI_DATA_W-1:0]   hbm_wdata   [0:NUM_PORTS-1];
  logic                    hbm_wlast   [0:NUM_PORTS-1];
  logic [AXI_DATA_W/8-1:0] hbm_wstrb   [0:NUM_PORTS-1];
  logic                    hbm_wvalid  [0:NUM_PORTS-1];
  logic                    hbm_wready  [0:NUM_PORTS-1];
  logic [AXI_DATA_W-1:0]   hbm_rdata   [0:NUM_PORTS-1];
  logic [AXI_ID_W-1:0]     hbm_rid     [0:NUM_PORTS-1];
  logic                    hbm_rlast   [0:NUM_PORTS-1];
  logic [1:0]              hbm_rresp   [0:NUM_PORTS-1];
  logic                    hbm_rvalid  [0:NUM_PORTS-1];
  logic                    hbm_rready  [0:NUM_PORTS-1];
  logic [AXI_ID_W-1:0]     hbm_bid     [0:NUM_PORTS-1];
  logic [1:0]              hbm_bresp   [0:NUM_PORTS-1];
  logic                    hbm_bvalid  [0:NUM_PORTS-1];
  logic                    hbm_bready  [0:NUM_PORTS-1];

  cl_gpu_hbm_wrapper
  #(
    .NUM_OF_AXI_PORTS       (NUM_PORTS                ),
    .AXI4_INTERFACE         (0                        ),
    .AXLEN_WIDTH            (4                        )
  )
  HBM_WRAPPER_I
  (
    .i_clk_hbm_ref          (clk_hbm_ref              ),
    .i_clk_250m             (clk_main_a0              ),
    .i_rst_250m_n           (hbm_rst_n                ),
    .o_clk_450m             (clk_hbm_axi              ),
    .o_rst_450m_n           (rst_hbm_axi_n            ),
    .o_rst_100m_n           (rst_hbm_apb_n            ),
    .i_axi_araddr           (hbm_araddr               ),
    .i_axi_arburst          (hbm_arburst              ),
    .i_axi_arid             (hbm_arid                 ),
    .i_axi_arlen            (hbm_arlen                ),
    .i_axi_arsize           (hbm_arsize               ),
    .i_axi_arvalid          (hbm_arvalid              ),
    .i_axi_awaddr           (hbm_awaddr               ),
    .i_axi_awburst          (hbm_awburst              ),
    .i_axi_awid             (hbm_awid                 ),
    .i_axi_awlen            (hbm_awlen                ),
    .i_axi_awsize           (hbm_awsize               ),
    .i_axi_awvalid          (hbm_awvalid              ),
    .i_axi_rready           (hbm_rready               ),
    .i_axi_bready           (hbm_bready               ),
    .i_axi_wdata            (hbm_wdata                ),
    .i_axi_wlast            (hbm_wlast                ),
    .i_axi_wstrb            (hbm_wstrb                ),
    .i_axi_wvalid           (hbm_wvalid               ),
    .o_axi_arready          (hbm_arready              ),
    .o_axi_awready          (hbm_awready              ),
    .o_axi_rdata            (hbm_rdata                ),
    .o_axi_rid              (hbm_rid                  ),
    .o_axi_rlast            (hbm_rlast                ),
    .o_axi_rresp            (hbm_rresp                ),
    .o_axi_rvalid           (hbm_rvalid               ),
    .o_axi_wready           (hbm_wready               ),
    .o_axi_bid              (hbm_bid                  ),
    .o_axi_bresp            (hbm_bresp                ),
    .o_axi_bvalid           (hbm_bvalid               ),

    // The shell's HBM monitor tap: thermal and health visibility on the two
    // stacks, which is worth having on real HBM under sustained load.
    .i_hbm_apb_preset_n_1   (hbm_apb_preset_n_1       ),
    .o_hbm_apb_paddr_1      (hbm_apb_paddr_1          ),
    .o_hbm_apb_pprot_1      (hbm_apb_pprot_1          ),
    .o_hbm_apb_psel_1       (hbm_apb_psel_1           ),
    .o_hbm_apb_penable_1    (hbm_apb_penable_1        ),
    .o_hbm_apb_pwrite_1     (hbm_apb_pwrite_1         ),
    .o_hbm_apb_pwdata_1     (hbm_apb_pwdata_1         ),
    .o_hbm_apb_pstrb_1      (hbm_apb_pstrb_1          ),
    .o_hbm_apb_pready_1     (hbm_apb_pready_1         ),
    .o_hbm_apb_prdata_1     (hbm_apb_prdata_1         ),
    .o_hbm_apb_pslverr_1    (hbm_apb_pslverr_1        ),
    .i_hbm_apb_preset_n_0   (hbm_apb_preset_n_0       ),
    .o_hbm_apb_paddr_0      (hbm_apb_paddr_0          ),
    .o_hbm_apb_pprot_0      (hbm_apb_pprot_0          ),
    .o_hbm_apb_psel_0       (hbm_apb_psel_0           ),
    .o_hbm_apb_penable_0    (hbm_apb_penable_0        ),
    .o_hbm_apb_pwrite_0     (hbm_apb_pwrite_0         ),
    .o_hbm_apb_pwdata_0     (hbm_apb_pwdata_0         ),
    .o_hbm_apb_pstrb_0      (hbm_apb_pstrb_0          ),
    .o_hbm_apb_pready_0     (hbm_apb_pready_0         ),
    .o_hbm_apb_prdata_0     (hbm_apb_prdata_0         ),
    .o_hbm_apb_pslverr_0    (hbm_apb_pslverr_0        ),

    .hbm_stat_bus           (hbm_stat_bus             ),
    .o_cl_sh_hbm_stat_int   (hbm_stat_int             ),
    .o_hbm_ready            (hbm_ready                )
  );

  // ---------------------------------------------------------------------
  // dma_pcis: two register-slice stages down to the CL core's `ld` face.
  // ---------------------------------------------------------------------
  logic [LD_ID_W-1:0] pcis0_awid;
  logic [63:0]        pcis0_awaddr;
  logic [7:0]         pcis0_awlen;
  logic [2:0]         pcis0_awsize;
  logic [1:0]         pcis0_awburst;
  logic               pcis0_awvalid;
  logic               pcis0_awready;
  logic [511:0]       pcis0_wdata;
  logic [63:0]        pcis0_wstrb;
  logic               pcis0_wlast;
  logic               pcis0_wvalid;
  logic               pcis0_wready;
  logic [LD_ID_W-1:0] pcis0_bid;
  logic [1:0]         pcis0_bresp;
  logic               pcis0_bvalid;
  logic               pcis0_bready;
  logic [LD_ID_W-1:0] pcis0_arid;
  logic [63:0]        pcis0_araddr;
  logic [7:0]         pcis0_arlen;
  logic [2:0]         pcis0_arsize;
  logic [1:0]         pcis0_arburst;
  logic               pcis0_arvalid;
  logic               pcis0_arready;
  logic [LD_ID_W-1:0] pcis0_rid;
  logic [511:0]       pcis0_rdata;
  logic [1:0]         pcis0_rresp;
  logic               pcis0_rlast;
  logic               pcis0_rvalid;
  logic               pcis0_rready;

  logic [LD_ID_W-1:0] pcis1_awid;
  logic [63:0]        pcis1_awaddr;
  logic [7:0]         pcis1_awlen;
  logic [2:0]         pcis1_awsize;
  logic [1:0]         pcis1_awburst;
  logic               pcis1_awvalid;
  logic               pcis1_awready;
  logic [511:0]       pcis1_wdata;
  logic [63:0]        pcis1_wstrb;
  logic               pcis1_wlast;
  logic               pcis1_wvalid;
  logic               pcis1_wready;
  logic [LD_ID_W-1:0] pcis1_bid;
  logic [1:0]         pcis1_bresp;
  logic               pcis1_bvalid;
  logic               pcis1_bready;
  logic [LD_ID_W-1:0] pcis1_arid;
  logic [63:0]        pcis1_araddr;
  logic [7:0]         pcis1_arlen;
  logic [2:0]         pcis1_arsize;
  logic [1:0]         pcis1_arburst;
  logic               pcis1_arvalid;
  logic               pcis1_arready;
  logic [LD_ID_W-1:0] pcis1_rid;
  logic [511:0]       pcis1_rdata;
  logic [1:0]         pcis1_rresp;
  logic               pcis1_rlast;
  logic               pcis1_rvalid;
  logic               pcis1_rready;

  // ---------------------------------------------------------------------
  // ocl: two AXI4-Lite register slices, shell -> slice 0 -> slice 1 -> CSR
  // ---------------------------------------------------------------------
  logic        ocl0_awvalid;
  logic        ocl0_awready;
  logic [31:0] ocl0_awaddr;
  logic        ocl0_wvalid;
  logic        ocl0_wready;
  logic [31:0] ocl0_wdata;
  logic [3:0]  ocl0_wstrb;
  logic        ocl0_bvalid;
  logic        ocl0_bready;
  logic [1:0]  ocl0_bresp;
  logic        ocl0_arvalid;
  logic        ocl0_arready;
  logic [31:0] ocl0_araddr;
  logic        ocl0_rvalid;
  logic        ocl0_rready;
  logic [31:0] ocl0_rdata;
  logic [1:0]  ocl0_rresp;

  logic        ocl1_awvalid;
  logic        ocl1_awready;
  logic [31:0] ocl1_awaddr;
  logic        ocl1_wvalid;
  logic        ocl1_wready;
  logic [31:0] ocl1_wdata;
  logic [3:0]  ocl1_wstrb;
  logic        ocl1_bvalid;
  logic        ocl1_bready;
  logic [1:0]  ocl1_bresp;
  logic        ocl1_arvalid;
  logic        ocl1_arready;
  logic [31:0] ocl1_araddr;
  logic        ocl1_rvalid;
  logic        ocl1_rready;
  logic [31:0] ocl1_rdata;
  logic [1:0]  ocl1_rresp;

  axi_register_slice_light AXIL_REG_SLC_OCL_0
  (
    .aclk                   (clk_main_a0              ),
    .aresetn                (ocl0_rst_n                ),
    .s_axi_awaddr           (ocl_cl_awaddr            ),
    .s_axi_awvalid          (ocl_cl_awvalid           ),
    .s_axi_awready          (cl_ocl_awready           ),
    .s_axi_wdata            (ocl_cl_wdata             ),
    .s_axi_wstrb            (ocl_cl_wstrb             ),
    .s_axi_wvalid           (ocl_cl_wvalid            ),
    .s_axi_wready           (cl_ocl_wready            ),
    .s_axi_bresp            (cl_ocl_bresp             ),
    .s_axi_bvalid           (cl_ocl_bvalid            ),
    .s_axi_bready           (ocl_cl_bready            ),
    .s_axi_araddr           (ocl_cl_araddr            ),
    .s_axi_arvalid          (ocl_cl_arvalid           ),
    .s_axi_arready          (cl_ocl_arready           ),
    .s_axi_rdata            (cl_ocl_rdata             ),
    .s_axi_rresp            (cl_ocl_rresp             ),
    .s_axi_rvalid           (cl_ocl_rvalid            ),
    .s_axi_rready           (ocl_cl_rready            ),

    .m_axi_awaddr           (ocl0_awaddr              ),
    .m_axi_awvalid          (ocl0_awvalid             ),
    .m_axi_awready          (ocl0_awready             ),
    .m_axi_wdata            (ocl0_wdata               ),
    .m_axi_wstrb            (ocl0_wstrb               ),
    .m_axi_wvalid           (ocl0_wvalid              ),
    .m_axi_wready           (ocl0_wready              ),
    .m_axi_bresp            (ocl0_bresp               ),
    .m_axi_bvalid           (ocl0_bvalid              ),
    .m_axi_bready           (ocl0_bready              ),
    .m_axi_araddr           (ocl0_araddr              ),
    .m_axi_arvalid          (ocl0_arvalid             ),
    .m_axi_arready          (ocl0_arready             ),
    .m_axi_rdata            (ocl0_rdata               ),
    .m_axi_rresp            (ocl0_rresp               ),
    .m_axi_rvalid           (ocl0_rvalid              ),
    .m_axi_rready           (ocl0_rready              )
  );

  axi_register_slice_light AXIL_REG_SLC_OCL_1
  (
    .aclk                   (clk_main_a0              ),
    .aresetn                (ocl1_rst_n                ),
    .s_axi_awaddr           (ocl0_awaddr              ),
    .s_axi_awvalid          (ocl0_awvalid             ),
    .s_axi_awready          (ocl0_awready             ),
    .s_axi_wdata            (ocl0_wdata               ),
    .s_axi_wstrb            (ocl0_wstrb               ),
    .s_axi_wvalid           (ocl0_wvalid              ),
    .s_axi_wready           (ocl0_wready              ),
    .s_axi_bresp            (ocl0_bresp               ),
    .s_axi_bvalid           (ocl0_bvalid              ),
    .s_axi_bready           (ocl0_bready              ),
    .s_axi_araddr           (ocl0_araddr              ),
    .s_axi_arvalid          (ocl0_arvalid             ),
    .s_axi_arready          (ocl0_arready             ),
    .s_axi_rdata            (ocl0_rdata               ),
    .s_axi_rresp            (ocl0_rresp               ),
    .s_axi_rvalid           (ocl0_rvalid              ),
    .s_axi_rready           (ocl0_rready              ),

    .m_axi_awaddr           (ocl1_awaddr              ),
    .m_axi_awvalid          (ocl1_awvalid             ),
    .m_axi_awready          (ocl1_awready             ),
    .m_axi_wdata            (ocl1_wdata               ),
    .m_axi_wstrb            (ocl1_wstrb               ),
    .m_axi_wvalid           (ocl1_wvalid              ),
    .m_axi_wready           (ocl1_wready              ),
    .m_axi_bresp            (ocl1_bresp               ),
    .m_axi_bvalid           (ocl1_bvalid              ),
    .m_axi_bready           (ocl1_bready              ),
    .m_axi_araddr           (ocl1_araddr              ),
    .m_axi_arvalid          (ocl1_arvalid             ),
    .m_axi_arready          (ocl1_arready             ),
    .m_axi_rdata            (ocl1_rdata               ),
    .m_axi_rresp            (ocl1_rresp               ),
    .m_axi_rvalid           (ocl1_rvalid              ),
    .m_axi_rready           (ocl1_rready              )
  );

  axi_register_slice AXI4_REG_SLC_PCIS_0
  (
    .aclk                   (clk_main_a0              ),
    .aresetn                (pcis0_rst_n               ),
    .s_axi_awid             (sh_cl_dma_pcis_awid      ),
    .s_axi_awaddr           (sh_cl_dma_pcis_awaddr    ),
    .s_axi_awlen            (sh_cl_dma_pcis_awlen     ),
    .s_axi_awsize           (sh_cl_dma_pcis_awsize    ),
    // The real burst type must reach the window blocks: load_bridge's
    // §6.7 admission screen SLVERRs a WRAP burst, and a constant INCR here
    // would silently disarm it.
    .s_axi_awburst          (sh_cl_dma_pcis_awburst   ),
    .s_axi_awlock           (DEF_AXLOCK               ),
    .s_axi_awcache          (DEF_AXCACHE              ),
    .s_axi_awprot           (DEF_AXPROT               ),
    .s_axi_awregion         (DEF_AXREGION             ),
    .s_axi_awqos            (DEF_AXQOS                ),
    .s_axi_awvalid          (sh_cl_dma_pcis_awvalid   ),
    .s_axi_awready          (cl_sh_dma_pcis_awready   ),
    .s_axi_wdata            (sh_cl_dma_pcis_wdata     ),
    .s_axi_wstrb            (sh_cl_dma_pcis_wstrb     ),
    .s_axi_wlast            (sh_cl_dma_pcis_wlast     ),
    .s_axi_wvalid           (sh_cl_dma_pcis_wvalid    ),
    .s_axi_wready           (cl_sh_dma_pcis_wready    ),
    .s_axi_bid              (cl_sh_dma_pcis_bid       ),
    .s_axi_bresp            (cl_sh_dma_pcis_bresp     ),
    .s_axi_bvalid           (cl_sh_dma_pcis_bvalid    ),
    .s_axi_bready           (sh_cl_dma_pcis_bready    ),
    .s_axi_arid             (sh_cl_dma_pcis_arid      ),
    .s_axi_araddr           (sh_cl_dma_pcis_araddr    ),
    .s_axi_arlen            (sh_cl_dma_pcis_arlen     ),
    .s_axi_arsize           (sh_cl_dma_pcis_arsize    ),
    .s_axi_arburst          (sh_cl_dma_pcis_arburst   ),
    .s_axi_arlock           (DEF_AXLOCK               ),
    .s_axi_arcache          (DEF_AXCACHE              ),
    .s_axi_arprot           (DEF_AXPROT               ),
    .s_axi_arregion         (DEF_AXREGION             ),
    .s_axi_arqos            (DEF_AXQOS                ),
    .s_axi_arvalid          (sh_cl_dma_pcis_arvalid   ),
    .s_axi_arready          (cl_sh_dma_pcis_arready   ),
    .s_axi_rid              (cl_sh_dma_pcis_rid       ),
    .s_axi_rdata            (cl_sh_dma_pcis_rdata     ),
    .s_axi_rresp            (cl_sh_dma_pcis_rresp     ),
    .s_axi_rlast            (cl_sh_dma_pcis_rlast     ),
    .s_axi_rvalid           (cl_sh_dma_pcis_rvalid    ),
    .s_axi_rready           (sh_cl_dma_pcis_rready    ),

    .m_axi_awid             (pcis0_awid               ),
    .m_axi_awaddr           (pcis0_awaddr             ),
    .m_axi_awlen            (pcis0_awlen              ),
    .m_axi_awsize           (pcis0_awsize             ),
    .m_axi_awburst          (pcis0_awburst            ),
    .m_axi_awlock           (                         ),
    .m_axi_awcache          (                         ),
    .m_axi_awprot           (                         ),
    .m_axi_awregion         (                         ),
    .m_axi_awqos            (                         ),
    .m_axi_awvalid          (pcis0_awvalid            ),
    .m_axi_awready          (pcis0_awready            ),
    .m_axi_wdata            (pcis0_wdata              ),
    .m_axi_wstrb            (pcis0_wstrb              ),
    .m_axi_wlast            (pcis0_wlast              ),
    .m_axi_wvalid           (pcis0_wvalid             ),
    .m_axi_wready           (pcis0_wready             ),
    .m_axi_bid              (pcis0_bid                ),
    .m_axi_bresp            (pcis0_bresp              ),
    .m_axi_bvalid           (pcis0_bvalid             ),
    .m_axi_bready           (pcis0_bready             ),
    .m_axi_arid             (pcis0_arid               ),
    .m_axi_araddr           (pcis0_araddr             ),
    .m_axi_arlen            (pcis0_arlen              ),
    .m_axi_arsize           (pcis0_arsize             ),
    .m_axi_arburst          (pcis0_arburst            ),
    .m_axi_arlock           (                         ),
    .m_axi_arcache          (                         ),
    .m_axi_arprot           (                         ),
    .m_axi_arregion         (                         ),
    .m_axi_arqos            (                         ),
    .m_axi_arvalid          (pcis0_arvalid            ),
    .m_axi_arready          (pcis0_arready            ),
    .m_axi_rid              (pcis0_rid                ),
    .m_axi_rdata            (pcis0_rdata              ),
    .m_axi_rresp            (pcis0_rresp              ),
    .m_axi_rlast            (pcis0_rlast              ),
    .m_axi_rvalid           (pcis0_rvalid             ),
    .m_axi_rready           (pcis0_rready             )
  );

  axi_register_slice AXI4_REG_SLC_PCIS_1
  (
    .aclk                   (clk_main_a0              ),
    .aresetn                (pcis1_rst_n               ),
    .s_axi_awid             (pcis0_awid               ),
    .s_axi_awaddr           (pcis0_awaddr             ),
    .s_axi_awlen            (pcis0_awlen              ),
    .s_axi_awsize           (pcis0_awsize             ),
    .s_axi_awburst          (pcis0_awburst            ),
    .s_axi_awlock           (DEF_AXLOCK               ),
    .s_axi_awcache          (DEF_AXCACHE              ),
    .s_axi_awprot           (DEF_AXPROT               ),
    .s_axi_awregion         (DEF_AXREGION             ),
    .s_axi_awqos            (DEF_AXQOS                ),
    .s_axi_awvalid          (pcis0_awvalid            ),
    .s_axi_awready          (pcis0_awready            ),
    .s_axi_wdata            (pcis0_wdata              ),
    .s_axi_wstrb            (pcis0_wstrb              ),
    .s_axi_wlast            (pcis0_wlast              ),
    .s_axi_wvalid           (pcis0_wvalid             ),
    .s_axi_wready           (pcis0_wready             ),
    .s_axi_bid              (pcis0_bid                ),
    .s_axi_bresp            (pcis0_bresp              ),
    .s_axi_bvalid           (pcis0_bvalid             ),
    .s_axi_bready           (pcis0_bready             ),
    .s_axi_arid             (pcis0_arid               ),
    .s_axi_araddr           (pcis0_araddr             ),
    .s_axi_arlen            (pcis0_arlen              ),
    .s_axi_arsize           (pcis0_arsize             ),
    .s_axi_arburst          (pcis0_arburst            ),
    .s_axi_arlock           (DEF_AXLOCK               ),
    .s_axi_arcache          (DEF_AXCACHE              ),
    .s_axi_arprot           (DEF_AXPROT               ),
    .s_axi_arregion         (DEF_AXREGION             ),
    .s_axi_arqos            (DEF_AXQOS                ),
    .s_axi_arvalid          (pcis0_arvalid            ),
    .s_axi_arready          (pcis0_arready            ),
    .s_axi_rid              (pcis0_rid                ),
    .s_axi_rdata            (pcis0_rdata              ),
    .s_axi_rresp            (pcis0_rresp              ),
    .s_axi_rlast            (pcis0_rlast              ),
    .s_axi_rvalid           (pcis0_rvalid             ),
    .s_axi_rready           (pcis0_rready             ),

    .m_axi_awid             (pcis1_awid               ),
    .m_axi_awaddr           (pcis1_awaddr             ),
    .m_axi_awlen            (pcis1_awlen              ),
    .m_axi_awsize           (pcis1_awsize             ),
    .m_axi_awburst          (pcis1_awburst            ),
    .m_axi_awlock           (                         ),
    .m_axi_awcache          (                         ),
    .m_axi_awprot           (                         ),
    .m_axi_awregion         (                         ),
    .m_axi_awqos            (                         ),
    .m_axi_awvalid          (pcis1_awvalid            ),
    .m_axi_awready          (pcis1_awready            ),
    .m_axi_wdata            (pcis1_wdata              ),
    .m_axi_wstrb            (pcis1_wstrb              ),
    .m_axi_wlast            (pcis1_wlast              ),
    .m_axi_wvalid           (pcis1_wvalid             ),
    .m_axi_wready           (pcis1_wready             ),
    .m_axi_bid              (pcis1_bid                ),
    .m_axi_bresp            (pcis1_bresp              ),
    .m_axi_bvalid           (pcis1_bvalid             ),
    .m_axi_bready           (pcis1_bready             ),
    .m_axi_arid             (pcis1_arid               ),
    .m_axi_araddr           (pcis1_araddr             ),
    .m_axi_arlen            (pcis1_arlen              ),
    .m_axi_arsize           (pcis1_arsize             ),
    .m_axi_arburst          (pcis1_arburst            ),
    .m_axi_arlock           (                         ),
    .m_axi_arcache          (                         ),
    .m_axi_arprot           (                         ),
    .m_axi_arregion         (                         ),
    .m_axi_arqos            (                         ),
    .m_axi_arvalid          (pcis1_arvalid            ),
    .m_axi_arready          (pcis1_arready            ),
    .m_axi_rid              (pcis1_rid                ),
    .m_axi_rdata            (pcis1_rdata              ),
    .m_axi_rresp            (pcis1_rresp              ),
    .m_axi_rlast            (pcis1_rlast              ),
    .m_axi_rvalid           (pcis1_rvalid             ),
    .m_axi_rready           (pcis1_rready             )
  );

  // ---------------------------------------------------------------------
  // The CL core
  // ---------------------------------------------------------------------
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_arvalid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_arready;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_ADDR_W-1:0]    core_araddr;
  logic [NUM_SMS-1:0][NUM_CH-1:0][3:0]               core_arlen;
  logic [NUM_SMS-1:0][NUM_CH-1:0][2:0]               core_arsize;
  logic [NUM_SMS-1:0][NUM_CH-1:0][1:0]               core_arburst;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_ID_W-1:0]      core_arid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_rvalid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_rready;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_DATA_W-1:0]    core_rdata;
  logic [NUM_SMS-1:0][NUM_CH-1:0][1:0]               core_rresp;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_rlast;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_ID_W-1:0]      core_rid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_awvalid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_awready;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_ADDR_W-1:0]    core_awaddr;
  logic [NUM_SMS-1:0][NUM_CH-1:0][3:0]               core_awlen;
  logic [NUM_SMS-1:0][NUM_CH-1:0][2:0]               core_awsize;
  logic [NUM_SMS-1:0][NUM_CH-1:0][1:0]               core_awburst;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_ID_W-1:0]      core_awid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_wvalid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_wready;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_DATA_W-1:0]    core_wdata;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_DATA_W/8-1:0]  core_wstrb;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_wlast;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_ID_W-1:0]      core_wid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_bvalid;
  logic [NUM_SMS-1:0][NUM_CH-1:0]                    core_bready;
  logic [NUM_SMS-1:0][NUM_CH-1:0][1:0]               core_bresp;
  logic [NUM_SMS-1:0][NUM_CH-1:0][AXI_ID_W-1:0]      core_bid;

  cl_core
  #(
    .NUM_SMS                (NUM_SMS                  ),
    .NUM_CHANNELS           (NUM_CH                   ),
    .AXI_ADDR_W             (AXI_ADDR_W               ),
    .AXI_ID_W               (AXI_ID_W                 ),
    .LD_ID_W                (LD_ID_W                  )
  )
  CL_CORE_I
  (
    .clk                    (clk_main_a0              ),
    // The power-on reset only. `cl_core` must answer ocl reads throughout
    // HBM initialization, so it is NOT held down until `hbm_ready` -- the
    // CSR refuses a START while the memory is not up instead (§6.1.1).
    .rst_n                  (core_rst_n               ),
    .axi_clk                (clk_hbm_axi              ),
    .axi_rst_n              (rst_hbm_axi_n            ),
    .hbm_ready              (hbm_ready                ),

    // ocl: the low 12 bits only. BAR0 is far larger than the 4 KB register
    // file, so the file aliases every 4 KB above it. Accepted: one master,
    // our own software.
    .ocl_awvalid            (ocl1_awvalid             ),
    .ocl_awready            (ocl1_awready             ),
    .ocl_awaddr             (ocl1_awaddr[11:0]        ),
    .ocl_wvalid             (ocl1_wvalid              ),
    .ocl_wready             (ocl1_wready              ),
    .ocl_wdata              (ocl1_wdata               ),
    .ocl_wstrb              (ocl1_wstrb               ),
    .ocl_bvalid             (ocl1_bvalid              ),
    .ocl_bready             (ocl1_bready              ),
    .ocl_bresp              (ocl1_bresp               ),
    .ocl_arvalid            (ocl1_arvalid             ),
    .ocl_arready            (ocl1_arready             ),
    .ocl_araddr             (ocl1_araddr[11:0]        ),
    .ocl_rvalid             (ocl1_rvalid              ),
    .ocl_rready             (ocl1_rready              ),
    .ocl_rdata              (ocl1_rdata               ),
    .ocl_rresp              (ocl1_rresp               ),

    .ld_awvalid             (pcis1_awvalid            ),
    .ld_awready             (pcis1_awready            ),
    .ld_awaddr              (pcis1_awaddr             ),
    .ld_awlen               (pcis1_awlen              ),
    .ld_awsize              (pcis1_awsize             ),
    .ld_awburst             (pcis1_awburst            ),
    .ld_awid                (pcis1_awid               ),
    .ld_wvalid              (pcis1_wvalid             ),
    .ld_wready              (pcis1_wready             ),
    .ld_wdata               (pcis1_wdata              ),
    .ld_wstrb               (pcis1_wstrb              ),
    .ld_wlast               (pcis1_wlast              ),
    .ld_bvalid              (pcis1_bvalid             ),
    .ld_bready              (pcis1_bready             ),
    .ld_bresp               (pcis1_bresp              ),
    .ld_bid                 (pcis1_bid                ),
    .ld_arvalid             (pcis1_arvalid            ),
    .ld_arready             (pcis1_arready            ),
    .ld_araddr              (pcis1_araddr             ),
    .ld_arlen               (pcis1_arlen              ),
    .ld_arsize              (pcis1_arsize             ),
    .ld_arburst             (pcis1_arburst            ),
    .ld_arid                (pcis1_arid               ),
    .ld_rvalid              (pcis1_rvalid             ),
    .ld_rready              (pcis1_rready             ),
    .ld_rdata               (pcis1_rdata              ),
    .ld_rresp               (pcis1_rresp              ),
    .ld_rlast               (pcis1_rlast              ),
    .ld_rid                 (pcis1_rid                ),

    .hbm_arvalid            (core_arvalid             ),
    .hbm_arready            (core_arready             ),
    .hbm_araddr             (core_araddr              ),
    .hbm_arlen              (core_arlen               ),
    .hbm_arsize             (core_arsize              ),
    .hbm_arburst            (core_arburst             ),
    .hbm_arid               (core_arid                ),
    .hbm_rvalid             (core_rvalid              ),
    .hbm_rready             (core_rready              ),
    .hbm_rdata              (core_rdata               ),
    .hbm_rresp              (core_rresp               ),
    .hbm_rlast              (core_rlast               ),
    .hbm_rid                (core_rid                 ),
    .hbm_awvalid            (core_awvalid             ),
    .hbm_awready            (core_awready             ),
    .hbm_awaddr             (core_awaddr              ),
    .hbm_awlen              (core_awlen               ),
    .hbm_awsize             (core_awsize              ),
    .hbm_awburst            (core_awburst             ),
    .hbm_awid               (core_awid                ),
    .hbm_wvalid             (core_wvalid              ),
    .hbm_wready             (core_wready              ),
    .hbm_wdata              (core_wdata               ),
    .hbm_wstrb              (core_wstrb               ),
    .hbm_wlast              (core_wlast               ),
    .hbm_wid                (core_wid                 ),
    .hbm_bvalid             (core_bvalid              ),
    .hbm_bready             (core_bready              ),
    .hbm_bresp              (core_bresp               ),
    .hbm_bid                (core_bid                 )
  );

  // ---------------------------------------------------------------------
  // The HBM planes: one AXI3 register slice per (SM, channel), in the
  // 450 MHz domain, onto IP port 4s + c.
  // ---------------------------------------------------------------------
  genvar gs;
  genvar gc;
  generate
  for (gs = 0; gs < int'(NUM_SMS); gs++) begin : g_sm
    for (gc = 0; gc < int'(NUM_CH); gc++) begin : g_ch
      localparam int unsigned P = (gs * NUM_CH) + gc;

      cl_axi3_256b_reg_slice AXI3_REG_SLC_HBM
      (
        .aclk                 (clk_hbm_axi            ),
        .aresetn              (rst_hbm_axi_n          ),

        .s_axi_awid           (core_awid[gs][gc]      ),
        .s_axi_awaddr         (core_awaddr[gs][gc]    ),
        .s_axi_awlen          (core_awlen[gs][gc]     ),
        .s_axi_awsize         (core_awsize[gs][gc]    ),
        .s_axi_awburst        (core_awburst[gs][gc]   ),
        .s_axi_awlock         ({2{DEF_AXLOCK}}        ),
        .s_axi_awcache        (DEF_AXCACHE            ),
        .s_axi_awprot         (DEF_AXPROT             ),
        .s_axi_awqos          (DEF_AXQOS              ),
        .s_axi_awvalid        (core_awvalid[gs][gc]   ),
        .s_axi_awready        (core_awready[gs][gc]   ),
        .s_axi_wid            (core_wid[gs][gc]       ),
        .s_axi_wdata          (core_wdata[gs][gc]     ),
        .s_axi_wstrb          (core_wstrb[gs][gc]     ),
        .s_axi_wlast          (core_wlast[gs][gc]     ),
        .s_axi_wvalid         (core_wvalid[gs][gc]    ),
        .s_axi_wready         (core_wready[gs][gc]    ),
        .s_axi_bid            (core_bid[gs][gc]       ),
        .s_axi_bresp          (core_bresp[gs][gc]     ),
        .s_axi_bvalid         (core_bvalid[gs][gc]    ),
        .s_axi_bready         (core_bready[gs][gc]    ),
        .s_axi_arid           (core_arid[gs][gc]      ),
        .s_axi_araddr         (core_araddr[gs][gc]    ),
        .s_axi_arlen          (core_arlen[gs][gc]     ),
        .s_axi_arsize         (core_arsize[gs][gc]    ),
        .s_axi_arburst        (core_arburst[gs][gc]   ),
        .s_axi_arlock         ({2{DEF_AXLOCK}}        ),
        .s_axi_arcache        (DEF_AXCACHE            ),
        .s_axi_arprot         (DEF_AXPROT             ),
        .s_axi_arqos          (DEF_AXQOS              ),
        .s_axi_arvalid        (core_arvalid[gs][gc]   ),
        .s_axi_arready        (core_arready[gs][gc]   ),
        .s_axi_rid            (core_rid[gs][gc]       ),
        .s_axi_rdata          (core_rdata[gs][gc]     ),
        .s_axi_rresp          (core_rresp[gs][gc]     ),
        .s_axi_rlast          (core_rlast[gs][gc]     ),
        .s_axi_rvalid         (core_rvalid[gs][gc]    ),
        .s_axi_rready         (core_rready[gs][gc]    ),

        .m_axi_awid           (hbm_awid[P]            ),
        .m_axi_awaddr         (hbm_awaddr[P]          ),
        .m_axi_awlen          (hbm_awlen[P]           ),
        .m_axi_awsize         (hbm_awsize[P]          ),
        .m_axi_awburst        (hbm_awburst[P]         ),
        .m_axi_awlock         (                       ),
        .m_axi_awcache        (                       ),
        .m_axi_awprot         (                       ),
        .m_axi_awqos          (                       ),
        .m_axi_awvalid        (hbm_awvalid[P]         ),
        .m_axi_awready        (hbm_awready[P]         ),
        // The HBM IP has no WID pin: its write interleave depth is 1, so
        // the wrapper does not take one and the plane's WID stops here.
        .m_axi_wid            (                       ),
        .m_axi_wdata          (hbm_wdata[P]           ),
        .m_axi_wstrb          (hbm_wstrb[P]           ),
        .m_axi_wlast          (hbm_wlast[P]           ),
        .m_axi_wvalid         (hbm_wvalid[P]          ),
        .m_axi_wready         (hbm_wready[P]          ),
        .m_axi_bid            (hbm_bid[P]             ),
        .m_axi_bresp          (hbm_bresp[P]           ),
        .m_axi_bvalid         (hbm_bvalid[P]          ),
        .m_axi_bready         (hbm_bready[P]          ),
        .m_axi_arid           (hbm_arid[P]            ),
        .m_axi_araddr         (hbm_araddr[P]          ),
        .m_axi_arlen          (hbm_arlen[P]           ),
        .m_axi_arsize         (hbm_arsize[P]          ),
        .m_axi_arburst        (hbm_arburst[P]         ),
        .m_axi_arlock         (                       ),
        .m_axi_arcache        (                       ),
        .m_axi_arprot         (                       ),
        .m_axi_arqos          (                       ),
        .m_axi_arvalid        (hbm_arvalid[P]         ),
        .m_axi_arready        (hbm_arready[P]         ),
        .m_axi_rid            (hbm_rid[P]             ),
        .m_axi_rdata          (hbm_rdata[P]           ),
        .m_axi_rresp          (hbm_rresp[P]           ),
        .m_axi_rlast          (hbm_rlast[P]           ),
        .m_axi_rvalid         (hbm_rvalid[P]          ),
        .m_axi_rready         (hbm_rready[P]          )
      );
    end
  end
  endgenerate

  // ---------------------------------------------------------------------
  // Shell signals with no consumer in this CL, sunk by name.
  // ---------------------------------------------------------------------
  logic unused_sink;
  assign unused_sink = ^{sh_cl_ctl0, sh_cl_ctl1, sh_cl_ctl2,
                         sh_cl_status_vdip, sh_cl_pwr_state,
                         sh_cl_glcount0, sh_cl_glcount1,
                         sh_cl_pcim_awready, sh_cl_pcim_wready,
                         sh_cl_pcim_bid, sh_cl_pcim_bresp, sh_cl_pcim_bvalid,
                         sh_cl_pcim_arready, sh_cl_pcim_rid, sh_cl_pcim_rdata,
                         sh_cl_pcim_rresp, sh_cl_pcim_rlast, sh_cl_pcim_ruser,
                         sh_cl_pcim_rvalid,
                         cfg_max_payload, cfg_max_read_req,
                         sh_cl_ddr_stat_addr, sh_cl_ddr_stat_wdata,
                         sh_cl_ddr_stat_wr, sh_cl_ddr_stat_rd,
                         sh_cl_ddr_stat_user,
                         sh_cl_apppf_irq_ack,
                         sh_cl_dma_pcis_awcache, sh_cl_dma_pcis_awlock,
                         sh_cl_dma_pcis_awprot, sh_cl_dma_pcis_awqos,
                         sh_cl_dma_pcis_awuser, sh_cl_dma_pcis_wid,
                         sh_cl_dma_pcis_wuser,
                         sh_cl_dma_pcis_arcache, sh_cl_dma_pcis_arlock,
                         sh_cl_dma_pcis_arprot, sh_cl_dma_pcis_arqos,
                         sh_cl_dma_pcis_aruser,
                         ocl_cl_awuser, ocl_cl_aruser,
                         ocl1_awaddr[31:12], ocl1_araddr[31:12],
                         sda_cl_awaddr, sda_cl_awvalid, sda_cl_wdata,
                         sda_cl_wstrb, sda_cl_wvalid, sda_cl_bready,
                         sda_cl_araddr, sda_cl_arvalid, sda_cl_rready,
                         drck, shift, tdi, update, sel, tms, tck, runtest,
                         reset, capture, bscanid_en,
                         rst_hbm_apb_n, hbm_stat_int,
                         hbm_stat_bus.ack, hbm_stat_bus.rdata,
                         PCIE_EP_PERSTN, PCIE_EP_REF_CLK_P, PCIE_EP_REF_CLK_N,
                         PCIE_EP_RXP, PCIE_EP_RXN,
                         PCIE_RP_REF_CLK_P, PCIE_RP_REF_CLK_N,
                         PCIE_RP_RXP, PCIE_RP_RXN};

  // dma_pcis carries no RUSER back to the shell.
  always_comb cl_sh_dma_pcis_ruser = 64'b0;

endmodule
