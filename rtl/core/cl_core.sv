// cl_core: the F2 custom-logic core, all of the CL but the shell and the HBM IP: soc_csr,
// load_router with load_bridge and host_data_bridge, hbm_port_mux, soc_top, and one
// avl_axi3_bridge per (SM, channel).
//
// Spec: §5.6.2 (AXI3 bridge, the shared host port), §6.1.1 (CSR map), §6.6 (reset sequence),
// §6.7 (host windows), §6.8 (the multi-SM machine).
// Sim: no counterpart as one unit; the hbm_f2 backend (sim/include/gpu_sim/timing/hbm_f2.h)
// mirrors the §5.6.2 path, and MultiSmMachine the machine and the DONE join.
//
// Ports:
//   clk, rst_n           the SM and shell domain and its power-on reset.
//   axi_clk, axi_rst_n   the HBM AXI domain.
//   hbm_ready            LEVEL in, synchronized to clk by the wrapper (HBM IP apb_complete).
//   ocl_*                AXI4-Lite slave into soc_csr.
//   ld_*                 the dma_pcis AXI4 slave, split by load_router on LD_WIN_BIT: the
//                        image-load window below it, the 16 GB HBM data window above it.
//   hbm_*                NUM_SMS x NUM_CHANNELS AXI3 masters (axi_clk); SM 0 channel 0's port is
//                        shared with the host data window through hbm_port_mux.
//
// Parameters: SLICE_REMAP = 1 is the F2 build (CH_SEL_LSB = 29); 0 is the local-harness build
// with CH_SEL_LSB lowered (avl_axi3_bridge's address extension).
//
// Invariants:
//   1. Wiring, reset distribution and elaboration guards only; contracts live in member modules.
//   2. soc_top runs on soc_csr's quiesce-gated soc_rst_n (§6.6); its pipes ride rst_n.
//   3. The bridges, soc_csr and the windows run on rst_n: a §6.6 reset must not cut AXI traffic.
//   4. rtl/cl/cl_gpu_soc/ adds only the shell, the HBM IP and its clock; this core is shared
//      by the Verilator and Vivado builds.
module cl_core #(
    parameter int unsigned NUM_SMS      = 2,
    parameter int unsigned NUM_CHANNELS = 4,
    parameter int unsigned CH_SEL_LSB   = 29,
    // The per-SM port link (soc_top's LINK_*): one value for every SM.
    parameter int unsigned LINK_STAGES     = 2,
    parameter int unsigned LINK_FIFO_DEPTH = 16,
    parameter int unsigned LINK_STOP_AT    = 10,
    parameter int unsigned AXI_ADDR_W   = 34,
    parameter int unsigned AXI_ID_W     = 6,
    parameter int unsigned SLICE_REMAP  = 1,
    parameter int unsigned LD_DATA_W    = 512,
    parameter int unsigned LD_ID_W      = 6,
    // The shell's dma_pcis address, and the bit that splits its two windows:
    // 0 = the image-load window, 1 = the 16 GB HBM data window.
    parameter int unsigned LD_ADDR_W    = 64,
    parameter int unsigned LD_WIN_BIT   = 36,
    // The host window's constant AXI ID on the shared port. Distinct from the
    // bridges' zero, so a port trace names its owner.
    parameter int unsigned HOST_AXI_ID  = 1,
    parameter int unsigned IMEM_WORDS   = 8192,
    parameter int unsigned NUM_WARPS    = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W       = issue_pkg::WARP_W,
    parameter int unsigned SETTLE_CYCLES = 64,
    parameter int unsigned RST_HOLD_CYCLES = 8
) (
    input  logic clk,        // the SM/shell domain (clk_main_a0)
    input  logic rst_n,      // power-on reset, SM domain
    input  logic axi_clk,    // the HBM AXI domain
    input  logic axi_rst_n,

    // The memory's initialization-done (STATUS.HBM_READY; required for CTRL.START, §6.1.1);
    // tie 1 where the memory needs no initialization. The core is not held in reset on it, so
    // the ocl face answers host reads throughout the init window.
    input  logic hbm_ready,

    // ---- ocl: AXI4-Lite -> soc_csr ----
    input  logic        ocl_awvalid,
    output logic        ocl_awready,
    input  logic [11:0] ocl_awaddr,
    input  logic        ocl_wvalid,
    output logic        ocl_wready,
    input  logic [31:0] ocl_wdata,
    input  logic [3:0]  ocl_wstrb,
    output logic        ocl_bvalid,
    input  logic        ocl_bready,
    output logic [1:0]  ocl_bresp,
    input  logic        ocl_arvalid,
    output logic        ocl_arready,
    input  logic [11:0] ocl_araddr,
    output logic        ocl_rvalid,
    input  logic        ocl_rready,
    output logic [31:0] ocl_rdata,
    output logic [1:0]  ocl_rresp,

    // ---- dma_pcis: AXI4 slave -> load_router -> {load_bridge, host_data_bridge} ----
    input  logic                    ld_awvalid,
    output logic                    ld_awready,
    input  logic [LD_ADDR_W-1:0]    ld_awaddr,
    input  logic [7:0]              ld_awlen,
    input  logic [2:0]              ld_awsize,
    input  logic [1:0]              ld_awburst,
    input  logic [LD_ID_W-1:0]      ld_awid,
    input  logic                    ld_wvalid,
    output logic                    ld_wready,
    input  logic [LD_DATA_W-1:0]    ld_wdata,
    input  logic [LD_DATA_W/8-1:0]  ld_wstrb,
    input  logic                    ld_wlast,
    output logic                    ld_bvalid,
    input  logic                    ld_bready,
    output logic [1:0]              ld_bresp,
    output logic [LD_ID_W-1:0]      ld_bid,
    input  logic                    ld_arvalid,
    output logic                    ld_arready,
    input  logic [LD_ADDR_W-1:0]    ld_araddr,
    input  logic [7:0]              ld_arlen,
    input  logic [2:0]              ld_arsize,
    input  logic [1:0]              ld_arburst,
    input  logic [LD_ID_W-1:0]      ld_arid,
    output logic                    ld_rvalid,
    input  logic                    ld_rready,
    output logic [LD_DATA_W-1:0]    ld_rdata,
    output logic [1:0]              ld_rresp,
    output logic                    ld_rlast,
    output logic [LD_ID_W-1:0]      ld_rid,

    // ---- HBM: NUM_SMS x NUM_CHANNELS AXI3 master planes (axi_clk domain) ----
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_arvalid,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_arready,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][AXI_ADDR_W-1:0]  hbm_araddr,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][3:0]             hbm_arlen,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][2:0]             hbm_arsize,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][1:0]             hbm_arburst,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][AXI_ID_W-1:0]    hbm_arid,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_rvalid,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_rready,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0] hbm_rdata,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][1:0]             hbm_rresp,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_rlast,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][AXI_ID_W-1:0]    hbm_rid,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_awvalid,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_awready,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][AXI_ADDR_W-1:0]  hbm_awaddr,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][3:0]             hbm_awlen,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][2:0]             hbm_awsize,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][1:0]             hbm_awburst,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][AXI_ID_W-1:0]    hbm_awid,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_wvalid,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_wready,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0] hbm_wdata,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_BE_W-1:0]   hbm_wstrb,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_wlast,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][AXI_ID_W-1:0]    hbm_wid,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_bvalid,
    output logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                  hbm_bready,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][1:0]             hbm_bresp,
    input  logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][AXI_ID_W-1:0]    hbm_bid
);

    // §5.6.2 slice-base width: the HBM address bits above one 512 MB slice.
    localparam int unsigned BASE_W = AXI_ADDR_W - 29;

    // Elaboration guards.
    localparam int BAD_REMAP  = ((SLICE_REMAP != 0) &&
                                 ((CH_SEL_LSB != 29) ||
                                  (CH_SEL_LSB + $clog2(NUM_CHANNELS) != 31))) ? 1 : 0;
    localparam int BAD_HOLD   = (RST_HOLD_CYCLES < LINK_STAGES + 2) ? 1 : 0;
    localparam int BAD_SETTLE = (SETTLE_CYCLES <= 2 * (LINK_STAGES + 1)) ? 1 : 0;
    localparam int BAD_BUS    = ((AXI_ADDR_W != bus_pkg::AXI3_ADDR_W) ||
                                 (AXI_ID_W != bus_pkg::AXI3_ID_W) ||
                                 (bus_pkg::AXI3_DATA_W != lsu_pkg::AVL_DATA_W) ||
                                 (bus_pkg::AXI3_STRB_W != lsu_pkg::AVL_BE_W)) ? 1 : 0;
    generate
    if (BAD_REMAP != 0) begin : g_remap_guard
        $error("cl_core: SLICE_REMAP needs the channel field at address bits [30:29]");
    end
    if (BAD_HOLD != 0) begin : g_hold_guard
        $error("cl_core: RST_HOLD_CYCLES must be at least LINK_STAGES + 2");
    end
    if (BAD_SETTLE != 0) begin : g_settle_guard
        $error("cl_core: SETTLE_CYCLES must exceed the launch round trip, 2 * (LINK_STAGES + 1)");
    end
    if (BAD_BUS != 0) begin : g_bus_guard
        $error("cl_core: the AXI3 port geometry must match bus_pkg");
    end
    endgenerate

    // ---- Control-plane wiring ----
    logic                     soc_rst_n;
    logic [NUM_SMS-1:0]       lch_valid;
    logic [31:0]              lch_pc;
    logic [NUM_WARPS-1:0]     lch_warps;
    logic                     pl_we;
    logic [dispatch_pkg::WARP_W-1:0] pl_warp;
    logic [dispatch_pkg::DEST_W-1:0] pl_reg;
    logic [dispatch_pkg::WORD_W-1:0] pl_data;
    logic                     zero_start;
    logic                     panic_issue_inhibit;
    logic                     fl_flush;
    logic                     cfg_allowed;
    logic                     host_allow;
    logic                     host_data_idle;
    logic                     host_port_idle;
    logic                     load_err_q;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][1:0][BASE_W-1:0] slice_base;

    logic                                   im_we;
    logic [$clog2(IMEM_WORDS)-1:0]          im_waddr;
    logic [31:0]                            im_wdata;
    logic                                   tl_wen;
    logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr;
    logic [31:0]                            tl_data;

    // Status planes soc_top → soc_csr.
    logic [NUM_SMS-1:0] all_inactive;
    logic [NUM_SMS-1:0] lsu_idle;
    logic [NUM_SMS-1:0] mem_transport_idle;
    logic [NUM_SMS-1:0] lsu_busy_q;
    logic [NUM_SMS-1:0] smem_store_quiescent_q;
    logic [NUM_SMS-1:0] copy_busy_q;
    logic [NUM_SMS-1:0] tensor_empty;
    logic [NUM_SMS-1:0] tmem_zero_busy_q;
    logic [NUM_SMS-1:0] any_outstanding_tensor;
    logic [NUM_SMS-1:0] any_outstanding_copy;
    logic [NUM_SMS-1:0] any_outstanding_lsu;
    logic [NUM_SMS-1:0] gbar_ready_q;
    logic [NUM_SMS-1:0] pf_valid_q;
    logic [NUM_SMS-1:0][issue_pkg::WARP_W-1:0] pf_warp_q;
    logic [NUM_SMS-1:0][3:0] pf_cause_q;
    logic [NUM_SMS-1:0] pn_valid;
    logic [NUM_SMS-1:0][dispatch_pkg::WARP_W-1:0] pn_warp;
    logic [NUM_SMS-1:0][31:0] pn_pc;
    logic [NUM_SMS-1:0][3:0] pn_cause;
    logic [NUM_SMS-1:0] dp_valid_q;
    logic [NUM_SMS-1:0] cmt_valid_q;
    logic [NUM_SMS-1:0] gwb_valid_q;
    logic [NUM_SMS-1:0] swb_valid_q;
    logic [NUM_SMS-1:0][dispatch_pkg::NUM_FIXED-1:0] fx_valid;
    logic [NUM_SMS-1:0] dv_valid_q;
    logic [NUM_SMS-1:0] dv_busy_q;
    logic [NUM_SMS-1:0][NUM_WARPS-1:0] hd_pop;

    // The per-SM channel planes between soc_top and the bridges.
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            ch_read;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            ch_write;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::ADDR_W-1:0]       ch_address;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::BURSTCOUNT_W-1:0] ch_burstcount;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0]   ch_writedata;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_BE_W-1:0]     ch_byteenable;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            ch_waitrequest;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            ch_readdatavalid;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0]   ch_readdata;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0]                            ch_wr_complete;

    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0] bridge_idle;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0] bridge_err_q;

    // The two dma_pcis window faces the router presents.
    logic                    img_awvalid;
    logic                    img_awready;
    logic [31:0]             img_awaddr;
    logic [7:0]              img_awlen;
    logic [2:0]              img_awsize;
    logic [1:0]              img_awburst;
    logic [LD_ID_W-1:0]      img_awid;
    logic                    img_wvalid;
    logic                    img_wready;
    logic [LD_DATA_W-1:0]    img_wdata;
    logic [LD_DATA_W/8-1:0]  img_wstrb;
    logic                    img_wlast;
    logic                    img_bvalid;
    logic                    img_bready;
    logic [1:0]              img_bresp;
    logic [LD_ID_W-1:0]      img_bid;
    logic                    img_arvalid;
    logic                    img_arready;
    logic [31:0]             img_araddr;
    logic [7:0]              img_arlen;
    logic [2:0]              img_arsize;
    logic [1:0]              img_arburst;
    logic [LD_ID_W-1:0]      img_arid;
    logic                    img_rvalid;
    logic                    img_rready;
    logic [LD_DATA_W-1:0]    img_rdata;
    logic [1:0]              img_rresp;
    logic                    img_rlast;
    logic [LD_ID_W-1:0]      img_rid;

    logic                    dat_awvalid;
    logic                    dat_awready;
    logic [LD_ADDR_W-1:0]    dat_awaddr;
    logic [7:0]              dat_awlen;
    logic [2:0]              dat_awsize;
    logic [1:0]              dat_awburst;
    logic [LD_ID_W-1:0]      dat_awid;
    logic                    dat_wvalid;
    logic                    dat_wready;
    logic [LD_DATA_W-1:0]    dat_wdata;
    logic [LD_DATA_W/8-1:0]  dat_wstrb;
    logic                    dat_wlast;
    logic                    dat_bvalid;
    logic                    dat_bready;
    logic [1:0]              dat_bresp;
    logic [LD_ID_W-1:0]      dat_bid;
    logic                    dat_arvalid;
    logic                    dat_arready;
    logic [LD_ADDR_W-1:0]    dat_araddr;
    logic [7:0]              dat_arlen;
    logic [2:0]              dat_arsize;
    logic [1:0]              dat_arburst;
    logic [LD_ID_W-1:0]      dat_arid;
    logic                    dat_rvalid;
    logic                    dat_rready;
    logic [LD_DATA_W-1:0]    dat_rdata;
    logic [1:0]              dat_rresp;
    logic                    dat_rlast;
    logic [LD_ID_W-1:0]      dat_rid;

    // The host window's AXI3 master face, into the shared port's mux.
    bus_pkg::axi3_req_t host_req;
    bus_pkg::axi3_rsp_t host_rsp;

    // ---- The control plane ----
    soc_csr #(
        .NUM_SMS       (NUM_SMS),
        .NUM_CHANNELS  (NUM_CHANNELS),
        .NUM_WARPS     (NUM_WARPS),
        .IMEM_WORDS    (IMEM_WORDS),
        .BASE_W        (BASE_W),
        .SETTLE_CYCLES (SETTLE_CYCLES),
        .RST_HOLD_CYCLES (RST_HOLD_CYCLES),
        // The round trip through soc_top's control pipes, plus the sweep's own
        // start latency (1) and margin.
        .ZERO_GUARD_CYCLES (2 * (LINK_STAGES + 1) + 4)
    ) u_csr (
        .clk                    (clk),
        .rst_n                  (rst_n),
        .s_awvalid              (ocl_awvalid),
        .s_awready              (ocl_awready),
        .s_awaddr               (ocl_awaddr),
        .s_wvalid               (ocl_wvalid),
        .s_wready               (ocl_wready),
        .s_wdata                (ocl_wdata),
        .s_wstrb                (ocl_wstrb),
        .s_bvalid               (ocl_bvalid),
        .s_bready               (ocl_bready),
        .s_bresp                (ocl_bresp),
        .s_arvalid              (ocl_arvalid),
        .s_arready              (ocl_arready),
        .s_araddr               (ocl_araddr),
        .s_rvalid               (ocl_rvalid),
        .s_rready               (ocl_rready),
        .s_rdata                (ocl_rdata),
        .s_rresp                (ocl_rresp),
        .hbm_ready              (hbm_ready),
        .soc_rst_n              (soc_rst_n),
        .lch_valid              (lch_valid),
        .lch_pc                 (lch_pc),
        .lch_warps              (lch_warps),
        .pl_we                  (pl_we),
        .pl_warp                (pl_warp),
        .pl_reg                 (pl_reg),
        .pl_data                (pl_data),
        .zero_start             (zero_start),
        .panic_issue_inhibit    (panic_issue_inhibit),
        .fl_flush               (fl_flush),
        .cfg_allowed            (cfg_allowed),
        .load_err_q             (load_err_q),
        .slice_base             (slice_base),
        .all_inactive           (all_inactive),
        .lsu_idle               (lsu_idle),
        .mem_transport_idle     (mem_transport_idle),
        .lsu_busy_q             (lsu_busy_q),
        .smem_store_quiescent_q (smem_store_quiescent_q),
        .copy_busy_q            (copy_busy_q),
        .tensor_empty           (tensor_empty),
        .tmem_zero_busy_q       (tmem_zero_busy_q),
        .any_outstanding_tensor (any_outstanding_tensor),
        .any_outstanding_copy   (any_outstanding_copy),
        .any_outstanding_lsu    (any_outstanding_lsu),
        .dp_valid_q             (dp_valid_q),
        .cmt_valid_q            (cmt_valid_q),
        .gwb_valid_q            (gwb_valid_q),
        .swb_valid_q            (swb_valid_q),
        .fx_valid               (fx_valid),
        .dv_valid_q             (dv_valid_q),
        .dv_busy_q              (dv_busy_q),
        .hd_pop                 (hd_pop),
        .gbar_ready_q           (gbar_ready_q),
        .bridge_idle            (bridge_idle),
        .bridge_err_q           (bridge_err_q),
        .host_data_idle         (host_data_idle),
        .host_allow             (host_allow),
        .pf_valid_q             (pf_valid_q),
        .pf_warp_q              (pf_warp_q),
        .pf_cause_q             (pf_cause_q),
        .pn_valid               (pn_valid),
        .pn_warp                (pn_warp),
        .pn_pc                  (pn_pc),
        .pn_cause               (pn_cause)
    );

    // The dma_pcis window split.
    load_router #(
        .DATA_W     (LD_DATA_W),
        .ID_W       (LD_ID_W),
        .ADDR_W     (LD_ADDR_W),
        .WIN_BIT    (LD_WIN_BIT),
        .IMG_ADDR_W (32),
        .DAT_ADDR_W (AXI_ADDR_W)
    ) u_ld_router (
        .clk         (clk),
        .rst_n       (rst_n),
        .s_awvalid   (ld_awvalid),
        .s_awready   (ld_awready),
        .s_awaddr    (ld_awaddr),
        .s_awlen     (ld_awlen),
        .s_awsize    (ld_awsize),
        .s_awburst   (ld_awburst),
        .s_awid      (ld_awid),
        .s_wvalid    (ld_wvalid),
        .s_wready    (ld_wready),
        .s_wdata     (ld_wdata),
        .s_wstrb     (ld_wstrb),
        .s_wlast     (ld_wlast),
        .s_bvalid    (ld_bvalid),
        .s_bready    (ld_bready),
        .s_bresp     (ld_bresp),
        .s_bid       (ld_bid),
        .s_arvalid   (ld_arvalid),
        .s_arready   (ld_arready),
        .s_araddr    (ld_araddr),
        .s_arlen     (ld_arlen),
        .s_arsize    (ld_arsize),
        .s_arburst   (ld_arburst),
        .s_arid      (ld_arid),
        .s_rvalid    (ld_rvalid),
        .s_rready    (ld_rready),
        .s_rdata     (ld_rdata),
        .s_rresp     (ld_rresp),
        .s_rlast     (ld_rlast),
        .s_rid       (ld_rid),
        .img_awvalid (img_awvalid),
        .img_awready (img_awready),
        .img_awaddr  (img_awaddr),
        .img_awlen   (img_awlen),
        .img_awsize  (img_awsize),
        .img_awburst (img_awburst),
        .img_awid    (img_awid),
        .img_wvalid  (img_wvalid),
        .img_wready  (img_wready),
        .img_wdata   (img_wdata),
        .img_wstrb   (img_wstrb),
        .img_wlast   (img_wlast),
        .img_bvalid  (img_bvalid),
        .img_bready  (img_bready),
        .img_bresp   (img_bresp),
        .img_bid     (img_bid),
        .img_arvalid (img_arvalid),
        .img_arready (img_arready),
        .img_araddr  (img_araddr),
        .img_arlen   (img_arlen),
        .img_arsize  (img_arsize),
        .img_arburst (img_arburst),
        .img_arid    (img_arid),
        .img_rvalid  (img_rvalid),
        .img_rready  (img_rready),
        .img_rdata   (img_rdata),
        .img_rresp   (img_rresp),
        .img_rlast   (img_rlast),
        .img_rid     (img_rid),
        .dat_awvalid (dat_awvalid),
        .dat_awready (dat_awready),
        .dat_awaddr  (dat_awaddr),
        .dat_awlen   (dat_awlen),
        .dat_awsize  (dat_awsize),
        .dat_awburst (dat_awburst),
        .dat_awid    (dat_awid),
        .dat_wvalid  (dat_wvalid),
        .dat_wready  (dat_wready),
        .dat_wdata   (dat_wdata),
        .dat_wstrb   (dat_wstrb),
        .dat_wlast   (dat_wlast),
        .dat_bvalid  (dat_bvalid),
        .dat_bready  (dat_bready),
        .dat_bresp   (dat_bresp),
        .dat_bid     (dat_bid),
        .dat_arvalid (dat_arvalid),
        .dat_arready (dat_arready),
        .dat_araddr  (dat_araddr),
        .dat_arlen   (dat_arlen),
        .dat_arsize  (dat_arsize),
        .dat_arburst (dat_arburst),
        .dat_arid    (dat_arid),
        .dat_rvalid  (dat_rvalid),
        .dat_rready  (dat_rready),
        .dat_rdata   (dat_rdata),
        .dat_rresp   (dat_rresp),
        .dat_rlast   (dat_rlast),
        .dat_rid     (dat_rid)
    );

    load_bridge #(
        .DATA_W     (LD_DATA_W),
        .ID_W       (LD_ID_W),
        .IMEM_WORDS (IMEM_WORDS)
    ) u_load (
        .clk        (clk),
        .rst_n      (rst_n),
        .s_awvalid  (img_awvalid),
        .s_awready  (img_awready),
        .s_awaddr   (img_awaddr),
        .s_awlen    (img_awlen),
        .s_awsize   (img_awsize),
        .s_awburst  (img_awburst),
        .s_awid     (img_awid),
        .s_wvalid   (img_wvalid),
        .s_wready   (img_wready),
        .s_wdata    (img_wdata),
        .s_wstrb    (img_wstrb),
        .s_wlast    (img_wlast),
        .s_bvalid   (img_bvalid),
        .s_bready   (img_bready),
        .s_bresp    (img_bresp),
        .s_bid      (img_bid),
        .s_arvalid  (img_arvalid),
        .s_arready  (img_arready),
        .s_araddr   (img_araddr),
        .s_arlen    (img_arlen),
        .s_arsize   (img_arsize),
        .s_arburst  (img_arburst),
        .s_arid     (img_arid),
        .s_rvalid   (img_rvalid),
        .s_rready   (img_rready),
        .s_rdata    (img_rdata),
        .s_rresp    (img_rresp),
        .s_rlast    (img_rlast),
        .s_rid      (img_rid),
        .im_we      (im_we),
        .im_waddr   (im_waddr),
        .im_wdata   (im_wdata),
        .tl_wen     (tl_wen),
        .tl_addr    (tl_addr),
        .tl_data    (tl_data),
        .wr_allowed (cfg_allowed),
        .load_err_q (load_err_q)
    );

    // The HBM data window: host bytes in and results out on raw AXI_ADDR_W-bit physical
    // addresses, sharing SM 0 channel 0's port below.
    host_data_bridge #(
        .DATA_W     (LD_DATA_W),
        .ID_W       (LD_ID_W),
        .ADDR_W     (LD_ADDR_W),
        .WIN_BIT    (LD_WIN_BIT),
        .AXI_ID     (HOST_AXI_ID)
    ) u_host_data (
        .clk         (clk),
        .rst_n       (rst_n),
        .axi_clk     (axi_clk),
        .axi_rst_n   (axi_rst_n),
        .s_awvalid   (dat_awvalid),
        .s_awready   (dat_awready),
        .s_awaddr    (dat_awaddr),
        .s_awlen     (dat_awlen),
        .s_awsize    (dat_awsize),
        .s_awburst   (dat_awburst),
        .s_awid      (dat_awid),
        .s_wvalid    (dat_wvalid),
        .s_wready    (dat_wready),
        .s_wdata     (dat_wdata),
        .s_wstrb     (dat_wstrb),
        .s_wlast     (dat_wlast),
        .s_bvalid    (dat_bvalid),
        .s_bready    (dat_bready),
        .s_bresp     (dat_bresp),
        .s_bid       (dat_bid),
        .s_arvalid   (dat_arvalid),
        .s_arready   (dat_arready),
        .s_araddr    (dat_araddr),
        .s_arlen     (dat_arlen),
        .s_arsize    (dat_arsize),
        .s_arburst   (dat_arburst),
        .s_arid      (dat_arid),
        .s_rvalid    (dat_rvalid),
        .s_rready    (dat_rready),
        .s_rdata     (dat_rdata),
        .s_rresp     (dat_rresp),
        .s_rlast     (dat_rlast),
        .s_rid       (dat_rid),
        .host_allow  (host_allow),
        .idle        (host_data_idle),
        .port_idle   (host_port_idle),
        .axi_req     (host_req),
        .axi_rsp     (host_rsp)
    );

    // ---- The machine, on soc_csr's quiesce-gated reset ----
    soc_top #(
        .NUM_SMS      (NUM_SMS),
        .NUM_CHANNELS    (NUM_CHANNELS),
        .CH_SEL_LSB      (CH_SEL_LSB),
        .LINK_STAGES     (LINK_STAGES),
        .LINK_FIFO_DEPTH (LINK_FIFO_DEPTH),
        .LINK_STOP_AT    (LINK_STOP_AT),
        .NUM_WARPS       (NUM_WARPS),
        .WARP_W          (WARP_W),
        .IMEM_WORDS      (IMEM_WORDS)
    ) u_soc (
        .clk                    (clk),
        .rst_n                  (soc_rst_n),
        // The seam pipes ride the CL's own reset: they carry soc_rst_n to
        // each SM and must not be reset by what they carry.
        .ctl_rst_n              (rst_n),
        .lch_valid              (lch_valid),
        .lch_pc                 (lch_pc),
        .lch_warps              (lch_warps),
        .im_we                  (im_we),
        .im_waddr               (im_waddr),
        .im_wdata               (im_wdata),
        .pl_we                  (pl_we),
        .pl_warp                (pl_warp),
        .pl_reg                 (pl_reg),
        .pl_data                (pl_data),
        .tl_wen                 (tl_wen),
        .tl_addr                (tl_addr),
        .tl_data                (tl_data),
        .zero_start             (zero_start),
        .panic_issue_inhibit    (panic_issue_inhibit),
        .fl_flush               (fl_flush),
        .avl_read               (ch_read),
        .avl_write              (ch_write),
        .avl_address            (ch_address),
        .avl_burstcount         (ch_burstcount),
        .avl_writedata          (ch_writedata),
        .avl_byteenable         (ch_byteenable),
        .avl_waitrequest        (ch_waitrequest),
        .avl_readdatavalid      (ch_readdatavalid),
        .avl_readdata           (ch_readdata),
        .avl_wr_complete        (ch_wr_complete),
        .all_inactive           (all_inactive),
        .lsu_idle               (lsu_idle),
        .mem_transport_idle     (mem_transport_idle),
        .lsu_busy_q             (lsu_busy_q),
        .smem_store_quiescent_q (smem_store_quiescent_q),
        .copy_busy_q            (copy_busy_q),
        .tensor_empty           (tensor_empty),
        .tmem_zero_busy_q       (tmem_zero_busy_q),
        .any_outstanding_tensor (any_outstanding_tensor),
        .any_outstanding_copy   (any_outstanding_copy),
        .any_outstanding_lsu    (any_outstanding_lsu),
        .gbar_ready_q           (gbar_ready_q),
        .pf_valid_q             (pf_valid_q),
        .pf_warp_q              (pf_warp_q),
        .pf_cause_q             (pf_cause_q),
        .pn_valid               (pn_valid),
        .pn_warp                (pn_warp),
        .pn_pc                  (pn_pc),
        .pn_cause               (pn_cause),
        .dp_valid_q             (dp_valid_q),
        .cmt_valid_q            (cmt_valid_q),
        .gwb_valid_q            (gwb_valid_q),
        .swb_valid_q            (swb_valid_q),
        .fx_valid               (fx_valid),
        .dv_valid_q             (dv_valid_q),
        .dv_busy_q              (dv_busy_q),
        .hd_pop                 (hd_pop),
        // PINCONNECTEMPTY waiver: no consumer here; the harness reads the CSR's join.
        /* verilator lint_off PINCONNECTEMPTY */
        .active_q               (),
        .gwb_accept             (),
        .swb_take               (),
        .fx_take                (),
        .dv_take                (),
        .rdr_valid              (),
        .rdr_alu_valid          (),
        .rdr_walk_valid         (),
        .wb_stall_q             ()
        /* verilator lint_on PINCONNECTEMPTY */
    );

    // ---- The bridges: one per (SM, channel) ----
    // SM 0 channel 0 shares its port with the host data window through hbm_port_mux.
    genvar gs;
    genvar gc;
    generate
    for (gs = 0; gs < NUM_SMS; gs++) begin : g_sm
        for (gc = 0; gc < NUM_CHANNELS; gc++) begin : g_ch
            bus_pkg::axi3_req_t br_req;
            bus_pkg::axi3_rsp_t br_rsp;
            bus_pkg::axi3_req_t port_req;
            bus_pkg::axi3_rsp_t port_rsp;

            avl_axi3_bridge #(
                .SLICE_REMAP (SLICE_REMAP)
            ) u_bridge (
                .clk               (clk),
                .rst_n             (rst_n),
                .axi_clk           (axi_clk),
                .axi_rst_n         (axi_rst_n),
                .avl_read          (ch_read[gs][gc]),
                .avl_write         (ch_write[gs][gc]),
                .avl_address       (ch_address[gs][gc]),
                .avl_burstcount    (ch_burstcount[gs][gc]),
                .avl_writedata     (ch_writedata[gs][gc]),
                .avl_byteenable    (ch_byteenable[gs][gc]),
                .avl_waitrequest   (ch_waitrequest[gs][gc]),
                .avl_readdatavalid (ch_readdatavalid[gs][gc]),
                .avl_readdata      (ch_readdata[gs][gc]),
                .wr_complete       (ch_wr_complete[gs][gc]),
                .idle              (bridge_idle[gs][gc]),
                .axi_err_q         (bridge_err_q[gs][gc]),
                .slice_base        (slice_base[gs][gc]),
                .axi_req           (br_req),
                .axi_rsp           (br_rsp)
            );

            if ((gs == 0) && (gc == 0)) begin : g_host_shared
                hbm_port_mux u_mux (
                    .axi_clk        (axi_clk),
                    .axi_rst_n      (axi_rst_n),
                    .bridge_idle    (bridge_idle[gs][gc]),
                    .host_port_idle (host_port_idle),
                    .b_req          (br_req),
                    .b_rsp          (br_rsp),
                    .h_req          (host_req),
                    .h_rsp          (host_rsp),
                    .m_req          (port_req),
                    .m_rsp          (port_rsp)
                );
            end else begin : g_direct
                assign port_req = br_req;
                assign br_rsp   = port_rsp;
            end

            // The port's bundle onto the flat planes.
            assign hbm_arvalid[gs][gc] = port_req.ar_valid;
            assign hbm_araddr[gs][gc]  = port_req.ar.addr;
            assign hbm_arlen[gs][gc]   = port_req.ar.len;
            assign hbm_arsize[gs][gc]  = port_req.ar.size;
            assign hbm_arburst[gs][gc] = port_req.ar.burst;
            assign hbm_arid[gs][gc]    = port_req.ar.id;
            assign hbm_awvalid[gs][gc] = port_req.aw_valid;
            assign hbm_awaddr[gs][gc]  = port_req.aw.addr;
            assign hbm_awlen[gs][gc]   = port_req.aw.len;
            assign hbm_awsize[gs][gc]  = port_req.aw.size;
            assign hbm_awburst[gs][gc] = port_req.aw.burst;
            assign hbm_awid[gs][gc]    = port_req.aw.id;
            assign hbm_wvalid[gs][gc]  = port_req.w_valid;
            assign hbm_wdata[gs][gc]   = port_req.w.data;
            assign hbm_wstrb[gs][gc]   = port_req.w.strb;
            assign hbm_wlast[gs][gc]   = port_req.w.last;
            assign hbm_wid[gs][gc]     = port_req.w.id;
            assign hbm_rready[gs][gc]  = port_req.r_ready;
            assign hbm_bready[gs][gc]  = port_req.b_ready;
            assign port_rsp.ar_ready = hbm_arready[gs][gc];
            assign port_rsp.aw_ready = hbm_awready[gs][gc];
            assign port_rsp.w_ready  = hbm_wready[gs][gc];
            assign port_rsp.r_valid  = hbm_rvalid[gs][gc];
            assign port_rsp.r.data   = hbm_rdata[gs][gc];
            assign port_rsp.r.resp   = hbm_rresp[gs][gc];
            assign port_rsp.r.last   = hbm_rlast[gs][gc];
            assign port_rsp.r.id     = hbm_rid[gs][gc];
            assign port_rsp.b_valid  = hbm_bvalid[gs][gc];
            assign port_rsp.b.resp   = hbm_bresp[gs][gc];
            assign port_rsp.b.id     = hbm_bid[gs][gc];
        end
    end
    endgenerate

endmodule
