// cl_core — the F2 custom-logic core (the bring-up plan's Track D1, minus
// the vendor shell): `soc_csr` (the ocl AXI4-Lite control plane),
// `load_bridge` (the dma_pcis image-load window), `soc_top` (the multi-SM
// machine, spec §6.8), and one `avl_axi3_bridge` per (SM, channel) —
// NUM_SMS × NUM_CHANNELS AXI3 master planes toward the HBM pseudo-channel
// ports (spec §5.6.2).
//
// This node is everything of the CL that is OURS: on the deployment target
// a thin `cl_*` wrapper adds the shell interfaces, the HBM IP + 450 MHz
// MMCM, the dma_pcis address decode (HBM data window vs this load window)
// and the host-HBM port mux — all vendor-IP-and-wiring, deliberately
// outside this tree so the Verilator build and the Vivado build share one
// synthesizable core. Locally the cl_core TB drives the two host faces with
// AXI master models and serves the AXI3 planes from one shared store — the
// same launch surface the fpga runner will drive, which is the point of
// composing it here.
//
// WIRING ONLY. Every contract lives in a member: the launch/reset/join
// FSMs in `soc_csr`, the unpack cadence in `load_bridge`, the ordering
// contract in `avl_axi3_bridge`, the machine in `soc_top`. The one piece
// of logic here is reset distribution: `soc_top` runs on `soc_csr`'s
// quiesce-gated `soc_rst_n` (§6.6), while the bridges and the CSR/load
// blocks run on the power-on `rst_n` — a §6.6 reset must NOT reset a
// bridge, whose in-flight AXI traffic is the very thing the quiesce waits
// out (§5.6.2 A-I7).
module cl_core #(
    parameter int unsigned NUM_SMS      = 2,
    parameter int unsigned NUM_CHANNELS = 4,
    parameter int unsigned CH_SEL_LSB   = 29,
    parameter int unsigned AXI_ADDR_W   = 34,
    parameter int unsigned AXI_ID_W     = 6,
    parameter int unsigned SLICE_REMAP  = 1,
    parameter int unsigned LD_DATA_W    = 512,
    parameter int unsigned LD_ID_W      = 6,
    parameter int unsigned IMEM_WORDS   = 2048,
    parameter int unsigned NUM_WARPS    = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W       = issue_pkg::WARP_W,
    parameter int unsigned SETTLE_CYCLES = 64
) (
    input  logic clk,        // the SM/shell domain (clk_main_a0)
    input  logic rst_n,      // power-on reset, SM domain
    input  logic axi_clk,    // the HBM AXI domain
    input  logic axi_rst_n,

    // =====================================================================
    // ocl: AXI4-Lite → soc_csr
    // =====================================================================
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

    // =====================================================================
    // dma_pcis load window: AXI4 write slave → load_bridge
    // =====================================================================
    input  logic                    ld_awvalid,
    output logic                    ld_awready,
    input  logic [31:0]             ld_awaddr,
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
    input  logic [31:0]             ld_araddr,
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

    // =====================================================================
    // HBM: NUM_SMS × NUM_CHANNELS AXI3 master planes (axi_clk domain)
    // =====================================================================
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

    localparam int unsigned BASE_W = AXI_ADDR_W - 29;

    // ---------------------------------------------------------------------
    // Control-plane wiring
    // ---------------------------------------------------------------------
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
    logic                     load_err_q;
    logic [NUM_SMS-1:0][NUM_CHANNELS-1:0][1:0][BASE_W-1:0] slice_base;

    logic                                   im_we;
    logic [$clog2(IMEM_WORDS)-1:0]          im_waddr;
    logic [31:0]                            im_wdata;
    logic                                   tl_wen;
    logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr;
    logic [31:0]                            tl_data;

    // Status planes soc_top → soc_csr.
    logic [NUM_SMS-1:0][NUM_WARPS-1:0] active_q;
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
    logic [NUM_SMS-1:0] gwb_accept;
    logic [NUM_SMS-1:0] swb_valid_q;
    logic [NUM_SMS-1:0] swb_take;
    logic [NUM_SMS-1:0][dispatch_pkg::NUM_FIXED-1:0] fx_valid;
    logic [NUM_SMS-1:0][dispatch_pkg::NUM_FIXED-1:0] fx_take;
    logic [NUM_SMS-1:0] dv_valid_q;
    logic [NUM_SMS-1:0] dv_busy_q;
    logic [NUM_SMS-1:0] dv_take;
    logic [NUM_SMS-1:0][NUM_WARPS-1:0] hd_pop;
    logic [NUM_SMS-1:0] rdr_valid;
    logic [NUM_SMS-1:0] rdr_alu_valid;
    logic [NUM_SMS-1:0] rdr_walk_valid;
    logic [NUM_SMS-1:0] wb_stall_q;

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

    // ---------------------------------------------------------------------
    // The control plane
    // ---------------------------------------------------------------------
    soc_csr #(
        .NUM_SMS       (NUM_SMS),
        .NUM_CHANNELS  (NUM_CHANNELS),
        .NUM_WARPS     (NUM_WARPS),
        .IMEM_WORDS    (IMEM_WORDS),
        .BASE_W        (BASE_W),
        .SETTLE_CYCLES (SETTLE_CYCLES)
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
        .pf_valid_q             (pf_valid_q),
        .pf_warp_q              (pf_warp_q),
        .pf_cause_q             (pf_cause_q),
        .pn_valid               (pn_valid),
        .pn_warp                (pn_warp),
        .pn_pc                  (pn_pc),
        .pn_cause               (pn_cause)
    );

    load_bridge #(
        .DATA_W     (LD_DATA_W),
        .ID_W       (LD_ID_W),
        .IMEM_WORDS (IMEM_WORDS)
    ) u_load (
        .clk        (clk),
        .rst_n      (rst_n),
        .s_awvalid  (ld_awvalid),
        .s_awready  (ld_awready),
        .s_awaddr   (ld_awaddr),
        .s_awlen    (ld_awlen),
        .s_awsize   (ld_awsize),
        .s_awburst  (ld_awburst),
        .s_awid     (ld_awid),
        .s_wvalid   (ld_wvalid),
        .s_wready   (ld_wready),
        .s_wdata    (ld_wdata),
        .s_wstrb    (ld_wstrb),
        .s_wlast    (ld_wlast),
        .s_bvalid   (ld_bvalid),
        .s_bready   (ld_bready),
        .s_bresp    (ld_bresp),
        .s_bid      (ld_bid),
        .s_arvalid  (ld_arvalid),
        .s_arready  (ld_arready),
        .s_araddr   (ld_araddr),
        .s_arlen    (ld_arlen),
        .s_arsize   (ld_arsize),
        .s_arburst  (ld_arburst),
        .s_arid     (ld_arid),
        .s_rvalid   (ld_rvalid),
        .s_rready   (ld_rready),
        .s_rdata    (ld_rdata),
        .s_rresp    (ld_rresp),
        .s_rlast    (ld_rlast),
        .s_rid      (ld_rid),
        .im_we      (im_we),
        .im_waddr   (im_waddr),
        .im_wdata   (im_wdata),
        .tl_wen     (tl_wen),
        .tl_addr    (tl_addr),
        .tl_data    (tl_data),
        .wr_allowed (cfg_allowed),
        .load_err_q (load_err_q)
    );

    // ---------------------------------------------------------------------
    // The machine (on the CSR's quiesce-gated reset)
    // ---------------------------------------------------------------------
    soc_top #(
        .NUM_SMS      (NUM_SMS),
        .NUM_CHANNELS (NUM_CHANNELS),
        .CH_SEL_LSB   (CH_SEL_LSB),
        .NUM_WARPS    (NUM_WARPS),
        .WARP_W       (WARP_W),
        .IMEM_WORDS   (IMEM_WORDS)
    ) u_soc (
        .clk                    (clk),
        .rst_n                  (soc_rst_n),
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
        .active_q               (active_q),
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
        .gwb_accept             (gwb_accept),
        .swb_valid_q            (swb_valid_q),
        .swb_take               (swb_take),
        .fx_valid               (fx_valid),
        .fx_take                (fx_take),
        .dv_valid_q             (dv_valid_q),
        .dv_busy_q              (dv_busy_q),
        .dv_take                (dv_take),
        .hd_pop                 (hd_pop),
        .rdr_valid              (rdr_valid),
        .rdr_alu_valid          (rdr_alu_valid),
        .rdr_walk_valid         (rdr_walk_valid),
        .wb_stall_q             (wb_stall_q)
    );

    // ---------------------------------------------------------------------
    // The bridges: one per (SM, channel)
    // ---------------------------------------------------------------------
    genvar gs;
    genvar gc;
    generate
    for (gs = 0; gs < NUM_SMS; gs++) begin : g_sm
        for (gc = 0; gc < NUM_CHANNELS; gc++) begin : g_ch
            avl_axi3_bridge #(
                .AXI_ADDR_W  (AXI_ADDR_W),
                .AXI_ID_W    (AXI_ID_W),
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
                .axi_arvalid       (hbm_arvalid[gs][gc]),
                .axi_arready       (hbm_arready[gs][gc]),
                .axi_araddr        (hbm_araddr[gs][gc]),
                .axi_arlen         (hbm_arlen[gs][gc]),
                .axi_arsize        (hbm_arsize[gs][gc]),
                .axi_arburst       (hbm_arburst[gs][gc]),
                .axi_arid          (hbm_arid[gs][gc]),
                .axi_rvalid        (hbm_rvalid[gs][gc]),
                .axi_rready        (hbm_rready[gs][gc]),
                .axi_rdata         (hbm_rdata[gs][gc]),
                .axi_rresp         (hbm_rresp[gs][gc]),
                .axi_rlast         (hbm_rlast[gs][gc]),
                .axi_rid           (hbm_rid[gs][gc]),
                .axi_awvalid       (hbm_awvalid[gs][gc]),
                .axi_awready       (hbm_awready[gs][gc]),
                .axi_awaddr        (hbm_awaddr[gs][gc]),
                .axi_awlen         (hbm_awlen[gs][gc]),
                .axi_awsize        (hbm_awsize[gs][gc]),
                .axi_awburst       (hbm_awburst[gs][gc]),
                .axi_awid          (hbm_awid[gs][gc]),
                .axi_wvalid        (hbm_wvalid[gs][gc]),
                .axi_wready        (hbm_wready[gs][gc]),
                .axi_wdata         (hbm_wdata[gs][gc]),
                .axi_wstrb         (hbm_wstrb[gs][gc]),
                .axi_wlast         (hbm_wlast[gs][gc]),
                .axi_wid           (hbm_wid[gs][gc]),
                .axi_bvalid        (hbm_bvalid[gs][gc]),
                .axi_bready        (hbm_bready[gs][gc]),
                .axi_bresp         (hbm_bresp[gs][gc]),
                .axi_bid           (hbm_bid[gs][gc])
            );
        end
    end
    endgenerate

    // Observability planes with no consumer at this node (the harness reads
    // the CSR's join instead), sunk by name.
    logic unused_sink;
    assign unused_sink = ^{active_q, gwb_accept, swb_take, fx_take, dv_take,
                           rdr_valid, rdr_alu_valid, rdr_walk_valid,
                           wb_stall_q};

endmodule
