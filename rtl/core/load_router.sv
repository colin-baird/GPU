// load_router — the dma_pcis window demux: steers the shell's AXI4 face to the image-load
// window (addr[WIN_BIT] = 0, load_bridge) or the HBM data window (addr[WIN_BIT] = 1,
// host_data_bridge).
//
// Spec: §6.7 (the two dma_pcis windows).
// No sim counterpart (the runner loads images and stages data by direct call); the cl_core
// TB exercises it.
//
// Ports:
//   s_*: AXI4 slave, the shell's dma_pcis face.
//   img_*: master to load_bridge; carries addr[IMG_ADDR_W-1:0], window-local.
//   dat_*: master to host_data_bridge; carries the whole address, which that bridge screens
//     against its window and does not pass through the §5.6.2 slice map.
//   Command and data payloads fan out to both windows; only the routed window sees valid.
//
// Invariants:
//   1. Steering only: nothing is decoded, checked or answered here.
//   2. One transaction in flight across the whole face: a new command waits until the
//      previous B or last R beat has handshaken, and writes and reads never overlap.
//   3. A command is captured in LR_IDLE and presented only from the next cycle, so the route
//      is stable before any downstream valid and a downstream valid never drops before
//      its handshake.
module load_router #(
    parameter int unsigned DATA_W     = 512,  // the dma_pcis data width
    parameter int unsigned ID_W       = 6,
    parameter int unsigned ADDR_W     = 64,   // the shell's dma_pcis address
    parameter int unsigned WIN_BIT    = 36,   // 0 = image window, 1 = data
    parameter int unsigned IMG_ADDR_W = 32,   // load_bridge's window-local map
    parameter int unsigned DAT_ADDR_W = 34    // the 16 GB HBM data window
) (
    input  logic                   clk,
    input  logic                   rst_n,

    // AXI4 slave: the shell's dma_pcis face.
    input  logic                   s_awvalid,
    output logic                   s_awready,
    input  logic [ADDR_W-1:0]      s_awaddr,
    input  logic [7:0]             s_awlen,
    input  logic [2:0]             s_awsize,
    input  logic [1:0]             s_awburst,
    input  logic [ID_W-1:0]        s_awid,

    input  logic                   s_wvalid,
    output logic                   s_wready,
    input  logic [DATA_W-1:0]      s_wdata,
    input  logic [DATA_W/8-1:0]    s_wstrb,
    input  logic                   s_wlast,

    output logic                   s_bvalid,
    input  logic                   s_bready,
    output logic [1:0]             s_bresp,
    output logic [ID_W-1:0]        s_bid,

    input  logic                   s_arvalid,
    output logic                   s_arready,
    input  logic [ADDR_W-1:0]      s_araddr,
    input  logic [7:0]             s_arlen,
    input  logic [2:0]             s_arsize,
    input  logic [1:0]             s_arburst,
    input  logic [ID_W-1:0]        s_arid,

    output logic                   s_rvalid,
    input  logic                   s_rready,
    output logic [DATA_W-1:0]      s_rdata,
    output logic [1:0]             s_rresp,
    output logic                   s_rlast,
    output logic [ID_W-1:0]        s_rid,

    // Master face 0: the image-load window (load_bridge).
    output logic                   img_awvalid,
    input  logic                   img_awready,
    output logic [IMG_ADDR_W-1:0]  img_awaddr,
    output logic [7:0]             img_awlen,
    output logic [2:0]             img_awsize,
    output logic [1:0]             img_awburst,
    output logic [ID_W-1:0]        img_awid,
    output logic                   img_wvalid,
    input  logic                   img_wready,
    output logic [DATA_W-1:0]      img_wdata,
    output logic [DATA_W/8-1:0]    img_wstrb,
    output logic                   img_wlast,
    input  logic                   img_bvalid,
    output logic                   img_bready,
    input  logic [1:0]             img_bresp,
    input  logic [ID_W-1:0]        img_bid,
    output logic                   img_arvalid,
    input  logic                   img_arready,
    output logic [IMG_ADDR_W-1:0]  img_araddr,
    output logic [7:0]             img_arlen,
    output logic [2:0]             img_arsize,
    output logic [1:0]             img_arburst,
    output logic [ID_W-1:0]        img_arid,
    input  logic                   img_rvalid,
    output logic                   img_rready,
    input  logic [DATA_W-1:0]      img_rdata,
    input  logic [1:0]             img_rresp,
    input  logic                   img_rlast,
    input  logic [ID_W-1:0]        img_rid,

    // Master face 1: the HBM data window (host_data_bridge).
    output logic                   dat_awvalid,
    input  logic                   dat_awready,
    output logic [ADDR_W-1:0]      dat_awaddr,
    output logic [7:0]             dat_awlen,
    output logic [2:0]             dat_awsize,
    output logic [1:0]             dat_awburst,
    output logic [ID_W-1:0]        dat_awid,
    output logic                   dat_wvalid,
    input  logic                   dat_wready,
    output logic [DATA_W-1:0]      dat_wdata,
    output logic [DATA_W/8-1:0]    dat_wstrb,
    output logic                   dat_wlast,
    input  logic                   dat_bvalid,
    output logic                   dat_bready,
    input  logic [1:0]             dat_bresp,
    input  logic [ID_W-1:0]        dat_bid,
    output logic                   dat_arvalid,
    input  logic                   dat_arready,
    output logic [ADDR_W-1:0]      dat_araddr,
    output logic [7:0]             dat_arlen,
    output logic [2:0]             dat_arsize,
    output logic [1:0]             dat_arburst,
    output logic [ID_W-1:0]        dat_arid,
    input  logic                   dat_rvalid,
    output logic                   dat_rready,
    input  logic [DATA_W-1:0]      dat_rdata,
    input  logic [1:0]             dat_rresp,
    input  logic                   dat_rlast,
    input  logic [ID_W-1:0]        dat_rid
);

    localparam int BAD_WIN = ((WIN_BIT >= ADDR_W) || (WIN_BIT < IMG_ADDR_W) ||
                              (WIN_BIT < DAT_ADDR_W)) ? 1 : 0;
    generate
    if (BAD_WIN != 0) begin : g_win_guard
        $error("load_router: WIN_BIT must sit above both window maps");
    end
    endgenerate

    // The route: state and destination window.
    typedef enum logic [2:0] {
        LR_IDLE,   // nothing routed; commands are captured, not yet presented
        LR_AW,     // the write command is presented at its window
        LR_WR,     // W beats and B belong to dst_q
        LR_AR,     // the read command is presented at its window
        LR_RD      // R beats belong to dst_q
    } lr_state_e;

    lr_state_e state_q;
    logic      dst_q;   // 0 = image window, 1 = data window

    logic idle;
    assign idle = (state_q == LR_IDLE);

    // A write wins a same-cycle tie with a read.
    logic take_aw;
    logic take_ar;
    assign take_aw = idle && s_awvalid;
    assign take_ar = idle && !s_awvalid && s_arvalid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q <= LR_IDLE;
            dst_q   <= 1'b0;
        end else begin
            case (state_q)
                LR_IDLE: begin
                    if (take_aw) begin
                        state_q <= LR_AW;
                        dst_q   <= s_awaddr[WIN_BIT];
                    end else if (take_ar) begin
                        state_q <= LR_AR;
                        dst_q   <= s_araddr[WIN_BIT];
                    end
                end
                LR_AW: if (s_awvalid && s_awready) state_q <= LR_WR;
                LR_WR: if (s_bvalid && s_bready)   state_q <= LR_IDLE;
                LR_AR: if (s_arvalid && s_arready) state_q <= LR_RD;
                LR_RD: if (s_rvalid && s_rready && s_rlast) state_q <= LR_IDLE;
                default: state_q <= LR_IDLE;
            endcase
        end
    end

    // Command faces.
    assign img_awaddr  = s_awaddr[IMG_ADDR_W-1:0];
    assign img_awlen   = s_awlen;
    assign img_awsize  = s_awsize;
    assign img_awburst = s_awburst;
    assign img_awid    = s_awid;
    assign dat_awaddr  = s_awaddr;
    assign dat_awlen   = s_awlen;
    assign dat_awsize  = s_awsize;
    assign dat_awburst = s_awburst;
    assign dat_awid    = s_awid;

    assign img_araddr  = s_araddr[IMG_ADDR_W-1:0];
    assign img_arlen   = s_arlen;
    assign img_arsize  = s_arsize;
    assign img_arburst = s_arburst;
    assign img_arid    = s_arid;
    assign dat_araddr  = s_araddr;
    assign dat_arlen   = s_arlen;
    assign dat_arsize  = s_arsize;
    assign dat_arburst = s_arburst;
    assign dat_arid    = s_arid;

    assign img_awvalid = (state_q == LR_AW) && !dst_q && s_awvalid;
    assign dat_awvalid = (state_q == LR_AW) &&  dst_q && s_awvalid;
    assign s_awready   = (state_q == LR_AW) &&
                         (dst_q ? dat_awready : img_awready);

    assign img_arvalid = (state_q == LR_AR) && !dst_q && s_arvalid;
    assign dat_arvalid = (state_q == LR_AR) &&  dst_q && s_arvalid;
    assign s_arready   = (state_q == LR_AR) &&
                         (dst_q ? dat_arready : img_arready);

    // Write data and response.
    assign img_wdata = s_wdata;
    assign img_wstrb = s_wstrb;
    assign img_wlast = s_wlast;
    assign dat_wdata = s_wdata;
    assign dat_wstrb = s_wstrb;
    assign dat_wlast = s_wlast;

    assign img_wvalid = (state_q == LR_WR) && !dst_q && s_wvalid;
    assign dat_wvalid = (state_q == LR_WR) &&  dst_q && s_wvalid;
    assign s_wready   = (state_q == LR_WR) &&
                        (dst_q ? dat_wready : img_wready);

    assign img_bready = (state_q == LR_WR) && !dst_q && s_bready;
    assign dat_bready = (state_q == LR_WR) &&  dst_q && s_bready;
    assign s_bvalid   = (state_q == LR_WR) &&
                        (dst_q ? dat_bvalid : img_bvalid);
    assign s_bresp    = dst_q ? dat_bresp : img_bresp;
    assign s_bid      = dst_q ? dat_bid   : img_bid;

    // Read data.
    assign img_rready = (state_q == LR_RD) && !dst_q && s_rready;
    assign dat_rready = (state_q == LR_RD) &&  dst_q && s_rready;
    assign s_rvalid   = (state_q == LR_RD) &&
                        (dst_q ? dat_rvalid : img_rvalid);
    assign s_rdata    = dst_q ? dat_rdata : img_rdata;
    assign s_rresp    = dst_q ? dat_rresp : img_rresp;
    assign s_rlast    = dst_q ? dat_rlast : img_rlast;
    assign s_rid      = dst_q ? dat_rid   : img_rid;

endmodule
