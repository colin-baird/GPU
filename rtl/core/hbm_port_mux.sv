// hbm_port_mux — the 2:1 AXI3 owner mux on one HBM pseudo-channel port
// (spec §5.6.2, §6.7 at soc scope). All 32 ports of the deployment target are
// consumed by 8 SMs × 4 channels, so the host's data window SHARES one of
// them: this node sits between {SM 0 channel 0's `avl_axi3_bridge`, the
// `host_data_bridge`} and the port plane, in the port's own clock domain.
// Sharing costs nothing — the hardened crossbar gives one port global reach
// over all 16 GB, and PCIe is an order slower than one port's bandwidth.
//
// OWNERSHIP CHANGES ONLY AT IDLE, which is what preserves the port's whole
// ordering story. Each master drives ONE constant AXI ID, so the AXI same-ID
// rules are what make returns in-order — and that argument only survives a
// shared port if the two IDs are never in flight together. The owner register
// therefore moves only when the CURRENT owner is idle: nothing outstanding by
// its own accounting AND nothing presented on its command faces this cycle.
//
// The two `idle` exports are SM/shell-domain levels, crossed here through
// `sync_2ff` (single-bit levels, its legal input class). A crossed idle is up
// to two fast edges stale, which is conservative in the direction that
// matters — a master's idle FALLS in the slow domain the cycle it accepts a
// command, while that command needs a full async-FIFO crossing before it can
// appear on the AXI face, so the mux always sees the owner go busy before it
// sees any traffic. The same-cycle face-quiet term closes the window from the
// other side, so the handover never has to rest on that latency argument
// alone.
//
// THE GRANT RULE IS DRAIN-DRIVEN, NOT POLICY-DRIVEN. Spec §6.7's "exclusive
// access before launch" is enforced one node upstream, at ADMISSION: the
// `host_data_bridge` refuses (SLVERR-discards) any command presented while
// `soc_csr`'s `host_allow` is low, so a command can only be PENDING here if
// it was admitted while the machine was not running. The grant itself is
// therefore unconditional on machine state — the host acquires the port
// whenever it has an admitted command pending and the bridge is idle. Gating
// the grant on the allow level as well would be redundant with admission and
// would create a wedge: a command admitted at DONE whose `CTRL.RESET` lands
// inside the grant's synchronizer latency would sit ungranted forever, while
// the §6.6 quiesce waited on the host window's drain — an unrecoverable
// RESET_TIMEOUT. Drain-driven granting means every admitted operation
// eventually completes (an AXI operation in flight on real HBM cannot be
// abandoned), the quiesce can always finish, and a `CTRL.START` racing an
// admitted operation merely stalls SM 0 channel 0 for that operation's
// length — the bridge's commands sit in its crossings and `avl_waitrequest`
// rises into the splitter, with no special handling here.
//
// NO SIM COUNTERPART. Reference = this contract, exercised by the cl_core TB,
// whose slave model on this one port is the only one allowed to see two IDs
// (one at a time, at zero outstanding).
module hbm_port_mux #(
    parameter int unsigned AXI_ADDR_W = 34,
    parameter int unsigned AXI_ID_W   = 6
) (
    input  logic                            axi_clk,
    input  logic                            axi_rst_n,

    // Ownership observables in (async: SM/shell-domain REGISTERED levels,
    // synchronized below). `host_port_idle` is the window's PORT-WORK level
    // (no ADMITTED command in flight), deliberately not its full drain
    // export: a refused command's SLVERR discard drops the drain level while
    // presenting nothing at the AXI face, and a grant keyed on it would hand
    // the port to a master with nothing to send (host_data_bridge's port
    // comment).
    input  logic                            bridge_idle,
    input  logic                            host_port_idle,

    // =====================================================================
    // Slave face B: SM 0 channel 0's avl_axi3_bridge
    // =====================================================================
    input  logic                            b_arvalid,
    output logic                            b_arready,
    input  logic [AXI_ADDR_W-1:0]           b_araddr,
    input  logic [3:0]                      b_arlen,
    input  logic [2:0]                      b_arsize,
    input  logic [1:0]                      b_arburst,
    input  logic [AXI_ID_W-1:0]             b_arid,
    output logic                            b_rvalid,
    input  logic                            b_rready,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  b_rdata,
    output logic [1:0]                      b_rresp,
    output logic                            b_rlast,
    output logic [AXI_ID_W-1:0]             b_rid,
    input  logic                            b_awvalid,
    output logic                            b_awready,
    input  logic [AXI_ADDR_W-1:0]           b_awaddr,
    input  logic [3:0]                      b_awlen,
    input  logic [2:0]                      b_awsize,
    input  logic [1:0]                      b_awburst,
    input  logic [AXI_ID_W-1:0]             b_awid,
    input  logic                            b_wvalid,
    output logic                            b_wready,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  b_wdata,
    input  logic [lsu_pkg::AVL_BE_W-1:0]    b_wstrb,
    input  logic                            b_wlast,
    input  logic [AXI_ID_W-1:0]             b_wid,
    output logic                            b_bvalid,
    input  logic                            b_bready,
    output logic [1:0]                      b_bresp,
    output logic [AXI_ID_W-1:0]             b_bid,

    // =====================================================================
    // Slave face H: the host_data_bridge
    // =====================================================================
    input  logic                            h_arvalid,
    output logic                            h_arready,
    input  logic [AXI_ADDR_W-1:0]           h_araddr,
    input  logic [3:0]                      h_arlen,
    input  logic [2:0]                      h_arsize,
    input  logic [1:0]                      h_arburst,
    input  logic [AXI_ID_W-1:0]             h_arid,
    output logic                            h_rvalid,
    input  logic                            h_rready,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  h_rdata,
    output logic [1:0]                      h_rresp,
    output logic                            h_rlast,
    output logic [AXI_ID_W-1:0]             h_rid,
    input  logic                            h_awvalid,
    output logic                            h_awready,
    input  logic [AXI_ADDR_W-1:0]           h_awaddr,
    input  logic [3:0]                      h_awlen,
    input  logic [2:0]                      h_awsize,
    input  logic [1:0]                      h_awburst,
    input  logic [AXI_ID_W-1:0]             h_awid,
    input  logic                            h_wvalid,
    output logic                            h_wready,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  h_wdata,
    input  logic [lsu_pkg::AVL_BE_W-1:0]    h_wstrb,
    input  logic                            h_wlast,
    input  logic [AXI_ID_W-1:0]             h_wid,
    output logic                            h_bvalid,
    input  logic                            h_bready,
    output logic [1:0]                      h_bresp,
    output logic [AXI_ID_W-1:0]             h_bid,

    // =====================================================================
    // Master face: the shared HBM pseudo-channel port
    // =====================================================================
    output logic                            m_arvalid,
    input  logic                            m_arready,
    output logic [AXI_ADDR_W-1:0]           m_araddr,
    output logic [3:0]                      m_arlen,
    output logic [2:0]                      m_arsize,
    output logic [1:0]                      m_arburst,
    output logic [AXI_ID_W-1:0]             m_arid,
    input  logic                            m_rvalid,
    output logic                            m_rready,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  m_rdata,
    input  logic [1:0]                      m_rresp,
    input  logic                            m_rlast,
    input  logic [AXI_ID_W-1:0]             m_rid,
    output logic                            m_awvalid,
    input  logic                            m_awready,
    output logic [AXI_ADDR_W-1:0]           m_awaddr,
    output logic [3:0]                      m_awlen,
    output logic [2:0]                      m_awsize,
    output logic [1:0]                      m_awburst,
    output logic [AXI_ID_W-1:0]             m_awid,
    output logic                            m_wvalid,
    input  logic                            m_wready,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  m_wdata,
    output logic [lsu_pkg::AVL_BE_W-1:0]    m_wstrb,
    output logic                            m_wlast,
    output logic [AXI_ID_W-1:0]             m_wid,
    input  logic                            m_bvalid,
    output logic                            m_bready,
    input  logic [1:0]                      m_bresp,
    input  logic [AXI_ID_W-1:0]             m_bid
);

    // ---------------------------------------------------------------------
    // The crossed observables
    // ---------------------------------------------------------------------
    logic bridge_idle_ff;
    logic host_idle_ff;

    sync_2ff #(.WIDTH (1)) u_bridge_idle_cross (
        .clk   (axi_clk),
        .rst_n (axi_rst_n),
        .d     (bridge_idle),
        .q2_q  (bridge_idle_ff)
    );

    sync_2ff #(.WIDTH (1)) u_host_idle_cross (
        .clk   (axi_clk),
        .rst_n (axi_rst_n),
        .d     (host_port_idle),
        .q2_q  (host_idle_ff)
    );

    // ---------------------------------------------------------------------
    // The owner register
    // ---------------------------------------------------------------------
    logic owner_q;   // 0 = the SM bridge (the default owner), 1 = the host

    logic bridge_quiet;
    logic host_quiet;
    logic host_req;
    assign bridge_quiet = bridge_idle_ff && !b_arvalid && !b_awvalid &&
                          !b_wvalid;
    assign host_quiet   = host_idle_ff && !h_arvalid && !h_awvalid &&
                          !h_wvalid;
    assign host_req     = !host_idle_ff;

    always_ff @(posedge axi_clk) begin
        if (!axi_rst_n) begin
            owner_q <= 1'b0;
        end else if (owner_q) begin
            // The grant is held until the host's admitted operation completes
            // (the header: drain-driven, so the §6.6 quiesce can always
            // finish).
            if (host_quiet) owner_q <= 1'b0;
        end else begin
            if (host_req && bridge_quiet) owner_q <= 1'b1;
        end
    end

    // ---------------------------------------------------------------------
    // Command and write-data steering
    // ---------------------------------------------------------------------
    assign m_arvalid = owner_q ? h_arvalid : b_arvalid;
    assign m_araddr  = owner_q ? h_araddr  : b_araddr;
    assign m_arlen   = owner_q ? h_arlen   : b_arlen;
    assign m_arsize  = owner_q ? h_arsize  : b_arsize;
    assign m_arburst = owner_q ? h_arburst : b_arburst;
    assign m_arid    = owner_q ? h_arid    : b_arid;
    assign b_arready = !owner_q && m_arready;
    assign h_arready =  owner_q && m_arready;

    assign m_awvalid = owner_q ? h_awvalid : b_awvalid;
    assign m_awaddr  = owner_q ? h_awaddr  : b_awaddr;
    assign m_awlen   = owner_q ? h_awlen   : b_awlen;
    assign m_awsize  = owner_q ? h_awsize  : b_awsize;
    assign m_awburst = owner_q ? h_awburst : b_awburst;
    assign m_awid    = owner_q ? h_awid    : b_awid;
    assign b_awready = !owner_q && m_awready;
    assign h_awready =  owner_q && m_awready;

    assign m_wvalid = owner_q ? h_wvalid : b_wvalid;
    assign m_wdata  = owner_q ? h_wdata  : b_wdata;
    assign m_wstrb  = owner_q ? h_wstrb  : b_wstrb;
    assign m_wlast  = owner_q ? h_wlast  : b_wlast;
    assign m_wid    = owner_q ? h_wid    : b_wid;
    assign b_wready = !owner_q && m_wready;
    assign h_wready =  owner_q && m_wready;

    // ---------------------------------------------------------------------
    // Response steering. The payload fans out to both faces; only the owner
    // sees a valid, and the non-owner has nothing outstanding by the grant
    // rule, so no response can reach the wrong master.
    // ---------------------------------------------------------------------
    assign b_rdata = m_rdata;
    assign b_rresp = m_rresp;
    assign b_rlast = m_rlast;
    assign b_rid   = m_rid;
    assign h_rdata = m_rdata;
    assign h_rresp = m_rresp;
    assign h_rlast = m_rlast;
    assign h_rid   = m_rid;
    assign b_rvalid = !owner_q && m_rvalid;
    assign h_rvalid =  owner_q && m_rvalid;
    assign m_rready = owner_q ? h_rready : b_rready;

    assign b_bresp = m_bresp;
    assign b_bid   = m_bid;
    assign h_bresp = m_bresp;
    assign h_bid   = m_bid;
    assign b_bvalid = !owner_q && m_bvalid;
    assign h_bvalid =  owner_q && m_bvalid;
    assign m_bready = owner_q ? h_bready : b_bready;

endmodule
