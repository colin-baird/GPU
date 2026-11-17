// hbm_port_mux — the 2:1 AXI3 owner mux that lets the host data window share SM 0 channel 0's
// HBM pseudo-channel port, in that port's axi_clk domain.
//
// Spec: §5.6.2 (the shared port, ownership at idle, the drain-driven grant), §6.7 (the
// admission gate), §6.6 (the reset quiesce).
// No sim counterpart; the cl_core TB exercises it.
//
// Ports:
//   bridge_idle, host_port_idle: REGISTERED levels from the clk domain, crossed here through
//     sync_2ff. host_port_idle is host_data_bridge's port_idle (no admitted command in
//     flight), not its idle, so an SLVERR discard never takes the port.
//   b_* (avl_axi3_bridge), h_* (host_data_bridge): AXI3 slave faces; the non-owner's valids
//     are masked toward the port and its readies and response valids held low.
//   m_*: AXI3 master face to the port; payloads fan out to both slaves.
//
// Invariants:
//   1. owner_q moves only when the current owner's crossed idle is high and it presents no
//      AR, AW or W valid, so the two masters' IDs are never in flight together.
//   2. The grant ignores machine state: the host takes the port whenever it has an admitted
//      command pending and the bridge is quiet, and keeps it until its own work drains, so
//      every admitted operation completes and the §6.6 quiesce can finish.
//   3. Handover assumes a master's crossed idle falls before a command it has just accepted
//      can reach its AXI face through the command crossing. fifo_async latency is not a
//      contract point, so this is a clk:axi_clk ratio assumption; unchecked.
module hbm_port_mux #(
    parameter int unsigned AXI_ADDR_W = 34,
    parameter int unsigned AXI_ID_W   = 6
) (
    input  logic                            axi_clk,
    input  logic                            axi_rst_n,

    // Ownership observables: asynchronous REGISTERED levels from the clk domain.
    input  logic                            bridge_idle,
    input  logic                            host_port_idle,

    // Slave face B: SM 0 channel 0's avl_axi3_bridge.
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

    // Slave face H: the host_data_bridge.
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

    // Master face: the shared HBM pseudo-channel port.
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

    // The crossed observables.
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

    // The owner register.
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
            // Held until the host's admitted work drains (invariant 2).
            if (host_quiet) owner_q <= 1'b0;
        end else begin
            if (host_req && bridge_quiet) owner_q <= 1'b1;
        end
    end

    // Command and write-data steering.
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

    // Response steering: only the owner sees a valid, and the non-owner has
    // nothing outstanding (invariant 1).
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
