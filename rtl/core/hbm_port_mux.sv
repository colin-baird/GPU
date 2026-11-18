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
//   b_req/b_rsp (avl_axi3_bridge), h_req/h_rsp (host_data_bridge): AXI3 slave faces; the
//     non-owner's valids are masked toward the port and its readies and response valids held
//     low. m_req/m_rsp: AXI3 master face to the port; payloads fan out to both slaves.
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
module hbm_port_mux (
    input  logic                axi_clk,
    input  logic                axi_rst_n,

    input  logic                bridge_idle,
    input  logic                host_port_idle,

    // Slave face B: SM 0 channel 0's avl_axi3_bridge.
    input  bus_pkg::axi3_req_t  b_req,
    output bus_pkg::axi3_rsp_t  b_rsp,

    // Slave face H: the host_data_bridge.
    input  bus_pkg::axi3_req_t  h_req,
    output bus_pkg::axi3_rsp_t  h_rsp,

    // Master face: the shared HBM pseudo-channel port.
    output bus_pkg::axi3_req_t  m_req,
    input  bus_pkg::axi3_rsp_t  m_rsp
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
    assign bridge_quiet = bridge_idle_ff && !b_req.ar_valid && !b_req.aw_valid &&
                          !b_req.w_valid;
    assign host_quiet   = host_idle_ff && !h_req.ar_valid && !h_req.aw_valid &&
                          !h_req.w_valid;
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

    // Command, write-data and response-ready steering.
    assign m_req = owner_q ? h_req : b_req;

    // Response steering: only the owner sees a ready or a valid, and the
    // non-owner has nothing outstanding (invariant 1).
    always_comb begin
        b_rsp          = m_rsp;
        b_rsp.ar_ready = !owner_q && m_rsp.ar_ready;
        b_rsp.aw_ready = !owner_q && m_rsp.aw_ready;
        b_rsp.w_ready  = !owner_q && m_rsp.w_ready;
        b_rsp.r_valid  = !owner_q && m_rsp.r_valid;
        b_rsp.b_valid  = !owner_q && m_rsp.b_valid;
        h_rsp          = m_rsp;
        h_rsp.ar_ready =  owner_q && m_rsp.ar_ready;
        h_rsp.aw_ready =  owner_q && m_rsp.aw_ready;
        h_rsp.w_ready  =  owner_q && m_rsp.w_ready;
        h_rsp.r_valid  =  owner_q && m_rsp.r_valid;
        h_rsp.b_valid  =  owner_q && m_rsp.b_valid;
    end

endmodule
