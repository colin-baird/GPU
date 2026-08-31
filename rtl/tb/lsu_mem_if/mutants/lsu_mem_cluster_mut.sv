// lsu_mem_cluster_mut — the TB-only composition node the transport's mutation
// gate uses as its DUT: the real `mem_bus_wrapper` with the MUTANT transport
// (tb/lsu_mem_if/mutants/lsu_mem_if_mut.sv) under it.
//
// The directed suite's DUT is the composition, because the transport's client
// face is only meaningful against a real bus — so a mutation gate on the
// transport needs a composition node too. This copy exists for that and for
// nothing else: outside the one `MUT_TRANSPORT` selector it is
// rtl/core/lsu_mem_cluster.sv CHARACTER FOR CHARACTER, which
// rtl/tb/mutant_drift_guard.py checks (the selector collapses to its `else`
// arm, which is the real instantiation).
//
// Every mutant build defines MUT_TRANSPORT — including the baseline, whose
// mutant transport carries no mutation define and is therefore behaviorally the
// unit.

module lsu_mem_cluster_mut (
    input  logic                            clk,
    input  logic                            rst_n,

    // ---- SM client face (see lsu_mem_if) -----------------------------
    input  logic                            rd_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]      rd_req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]    rd_req_id_q,
    output logic                            rd_slot_staged,

    input  logic                            wr_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]      wr_req_addr_q,
    input  logic [lsu_pkg::LINE_W-1:0]      wr_req_data_q,
    input  logic [lsu_pkg::LINE_BYTES-1:0]  wr_req_be_q,
    output logic                            wr_req_stall,

    output logic                            rd_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]    rd_resp_id_q,
    output logic [lsu_pkg::ADDR_W-1:0]      rd_resp_addr_q,
    input  logic                            rd_resp_pop,

    output logic                            fill_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]    fill_beat_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] fill_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  fill_beat_data_q,

    // ---- Avalon-MM master (see mem_bus_wrapper) ----------------------
    output logic                            avl_read,
    output logic                            avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]      avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]    avl_byteenable,
    input  logic                            avl_waitrequest,
    input  logic                            avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  avl_readdata,

    // ---- Status out (see lsu_mem_if) ---------------------------------
    // COMBINATIONAL: no external-memory transaction is held in the transport.
    output logic                            transport_idle
);

    // The internal boundary: REGISTERED forward request (one write BEAT at a
    // time), COMBINATIONAL backward stall and beat acceptance, REGISTERED
    // forward read returns (one read BEAT at a time, guaranteed-accept).
    // Nothing on this boundary is a whole line in either direction.
    logic                          req_valid_q;
    logic                          req_write_q;
    logic [lsu_pkg::ADDR_W-1:0]    req_addr_q;
    logic [lsu_pkg::MEM_ID_W-1:0]  req_id_q;
    logic [lsu_pkg::AVL_DATA_W-1:0] req_wdata_q;
    logic [lsu_pkg::AVL_BE_W-1:0]  req_wbe_q;
    logic                          req_stall;
    logic                          wr_beat_taken;

    logic                          resp_beat_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]  resp_id_q;
    logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] resp_beat_idx_q;
    logic [lsu_pkg::AVL_DATA_W-1:0] resp_data_q;

`ifdef MUT_TRANSPORT
    lsu_mem_if_mut u_mem_if (
`else
    lsu_mem_if u_mem_if (
`endif
        .clk               (clk),
        .rst_n             (rst_n),
        .rd_req_valid_q    (rd_req_valid_q),
        .rd_req_addr_q     (rd_req_addr_q),
        .rd_req_id_q       (rd_req_id_q),
        .rd_slot_staged    (rd_slot_staged),
        .wr_req_valid_q    (wr_req_valid_q),
        .wr_req_addr_q     (wr_req_addr_q),
        .wr_req_data_q     (wr_req_data_q),
        .wr_req_be_q       (wr_req_be_q),
        .wr_req_stall      (wr_req_stall),
        .rd_resp_valid_q   (rd_resp_valid_q),
        .rd_resp_id_q      (rd_resp_id_q),
        .rd_resp_addr_q    (rd_resp_addr_q),
        .rd_resp_pop       (rd_resp_pop),
        .fill_beat_valid_q (fill_beat_valid_q),
        .fill_beat_id_q    (fill_beat_id_q),
        .fill_beat_idx_q   (fill_beat_idx_q),
        .fill_beat_data_q  (fill_beat_data_q),
        .req_valid_q       (req_valid_q),
        .req_write_q       (req_write_q),
        .req_addr_q        (req_addr_q),
        .req_id_q          (req_id_q),
        .req_wdata_q       (req_wdata_q),
        .req_wbe_q         (req_wbe_q),
        .req_stall         (req_stall),
        .wr_beat_taken     (wr_beat_taken),
        .resp_beat_valid_q (resp_beat_valid_q),
        .resp_id_q         (resp_id_q),
        .resp_beat_idx_q   (resp_beat_idx_q),
        .resp_data_q       (resp_data_q),
        .transport_idle    (transport_idle)
    );

    mem_bus_wrapper u_bus (
        .clk               (clk),
        .rst_n             (rst_n),
        .req_valid_q       (req_valid_q),
        .req_write_q       (req_write_q),
        .req_addr_q        (req_addr_q),
        .req_id_q          (req_id_q),
        .req_wdata_q       (req_wdata_q),
        .req_wbe_q         (req_wbe_q),
        .req_stall         (req_stall),
        .wr_beat_taken     (wr_beat_taken),
        .resp_beat_valid_q (resp_beat_valid_q),
        .resp_id_q         (resp_id_q),
        .resp_beat_idx_q   (resp_beat_idx_q),
        .resp_data_q       (resp_data_q),
        .avl_read          (avl_read),
        .avl_write         (avl_write),
        .avl_address       (avl_address),
        .avl_burstcount    (avl_burstcount),
        .avl_writedata     (avl_writedata),
        .avl_byteenable    (avl_byteenable),
        .avl_waitrequest   (avl_waitrequest),
        .avl_readdatavalid (avl_readdatavalid),
        .avl_readdata      (avl_readdata)
    );

endmodule
