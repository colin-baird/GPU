// lsu_mem_cluster — the composition of the SM-side external-memory transport
// (`lsu_mem_if`) and the Avalon-MM protocol wrapper (`mem_bus_wrapper`): the
// whole path from the L1 / copy-engine client face (spec §5.3.3, §5.3.4, §5.6)
// to the Cyclone V f2h_sdram port (§5.6.1), with nothing between them.
//
// The node contains NO LOGIC — it is wires only. Its reasons to exist are the
// two the tensor cluster nodes have:
//
//   1. It is the DUT for the composed testbench: the transport's client face is
//      only meaningful against a real bus, and the wrapper's SM face is only
//      meaningful against a real client.
//   2. It is the fit-probe unit (P17). Neither half is worth a standalone fit —
//      the wrapper is a 3-state FSM plus a 12x4 FIFO, the transport is queues
//      and a mux — but the composition carries the structures that can actually
//      cost something: the 4 x 1,152-bit write queue holding the masked store
//      records, its line-address match bank (the read-ordering screen), and the
//      beat-granular write datapath crossing between the two halves.
//
// The client face is `lsu_mem_if`'s verbatim; the bus face is
// `mem_bus_wrapper`'s verbatim. Both are documented in their own headers and
// not restated here.
module lsu_mem_cluster (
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

    lsu_mem_if u_mem_if (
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
