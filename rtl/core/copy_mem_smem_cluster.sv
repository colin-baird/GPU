// copy_mem_smem_cluster — the copy path as one hierarchy node: `copy_engine` wired to the
// transport it reads through (`lsu_cluster`, as its second read client) and the scratchpad it
// writes (`smem_unit` at ENG_WRITE_CLIENT = 1). Wires only; also the composed-testbench DUT
// (rtl/tb/copy_mem_smem_cluster/).
//
// Spec: §2.7 / §4.6.2 (copy engine), §5.3.4 (second read client), §5.7 (engine write edge),
//   §4.7 (freeze exemption).
// No sim counterpart: a composition node; its members mirror `CopyEngine`, the LSU / L1 path
//   and `SharedMemoryUnit`.
//
// Closed edges (between members, not exported):
//   Transport client (§5.3.4, timing_discipline.md row 24): engine `mem_rd_req_*_q` ->
//     `copy_rd_req_*_q` (REGISTERED, full id); `copy_rd_slot_staged` -> `mem_rd_slot_staged`
//     (COMBINATIONAL, the yield); `copy_resp_valid_q` / `_id_q` -> `mem_resp_*`
//     (REGISTERED show-ahead) with `mem_resp_pop` back (COMBINATIONAL); `copy_fill_beat_*_q`
//     -> `fill_beat_*_q` (REGISTERED broadcast).
//   Scratchpad write port (§5.7, row 25): `eng_cl_*` (COMBINATIONAL client records),
//     `eng_owned_q` (REGISTERED, the requester's grant), `eng_acquire` (COMBINATIONAL),
//     `eng_wr_port_busy_q` (REGISTERED, read before acquiring).
//
// Exported port groups, each its member's ports unchanged:
//   cp_*     `copy_engine`'s accept, occupancy, completion, drain and freeze ports.
//   op_*, s_*, avl_*, wbr_*, st_*, eret_*, gxd_*, flash_inv, mem_rd_slot_staged
//            `lsu_cluster`'s ports apart from its copy face.
//   sm_*     `smem_unit`'s SIMT push, writeback, streamer, completion and quiescence ports.
//   obs_*    zero-logic taps of the closed edges; no consumer in the design.
//
// Invariants:
//   1. Nothing here selects, registers or gates a signal; the read-slot mux is in
//      `l1_cluster`.
//   2. `copy_rd_slot_staged` is the cache's staging decision this cycle, so the engine never
//      presents on the cache's cycle and `l1_cluster`'s cache-priority mux never drops a
//      request; the sim's `next_read_request_staged()` peek carries the same information.
//   3. `cp_stall` reaches only the engine: `smem_unit` is exempt from the freeze (§4.7) and
//      `lsu_cluster` has no freeze port.
//   4. The engine drives `eng_cl_en` only under its committed grant and `eng_acquire` only
//      against an idle write port; its own gating discharges both obligations.
// Input contracts, inherited and unguarded: `cp_acc_valid_q` never while `cp_fifo_full_q`,
//   with a descriptor legal by §2.7.2 (`copy_engine`); no `sm_fifo_push` while
//   `sm_fifo_full_q`, no `sm_wb_take` while `!sm_wb_valid_q`, and a non-zero
//   `sm_fifo_entry.active_mask`; `lsu_cluster`'s `op_*_q` presentation rules; the
//   streamer's `sm_strm_acquire` / `sm_strm_rd_en` obligations to `smem_unit`.
module copy_mem_smem_cluster #(
    // Copy-engine command-FIFO depth (spec §4.6.2's copy_fifo_depth).
    parameter int unsigned COPY_FIFO_DEPTH = 16,
    // Lanes per warp (spec WARP_SIZE) and the two beat widths (§5.1 / §5.3).
    parameter int unsigned LANES           = 32,
    parameter int unsigned AGEN_BEAT_LANES = 8,
    parameter int unsigned BEAT_LANES      = 8,
    // Direct-mapped sets and the line geometry (§5.3).
    parameter int unsigned LINES           = 256,
    parameter int unsigned LINE_WORDS      = 32,
    parameter int unsigned WORD_W          = 32,
    parameter int unsigned NUM_MSHRS       = lsu_pkg::NUM_MSHRS,
    // §5.1's decoupling-FIFO depth.
    parameter int unsigned FIFO_ENTRIES    = 4,
    // Resident warps (§5.2.1) and the gather buffers each of them owns.
    parameter int unsigned NUM_WARPS       = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W          = lsu_pkg::WARP_W,
    parameter int unsigned ENTRIES         = 4,
    parameter int unsigned DEST_W          = 5,
    parameter int unsigned CLIENT_TAG_W    = 16,
    // Derived record widths on the exported shared-memory push face, as
    // `lsu_cluster` declares them (the port list needs them).
    parameter int unsigned BEAT_REC_W      = 2 * AGEN_BEAT_LANES * WORD_W,
    parameter int unsigned META_W          = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ---- §4.9.1 L1 flash invalidate in (REGISTERED forward, one cycle) ----
    // The grid barrier's release event, forwarded to the L1 tag array's
    // valid vector (§5.3's RTL note).
    input  logic                                            flash_inv,

    // =====================================================================
    // Copy engine edges (`copy_engine`'s ports, unchanged)
    // =====================================================================

    // REGISTERED backward: the writeback arbiter's stall, high = frozen.
    // Reaches the engine only (header invariant 3).
    input  logic                             cp_stall,

    // Descriptor accept in (REGISTERED forward from `copy_dispatch`).
    // Illegal while `cp_fifo_full_q`.
    input  logic                             cp_acc_valid_q,
    input  logic [lsu_pkg::WARP_W-1:0]       cp_acc_warp_q,
    input  logic [31:0]                      cp_acc_g_q,
    input  logic [31:0]                      cp_acc_d_q,
    input  logic [31:0]                      cp_acc_s_q,
    input  logic [15:0]                      cp_acc_l_q,
    input  logic [11:0]                      cp_acc_r_q,
    input  logic [3:0]                       cp_acc_mode_q,

    // Command-queue occupancy out (REGISTERED forward: the scheduler's §4.3
    // copy-FIFO gate). `cp_fifo_pushes_q` WRAPS.
    output logic                             cp_fifo_full_q,
    output logic [$clog2(COPY_FIFO_DEPTH+1)-1:0] cp_fifo_size_q,
    output logic [$clog2(COPY_FIFO_DEPTH+1):0]   cp_fifo_pushes_q,

    // Completion out (REGISTERED forward, one pulse per retired descriptor, in
    // FIFO arrival order — spec §4.6.2's RTL obligation).
    output logic                             cp_comp_valid_q,
    output logic [lsu_pkg::WARP_W-1:0]       cp_comp_warp_q,

    // The §4.6.2 / §6.5 drain predicate out.
    output logic                             cp_busy_q,

    // =====================================================================
    // LSU edges (`lsu_cluster`'s ports, unchanged apart from the copy face,
    // which is closed inside this node)
    // =====================================================================

    // Dispatch / operand-collect face in (REGISTERED forward).
    input  logic                             op_valid_q,
    input  logic [WARP_W-1:0]                op_warp_q,
    input  logic [DEST_W-1:0]                op_dest_q,
    input  logic                             op_is_store_q,
    input  logic                             op_is_shared_q,
    input  logic [1:0]                       op_size_q,
    input  logic                             op_signed_q,
    input  logic [LANES-1:0]                 op_mask_q,
    input  logic [WORD_W-1:0]                op_imm_q,
    input  logic [LANES*WORD_W-1:0]          op_base_q,
    input  logic [LANES*WORD_W-1:0]          op_stdata_q,
    output logic                             lsu_busy_q,

    // §2.4's shared-memory push face out (REGISTERED forward,
    // guaranteed-accept) with its occupancy back, both to `smem_front`.
    output logic                             s_beat_push_q,
    output logic [BEAT_REC_W-1:0]            s_beat_data_q,
    output logic                             s_meta_push_q,
    output logic [META_W-1:0]                s_meta_data_q,
    input  logic                             s_entry_free_q,

    // Avalon-MM master (§5.6.1).
    output logic                             avl_read,
    output logic                             avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]       avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]     avl_byteenable,
    input  logic                             avl_waitrequest,
    input  logic                             avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   avl_readdata,

    // Writeback request out (REGISTERED forward, HELD until `wbr_accept`).
    output logic                             wbr_valid_q,
    output logic [WARP_W-1:0]                wbr_warp_q,
    output logic [DEST_W-1:0]                wbr_dest_q,
    output logic [LANES-1:0]                 wbr_mask_q,
    output logic [LANES*WORD_W-1:0]          wbr_data_q,
    input  logic                             wbr_accept,

    // Status out (`lsu_cluster`'s group verbatim).
    output logic                             st_idle,
    output logic                             st_mem_transport_idle,
    output logic [$clog2(FIFO_ENTRIES+1)-1:0] st_fifo_count_q,
    output logic [$clog2(FIFO_ENTRIES+1):0]  st_fifo_pushes_q,
    output logic [3:0]                       st_l1_stall_q,
    output logic                             eret_valid_q,
    output logic [WARP_W-1:0]                eret_warp_q,
    output logic                             gxd_valid_q,
    output logic [WARP_W-1:0]                gxd_warp_q,

    // The transport's post-flop slot observable (§5.3.4): the shared read
    // slot carries a claim this cycle from either client. Not the yield.
    output logic                             mem_rd_slot_staged,

    // =====================================================================
    // Closed-edge observables (zero-logic taps, no consumer in the design)
    // =====================================================================
    // The closed edges, exported so their handshakes are observable at this
    // boundary. Each is a bare existing wire.
    output logic                             obs_copy_rd_req_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]     obs_copy_rd_req_id_q,
    output logic                             obs_copy_rd_slot_staged,
    // The cache's own registered claim on the shared slot, so the yield can
    // be checked against it: `obs_l1_rd_req_valid_q ==
    // $past(obs_copy_rd_slot_staged)` (tb_copy_mem_smem_cluster).
    output logic                             obs_l1_rd_req_valid_q,
    output logic                             obs_copy_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]     obs_copy_resp_id_q,
    output logic                             obs_copy_resp_pop,
    output logic                             obs_eng_cl_en,
    output logic                             obs_eng_owned_q,
    output logic                             obs_eng_acquire,
    output logic                             obs_eng_wr_port_busy_q,

    // =====================================================================
    // Scratchpad edges (`smem_unit`'s ports, unchanged)
    // =====================================================================

    // SIMT push edge in (REGISTERED forward: the AGU's flop outputs).
    // `sm_fifo_push` while `sm_fifo_full_q` is ILLEGAL.
    input  logic                             sm_fifo_push,
    input  smem_pkg::smem_fifo_entry_t       sm_fifo_entry,
    output logic                             sm_fifo_full_q,
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1)-1:0] sm_fifo_size_q,

    // Writeback edge out (REGISTERED forward, loser-holds).
    output logic                             sm_wb_valid_q,
    output logic [smem_pkg::WARP_W-1:0]      sm_wb_warp_q,
    output logic [smem_pkg::DEST_W-1:0]      sm_wb_dest_q,
    output logic [smem_pkg::LANES*smem_pkg::WORD_W-1:0] sm_wb_data_q,
    input  logic                             sm_wb_take,

    // Tensor-streamer read edge (spec §5.7, row 21(a)), driven by the
    // streamer outside this node.
    input  logic                             sm_strm_rd_en,
    input  logic [smem_pkg::ADDR_W-1:0]      sm_strm_rd_addr,
    output logic [smem_pkg::BANK_ROW_BITS-1:0] sm_strm_rd_data_q,
    input  logic                             sm_strm_owned_q,
    input  logic                             sm_strm_acquire,
    output logic                             sm_strm_port_busy_q,

    // Completion accounting out (REGISTERED forward, wraps): one count per
    // completed SIMT shared-memory op, for §4.3's SHLD writeback gate.
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1):0] sm_completions_q,

    // BARRIER-release visibility out (spec §5.7 Synchronization).
    output logic                             sm_store_path_quiescent_q
);

    // ---- the two closed edges ---------------------------------------------
    // Transport client (§5.3.4, row 24).
    logic                                    cp_rd_req_valid_q;
    logic [lsu_pkg::ADDR_W-1:0]              cp_rd_req_addr_q;
    logic [lsu_pkg::MEM_ID_W-1:0]            cp_rd_req_id_q;
    logic                                    cp_rd_slot_staged;
    logic                                    cp_cache_rd_req_valid_q;
    logic                                    cp_resp_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]            cp_resp_id_q;
    logic [lsu_pkg::ADDR_W-1:0]              cp_resp_addr_q;
    logic                                    cp_resp_pop;
    logic                                    cp_fill_beat_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]            cp_fill_beat_id_q;
    logic [$clog2(lsu_pkg::LINE_BEATS)-1:0]  cp_fill_beat_idx_q;
    logic [lsu_pkg::AVL_DATA_W-1:0]          cp_fill_beat_data_q;

    // Scratchpad write port (§5.7, row 25).
    logic                                    cp_eng_cl_en;
    logic [smem_pkg::BANKS*smem_pkg::WREC_W-1:0] cp_eng_cl_rec;
    logic [smem_pkg::BANK_SEL_W-1:0]         cp_eng_cl_mode;
    logic [smem_pkg::BANK_SEL_W-1:0]         cp_eng_cl_value;
    logic                                    cp_eng_owned_q;
    logic                                    cp_eng_acquire;
    logic                                    cp_eng_wr_port_busy_q;

    // Zero tie-offs for the unused dedicated engine write port (see the
    // instantiation comment for why these are named wires).
    logic [smem_pkg::ADDR_W-1:0]             eng_wr_addr_tie;
    logic [smem_pkg::BANKS-1:0]              eng_wr_mask_tie;
    logic [smem_pkg::BANK_ROW_BITS-1:0]      eng_wr_data_tie;
    assign eng_wr_addr_tie = '0;
    assign eng_wr_mask_tie = '0;
    assign eng_wr_data_tie = '0;

    // The response head's address has no consumer: the engine routes a
    // response by its id alone. Sunk so the lint gate stays on elsewhere.
    logic unused_resp_addr_sink;
    assign unused_resp_addr_sink = |cp_resp_addr_q;

    // ---- the observables (see the port group) -------------------------------
    assign obs_copy_rd_req_valid_q = cp_rd_req_valid_q;
    assign obs_copy_rd_req_id_q    = cp_rd_req_id_q;
    assign obs_copy_rd_slot_staged = cp_rd_slot_staged;
    assign obs_l1_rd_req_valid_q   = cp_cache_rd_req_valid_q;
    assign obs_copy_resp_valid_q   = cp_resp_valid_q;
    assign obs_copy_resp_id_q      = cp_resp_id_q;
    assign obs_copy_resp_pop       = cp_resp_pop;
    assign obs_eng_cl_en           = cp_eng_cl_en;
    assign obs_eng_owned_q         = cp_eng_owned_q;
    assign obs_eng_acquire         = cp_eng_acquire;
    assign obs_eng_wr_port_busy_q  = cp_eng_wr_port_busy_q;

    // =====================================================================
    // The copy engine (spec §2.7, §4.6.2)
    // =====================================================================
    copy_engine #(
        .FIFO_DEPTH (COPY_FIFO_DEPTH),
        // Dual-port banks (spec §5.7's default `shared_mem_dual_port`): the
        // streamer's and the engine's grants are independent.
        .SINGLE_PORT(1'b0)
    ) u_copy (
        .clk                (clk),
        .rst_n              (rst_n),
        .stall              (cp_stall),
        .acc_valid_q        (cp_acc_valid_q),
        .acc_warp_q         (cp_acc_warp_q),
        .acc_g_q            (cp_acc_g_q),
        .acc_d_q            (cp_acc_d_q),
        .acc_s_q            (cp_acc_s_q),
        .acc_l_q            (cp_acc_l_q),
        .acc_r_q            (cp_acc_r_q),
        .acc_mode_q         (cp_acc_mode_q),
        .fifo_full_q        (cp_fifo_full_q),
        .fifo_size_q        (cp_fifo_size_q),
        .fifo_pushes_q      (cp_fifo_pushes_q),
        .mem_rd_req_valid_q (cp_rd_req_valid_q),
        .mem_rd_req_addr_q  (cp_rd_req_addr_q),
        .mem_rd_req_id_q    (cp_rd_req_id_q),
        // THE YIELD: the cache's staging decision, one cycle ahead of the slot.
        .mem_rd_slot_staged (cp_rd_slot_staged),
        .mem_resp_valid_q   (cp_resp_valid_q),
        .mem_resp_id_q      (cp_resp_id_q),
        .mem_resp_pop       (cp_resp_pop),
        .fill_beat_valid_q  (cp_fill_beat_valid_q),
        .fill_beat_id_q     (cp_fill_beat_id_q),
        .fill_beat_idx_q    (cp_fill_beat_idx_q),
        .fill_beat_data_q   (cp_fill_beat_data_q),
        .eng_cl_en          (cp_eng_cl_en),
        .eng_cl_rec         (cp_eng_cl_rec),
        .eng_cl_mode        (cp_eng_cl_mode),
        .eng_cl_value       (cp_eng_cl_value),
        .eng_owned_q        (cp_eng_owned_q),
        .eng_acquire        (cp_eng_acquire),
        .eng_wr_port_busy_q (cp_eng_wr_port_busy_q),
        // Read by the engine only under SINGLE_PORT.
        .strm_owned_q       (1'b0),
        .comp_valid_q       (cp_comp_valid_q),
        .comp_warp_q        (cp_comp_warp_q),
        .busy_q             (cp_busy_q)
    );

    // =====================================================================
    // The load/store unit and the L1 it owns (spec §5.1 – §5.3, §5.6)
    // =====================================================================
    lsu_cluster #(
        .LANES          (LANES),
        .AGEN_BEAT_LANES(AGEN_BEAT_LANES),
        .BEAT_LANES     (BEAT_LANES),
        .LINES          (LINES),
        .LINE_WORDS     (LINE_WORDS),
        .WORD_W         (WORD_W),
        .NUM_MSHRS      (NUM_MSHRS),
        .FIFO_ENTRIES   (FIFO_ENTRIES),
        .NUM_WARPS      (NUM_WARPS),
        .WARP_W         (WARP_W),
        .ENTRIES        (ENTRIES),
        .DEST_W         (DEST_W),
        .CLIENT_TAG_W   (CLIENT_TAG_W),
        .BEAT_REC_W     (BEAT_REC_W),
        .META_W         (META_W)
    ) u_lsu (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .flash_inv             (flash_inv),
        .op_valid_q            (op_valid_q),
        .op_warp_q             (op_warp_q),
        .op_dest_q             (op_dest_q),
        .op_is_store_q         (op_is_store_q),
        .op_is_shared_q        (op_is_shared_q),
        .op_size_q             (op_size_q),
        .op_signed_q           (op_signed_q),
        .op_mask_q             (op_mask_q),
        .op_imm_q              (op_imm_q),
        .op_base_q             (op_base_q),
        .op_stdata_q           (op_stdata_q),
        .busy_q                (lsu_busy_q),
        .s_beat_push_q         (s_beat_push_q),
        .s_beat_data_q         (s_beat_data_q),
        .s_meta_push_q         (s_meta_push_q),
        .s_meta_data_q         (s_meta_data_q),
        .s_entry_free_q        (s_entry_free_q),
        .copy_rd_req_valid_q   (cp_rd_req_valid_q),
        .copy_rd_req_addr_q    (cp_rd_req_addr_q),
        .copy_rd_req_id_q      (cp_rd_req_id_q),
        .copy_rd_slot_staged   (cp_rd_slot_staged),
        .cache_rd_req_valid_q  (cp_cache_rd_req_valid_q),
        .copy_resp_valid_q     (cp_resp_valid_q),
        .copy_resp_id_q        (cp_resp_id_q),
        .copy_resp_addr_q      (cp_resp_addr_q),
        .copy_resp_pop         (cp_resp_pop),
        .copy_fill_beat_valid_q(cp_fill_beat_valid_q),
        .copy_fill_beat_id_q   (cp_fill_beat_id_q),
        .copy_fill_beat_idx_q  (cp_fill_beat_idx_q),
        .copy_fill_beat_data_q (cp_fill_beat_data_q),
        .avl_read              (avl_read),
        .avl_write             (avl_write),
        .avl_address           (avl_address),
        .avl_burstcount        (avl_burstcount),
        .avl_writedata         (avl_writedata),
        .avl_byteenable        (avl_byteenable),
        .avl_waitrequest       (avl_waitrequest),
        .avl_readdatavalid     (avl_readdatavalid),
        .avl_readdata          (avl_readdata),
        .wbr_valid_q           (wbr_valid_q),
        .wbr_warp_q            (wbr_warp_q),
        .wbr_dest_q            (wbr_dest_q),
        .wbr_mask_q            (wbr_mask_q),
        .wbr_data_q            (wbr_data_q),
        .wbr_accept            (wbr_accept),
        .st_idle               (st_idle),
        .st_mem_transport_idle (st_mem_transport_idle),
        .st_fifo_count_q       (st_fifo_count_q),
        .st_fifo_pushes_q      (st_fifo_pushes_q),
        .st_l1_stall_q         (st_l1_stall_q),
        .eret_valid_q          (eret_valid_q),
        .eret_warp_q           (eret_warp_q),
        .gxd_valid_q           (gxd_valid_q),
        .gxd_warp_q            (gxd_warp_q),
        .mem_rd_slot_staged    (mem_rd_slot_staged)
    );

    // =====================================================================
    // The scratchpad (spec §5.7)
    // =====================================================================
    smem_unit #(
        // The engine's records ride the write network a SIMT store uses
        // (spec §5.7, §4.6.2).
        .ENG_WRITE_CLIENT(1'b1)
    ) u_smem (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .fifo_push             (sm_fifo_push),
        .fifo_entry            (sm_fifo_entry),
        .fifo_full_q           (sm_fifo_full_q),
        .fifo_size_q           (sm_fifo_size_q),
        .wb_valid_q            (sm_wb_valid_q),
        .wb_warp_q             (sm_wb_warp_q),
        .wb_dest_q             (sm_wb_dest_q),
        .wb_data_q             (sm_wb_data_q),
        .wb_take               (sm_wb_take),
        .strm_rd_en            (sm_strm_rd_en),
        .strm_rd_addr          (sm_strm_rd_addr),
        .strm_rd_data_q        (sm_strm_rd_data_q),
        .strm_owned_q          (sm_strm_owned_q),
        .strm_acquire          (sm_strm_acquire),
        .strm_port_busy_q      (sm_strm_port_busy_q),
        .eng_cl_en             (cp_eng_cl_en),
        .eng_cl_rec            (cp_eng_cl_rec),
        .eng_cl_mode           (cp_eng_cl_mode),
        .eng_cl_value          (cp_eng_cl_value),
        // The dedicated engine port group is unused in the client shape. Named
        // tie-off wires: a package-qualified replication count inside a port
        // expression is not scoped correctly by every frontend.
        .eng_wr_en             (1'b0),
        .eng_wr_addr           (eng_wr_addr_tie),
        .eng_wr_mask           (eng_wr_mask_tie),
        .eng_wr_data           (eng_wr_data_tie),
        .eng_owned_q           (cp_eng_owned_q),
        .eng_acquire           (cp_eng_acquire),
        .eng_wr_port_busy_q    (cp_eng_wr_port_busy_q),
        .completions_q         (sm_completions_q),
        .store_path_quiescent_q(sm_store_path_quiescent_q)
    );

endmodule
