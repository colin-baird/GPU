// lsu_cluster — the load/store unit as one hierarchy node: address generation, the decoupling
// FIFO, the coalescer, the load gather buffer file and the L1 (l1_cluster), wired into one
// global-memory datapath. Wires plus one reduction (st_idle); every sequencer is in a leaf.
//
// Spec: §5.1, §5.2, §5.2.1, §5.3 and its subsections, §5.6.1; §2.4 for the shared-memory fork.
// Sim mirror: no single class; the leaves mirror LdStUnit, the addr-gen RegFifo, CoalescingUnit,
//   LoadGatherBufferFile and L1Cache. The node is the DUT of rtl/tb/lsu_cluster, the first level
//   at which end-to-end data correctness is checkable.
//
// Ports:
//   op_* in, busy_q out   lsu_agen's operation group verbatim, from lsu_dispatch; lsu_agen's
//                         input contracts apply unchanged.
//   s_* out               lsu_agen's shared push face (REGISTERED forward, guaranteed-accept);
//                         s_entry_free_q in is owned by its consumer, smem_front.
//   copy_* (§5.3.4), avl_* (§5.6.1)  l1_cluster's faces verbatim; their contracts live there.
//   wbr_* out             lsu_gather_file's writeback request: REGISTERED forward, held until
//                         wbr_accept, COMBINATIONAL backward from the §4.7 writeback arbiter.
//   flash_inv in          REGISTERED forward, one cycle: the §4.9.1 grid-barrier L1 invalidate.
//   st_idle, st_mem_transport_idle  COMBINATIONAL off leaf flops: the cache and transport
//                         halves of §5.6.1's idle condition, never folded together.
//   st_fifo_*_q, eret_*_q, gxd_*_q  REGISTERED pass-throughs for §4.3's issue gate
//                         (warp_scheduler) and per-warp LSU-outstanding counter (scoreboard).
//   st_l1_stall_q         REGISTERED: the cache's own stall vector.
//   mem_rd_slot_staged    COMBINATIONAL observability of §5.3.4's shared read slot.
//
// Parameters: AGEN_BEAT_LANES is §5.1's adder count, BEAT_LANES §5.3's line_port_beat_lanes;
// the spec sets both to 8 and the guard below keeps them equal.
//
// Invariants:
//   1. Every internal edge is REGISTERED forward or COMBINATIONAL backward (timing_discipline).
//   2. The cache echoes cmd_tag_q opaquely on wb_tag_q (convention: lsu_gather_file.sv).
//   3. eret_*_q, gxd_*_q and the gather writeback together retire each global entry exactly once.
//   4. NUM_WARPS == 1 << WARP_W; CLIENT_TAG_W >= WARP_W + $clog2(ENTRIES); DEST_W == 5.
module lsu_cluster #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES           = 32,
    // §5.1's address-generation cadence: lanes per adder pass and therefore
    // lanes per addr-FIFO beat record.
    parameter int unsigned AGEN_BEAT_LANES = 8,
    // §5.3's `line_port_beat_lanes`: the cache's lane<->line datapath width.
    parameter int unsigned BEAT_LANES      = 8,
    // Direct-mapped sets and the line geometry (§5.3).
    parameter int unsigned LINES           = 256,
    parameter int unsigned LINE_WORDS      = 32,
    parameter int unsigned WORD_W          = 32,
    // MSHR entries = the L1's share of the transport id space (§5.3.4).
    parameter int unsigned NUM_MSHRS       = lsu_pkg::NUM_MSHRS,
    // §5.1's decoupling-FIFO depth (SimConfig::addr_gen_fifo_depth).
    parameter int unsigned FIFO_ENTRIES    = 4,
    // Resident warps (§5.2.1), and the gather buffers each of them owns.
    parameter int unsigned NUM_WARPS       = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W          = lsu_pkg::WARP_W,
    parameter int unsigned ENTRIES         = 4,
    // Architectural rd width (RV32, spec §2.1).
    parameter int unsigned DEST_W          = 5,
    // Opaque per-command tag on the cache's client face.
    parameter int unsigned CLIENT_TAG_W    = 16,
    // Derived record widths on the exported shared-memory push face: parameters because the
    // port list needs them; the elaboration guards below pin them to their derivations.
    parameter int unsigned BEAT_REC_W      = 2 * AGEN_BEAT_LANES * WORD_W,
    parameter int unsigned META_W          = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ---- §4.9.1 L1 flash invalidate in (REGISTERED forward, one cycle) ----
    // The grid barrier's release event, wired to the tag array's valid vector.
    input  logic                                            flash_inv,

    // ---- operation face in (REGISTERED forward, from lsu_dispatch) ----------
    // lsu_agen's op_* group; its input contracts (one-cycle op_valid_q, fields held through
    // the last select, naturally aligned lanes) are owned by the producer and unguarded here.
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

    // REGISTERED status. Not a stall wire: the producer spaces presentations
    // rather than presenting and being refused.
    output logic                             busy_q,

    // ---- shared-memory push face out (§2.4 routing, §5.7) -------------------
    // lsu_agen's s_ face verbatim: REGISTERED forward, guaranteed-accept, `s_meta_push_q` on
    // the cycle of the entry's final `s_beat_push_q`. Consumed by smem_front.
    output logic                             s_beat_push_q,
    output logic [BEAT_REC_W-1:0]            s_beat_data_q,
    output logic                             s_meta_push_q,
    output logic [META_W-1:0]                s_meta_data_q,
    // REGISTERED occupancy in: the shared face's half of the AGU's entry gate, owned by the
    // face's consumer. Exported rather than tied so the shared-face deferral path stays live.
    input  logic                             s_entry_free_q,

    // ---- copy-engine client face (§5.3.4, `l1_cluster`'s face verbatim) -----
    // Passed straight through; the transport, the priority mux and every contract on this face
    // are in `l1_cluster`.
    input  logic                             copy_rd_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]       copy_rd_req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]     copy_rd_req_id_q,
    output logic                             copy_rd_slot_staged,
    // The cache's own claim on the slot (the un-muxed arm). No consumer in the design; it pins
    // the yield term to `l1_mshr`'s staging expression (l1_cluster.sv).
    output logic                             cache_rd_req_valid_q,

    // `copy_resp_addr_q` has no consumer: the copy client routes a response by its id alone,
    // and copy_mem_smem_cluster sinks the pin.
    output logic                             copy_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]     copy_resp_id_q,
    output logic [lsu_pkg::ADDR_W-1:0]       copy_resp_addr_q,
    input  logic                             copy_resp_pop,

    output logic                             copy_fill_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]     copy_fill_beat_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] copy_fill_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   copy_fill_beat_data_q,

    // ---- Avalon-MM master (§5.6.1, `l1_cluster`'s face verbatim) ------------
    output logic                             avl_read,
    output logic                             avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]       avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]     avl_byteenable,
    input  logic                             avl_waitrequest,
    input  logic                             avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   avl_readdata,

    // ---- writeback request out (§4.7's arbiter face, §5.2.1) ----------------
    // REGISTERED forward, HELD until `wbr_accept`.
    output logic                             wbr_valid_q,
    output logic [WARP_W-1:0]                wbr_warp_q,
    output logic [DEST_W-1:0]                wbr_dest_q,
    output logic [LANES-1:0]                 wbr_mask_q,
    output logic [LANES*WORD_W-1:0]          wbr_data_q,

    // COMBINATIONAL backward (producer = the writeback arbiter, consumer =
    // the gather file). ILLEGAL while `!wbr_valid_q`.
    input  logic                             wbr_accept,

    // ---- status out -----------------------------------------------------------
    // The composed quiescence condition: the AGU holds nothing, the FIFO is empty, the
    // coalescer holds no entry, the cache side of §5.6.1's completion condition is met, no
    // gather buffer is claimed and no writeback is owed. COMBINATIONAL off leaf flops, so it
    // is published the cycle it becomes true and the node keeps no state (hence no `_q`).
    // Cache-side only: an accepted but undrained store burst shows on st_mem_transport_idle.
    output logic                             st_idle,
    // The §5.6.1 condition's transport half, wired from `lsu_mem_if`: no read staged,
    // submitted or unclaimed, no write buffered, no command on the bus face. COMBINATIONAL,
    // on the same time base as `st_idle`.
    output logic                             st_mem_transport_idle,
    // REGISTERED pass-throughs from lsu_addr_fifo: `st_fifo_count_q` is the §5.1 FIFO
    // occupancy and `st_fifo_pushes_q` its wrapping entry-grain push total, the pair §4.3's
    // issue gate reads (lsu_addr_fifo's entry_count_q / meta_pushes_q). `st_l1_stall_q` is the
    // cache's own stall vector.
    output logic [$clog2(FIFO_ENTRIES+1)-1:0] st_fifo_count_q,
    output logic [$clog2(FIFO_ENTRIES+1):0]  st_fifo_pushes_q,
    output logic [3:0]                       st_l1_stall_q,
    // The coalescer's entry-retire event (REGISTERED forward, one cycle, naming the warp) for
    // each completed entry with no gather-file observable: every store, and a seed-empty load.
    output logic                             eret_valid_q,
    output logic [WARP_W-1:0]                eret_warp_q,
    // The gather file's §5.2.1 `x0` drop (REGISTERED forward, one cycle per dropped buffer,
    // naming the warp): a live-lane load to `x0`, released without presenting on `wbr_*_q`.
    // §4.3's per-warp LSU-outstanding counter needs it, or the warp wedges at ENTRIES drops.
    output logic                             gxd_valid_q,
    output logic [WARP_W-1:0]                gxd_warp_q,

    // COMBINATIONAL backward from the transport, exported through the cache:
    // the shared read slot carries a claim this cycle, from either client
    // (§5.3.4's peek). An observability pin — the copy client yields off
    // `copy_rd_slot_staged` above.
    output logic                             mem_rd_slot_staged
);

    localparam int unsigned ADDR_W  = lsu_pkg::ADDR_W;
    localparam int unsigned OFF_W   = $clog2(lsu_pkg::LINE_BYTES);
    localparam int unsigned LADR_W  = ADDR_W - OFF_W;
    localparam int unsigned ENTRY_W = $clog2(ENTRIES);

    // Elaboration guards: an instance of a nonexistent module fails elaboration under its name.
    // Only relations between two leaves are guarded here; each leaf guards its own.
    localparam int BAD_WARPS      = ((1 << WARP_W) != NUM_WARPS) ? 1 : 0;
    localparam int BAD_TAG_WIDTH  = (CLIENT_TAG_W < (WARP_W + ENTRY_W)) ? 1 : 0;
    localparam int BAD_DEST_W     = (DEST_W != 5) ? 1 : 0;
    localparam int BAD_BEAT_REC_W = (BEAT_REC_W != (2 * AGEN_BEAT_LANES * WORD_W))
                                    ? 1 : 0;
    // The store payload beat bus: the coalescer stores a warp's store words one row per FIFO
    // beat and the cache consumes them one line-port beat at a time, so the two widths must
    // be the same row or the payload truncates. l1_cluster pins BEAT_LANES * WORD_W to the
    // Avalon data width.
    localparam int BAD_BEAT_MATCH = (AGEN_BEAT_LANES != BEAT_LANES) ? 1 : 0;
    localparam int BAD_META_W     = (META_W != (LANES + 1 + 2 + 1 + DEST_W + WARP_W))
                                    ? 1 : 0;
    generate
    if (BAD_WARPS != 0) begin : g_warps_guard
        lsu_cluster_num_warps_must_be_a_power_of_two_named_by_warp_w u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_guard
        lsu_cluster_client_tag_must_hold_a_warp_and_entry_id u_static_assert ();
    end
    if (BAD_DEST_W != 0) begin : g_dest_guard
        lsu_cluster_dest_width_must_be_the_architectural_rd_width u_static_assert ();
    end
    if (BAD_BEAT_REC_W != 0) begin : g_beat_rec_w_guard
        lsu_cluster_beat_record_must_be_an_address_half_and_a_store_half u_static_assert ();
    end
    if (BAD_BEAT_MATCH != 0) begin : g_beat_match_guard
        lsu_cluster_payload_beat_lanes_must_match_the_line_port_beat u_static_assert ();
    end
    if (BAD_META_W != 0) begin : g_meta_w_guard
        lsu_cluster_meta_width_must_equal_the_sum_of_its_fields u_static_assert ();
    end
    endgenerate

    // ---- AGEN -> addr FIFO: REGISTERED forward, guaranteed-accept under fi_entry_free_q ----
    logic                  ag_beat_push_q;
    logic [BEAT_REC_W-1:0] ag_beat_data_q;
    logic                  ag_meta_push_q;
    logic [META_W-1:0]     ag_meta_data_q;
    logic                  fi_entry_free_q;

    // ---- addr FIFO -> coalescer: REGISTERED show-ahead heads, COMBINATIONAL backward pops --
    logic                  fi_mh_valid_q;
    logic [WARP_W-1:0]     fi_mh_warp_q;
    logic [DEST_W-1:0]     fi_mh_dest_q;
    logic                  fi_mh_is_store_q;
    logic [1:0]            fi_mh_size_q;
    logic                  fi_mh_signed_q;
    logic [LANES-1:0]      fi_mh_mask_q;
    logic                  fi_bh_valid_q;
    logic [BEAT_REC_W-1:0] fi_bh_data_q;
    logic                  co_bh_pop;
    logic                  co_mh_pop;

    // ---- coalescer -> gather file: one-cycle claim; gf_busy_q REGISTERED backward ----------
    logic                        co_gcl_valid_q;
    logic [WARP_W-1:0]           co_gcl_warp_q;
    logic [ENTRY_W-1:0]          co_gcl_entry_q;
    logic [DEST_W-1:0]           co_gcl_dest_q;
    logic [LANES-1:0]            co_gcl_mask_q;
    logic [NUM_WARPS*ENTRIES-1:0] gf_busy_q;

    // ---- coalescer <-> L1 (§5.3.3): REGISTERED command slot, COMBINATIONAL stall/dtake -----
    logic                        co_cmd_valid_q;
    logic                        co_cmd_is_store_q;
    logic [LADR_W-1:0]           co_cmd_line_addr_q;
    logic [LADR_W-1:0]           co_cmd_line_addr_lo_q;
    logic [LADR_W-1:0]           co_cmd_line_addr_hi_q;
    logic                        co_cmd_line_sel_q;
    logic [1:0]                  co_cmd_size_q;
    logic                        co_cmd_signed_q;
    logic [LANES-1:0]            co_cmd_mask_q;
    logic [LANES*OFF_W-1:0]      co_cmd_off_q;
    logic [AGEN_BEAT_LANES*WORD_W-1:0] co_cmd_wbeat_q;
    logic [CLIENT_TAG_W-1:0]     co_cmd_tag_q;
    logic                        l1_cmd_stall;
    logic                        l1_cmd_dtake;
    logic                        l1_cmd_done_q;
    logic                        l1_cmd_retry_q;
    logic [1:0]                  l1_cmd_reason_q;

    // ---- L1 -> gather file: REGISTERED forward, guaranteed-accept (wb_* and wbb_*) ---------
    logic                          l1_wb_valid_q;
    logic [LANES-1:0]              l1_wb_mask_q;
    logic [CLIENT_TAG_W-1:0]       l1_wb_tag_q;
    logic                          l1_wbb_valid_q;
    logic [BEAT_LANES*WORD_W-1:0]  l1_wbb_data_q;
    logic [BEAT_LANES-1:0]         l1_wbb_srv_q;
    logic [LANES/BEAT_LANES-1:0]   l1_wbb_ph_oh_q;
    logic                          l1_wbb_last_q;
    logic [CLIENT_TAG_W-1:0]       l1_wbb_tag_q;

    // ---- the two idle terms this node reduces -------------------------------
    logic                        co_idle_q;
    logic                        l1_st_idle_q;

    // ==== Address generation (§5.1) ======================================================
    lsu_agen #(
        .LANES     (LANES),
        .BEAT_LANES(AGEN_BEAT_LANES),
        .WORD_W    (WORD_W),
        .WARP_W    (WARP_W),
        .DEST_W    (DEST_W),
        .BEAT_REC_W(BEAT_REC_W),
        .META_W    (META_W)
    ) u_agen (
        .clk           (clk),
        .rst_n         (rst_n),
        .op_valid_q    (op_valid_q),
        .op_warp_q     (op_warp_q),
        .op_dest_q     (op_dest_q),
        .op_is_store_q (op_is_store_q),
        .op_is_shared_q(op_is_shared_q),
        .op_size_q     (op_size_q),
        .op_signed_q   (op_signed_q),
        .op_mask_q     (op_mask_q),
        .op_imm_q      (op_imm_q),
        .op_base_q     (op_base_q),
        .op_stdata_q   (op_stdata_q),
        .busy_q        (busy_q),
        .g_beat_push_q (ag_beat_push_q),
        .g_beat_data_q (ag_beat_data_q),
        .g_meta_push_q (ag_meta_push_q),
        .g_meta_data_q (ag_meta_data_q),
        .g_entry_free_q(fi_entry_free_q),
        // The shared fork leaves the node here (§2.4 routing); its occupancy
        // pin comes back in from the same consumer.
        .s_beat_push_q (s_beat_push_q),
        .s_beat_data_q (s_beat_data_q),
        .s_meta_push_q (s_meta_push_q),
        .s_meta_data_q (s_meta_data_q),
        .s_entry_free_q(s_entry_free_q)
    );

    // ==== The decoupling FIFO (§5.1) =====================================================
    lsu_addr_fifo #(
        .LANES     (LANES),
        .BEAT_LANES(AGEN_BEAT_LANES),
        .WORD_W    (WORD_W),
        .WARP_W    (WARP_W),
        .DEST_W    (DEST_W),
        .ENTRIES   (FIFO_ENTRIES),
        .BEAT_REC_W(BEAT_REC_W),
        .META_W    (META_W)
    ) u_addr_fifo (
        .clk          (clk),
        .rst_n        (rst_n),
        .beat_push_q  (ag_beat_push_q),
        .beat_data_q  (ag_beat_data_q),
        .meta_push_q  (ag_meta_push_q),
        .meta_data_q  (ag_meta_data_q),
        .entry_free_q (fi_entry_free_q),
        .entry_count_q(st_fifo_count_q),
        .meta_pushes_q(st_fifo_pushes_q),
        .mh_valid_q   (fi_mh_valid_q),
        .mh_warp_q    (fi_mh_warp_q),
        .mh_dest_q    (fi_mh_dest_q),
        .mh_is_store_q(fi_mh_is_store_q),
        .mh_size_q    (fi_mh_size_q),
        .mh_signed_q  (fi_mh_signed_q),
        .mh_mask_q    (fi_mh_mask_q),
        .bh_valid_q   (fi_bh_valid_q),
        .bh_data_q    (fi_bh_data_q),
        .bh_pop       (co_bh_pop),
        .mh_pop       (co_mh_pop)
    );

    // ==== The coalescing unit (§5.2, §5.2.1's claim gate, §5.3.3's client face) ==========
    lsu_coalescer #(
        .LANES       (LANES),
        .BEAT_LANES  (AGEN_BEAT_LANES),
        .WORD_W      (WORD_W),
        .ADDR_W      (ADDR_W),
        .LINE_BYTES  (lsu_pkg::LINE_BYTES),
        .NUM_WARPS   (NUM_WARPS),
        .WARP_W      (WARP_W),
        .ENTRIES     (ENTRIES),
        .CLIENT_TAG_W(CLIENT_TAG_W)
    ) u_coalescer (
        .clk            (clk),
        .rst_n          (rst_n),
        .mh_valid_q     (fi_mh_valid_q),
        .mh_warp_q      (fi_mh_warp_q),
        .mh_dest_q      (fi_mh_dest_q),
        .mh_is_store_q  (fi_mh_is_store_q),
        .mh_size_q      (fi_mh_size_q),
        .mh_signed_q    (fi_mh_signed_q),
        .mh_mask_q      (fi_mh_mask_q),
        .bh_valid_q     (fi_bh_valid_q),
        .bh_data_q      (fi_bh_data_q),
        .bh_pop         (co_bh_pop),
        .mh_pop         (co_mh_pop),
        .gcl_valid_q    (co_gcl_valid_q),
        .gcl_warp_q     (co_gcl_warp_q),
        .gcl_entry_q    (co_gcl_entry_q),
        .gcl_dest_q     (co_gcl_dest_q),
        .gcl_mask_q     (co_gcl_mask_q),
        .gb_busy_q      (gf_busy_q),
        .cmd_valid_q    (co_cmd_valid_q),
        .cmd_is_store_q (co_cmd_is_store_q),
        .cmd_line_addr_q(co_cmd_line_addr_q),
        .cmd_line_addr_lo_q(co_cmd_line_addr_lo_q),
        .cmd_line_addr_hi_q(co_cmd_line_addr_hi_q),
        .cmd_line_sel_q (co_cmd_line_sel_q),
        .cmd_size_q     (co_cmd_size_q),
        .cmd_signed_q   (co_cmd_signed_q),
        .cmd_mask_q     (co_cmd_mask_q),
        .cmd_off_q      (co_cmd_off_q),
        .cmd_tag_q      (co_cmd_tag_q),
        .cmd_wbeat_q    (co_cmd_wbeat_q),
        .cmd_stall      (l1_cmd_stall),
        .cmd_dtake      (l1_cmd_dtake),
        .cmd_done_q     (l1_cmd_done_q),
        .cmd_retry_q    (l1_cmd_retry_q),
        .cmd_reason_q   (l1_cmd_reason_q),
        .eret_valid_q   (eret_valid_q),
        .eret_warp_q    (eret_warp_q),
        .idle_q         (co_idle_q)
    );

    // ==== The L1 data cache, as one node (§5.3 and below) ================================
    l1_cluster #(
        .LANES       (LANES),
        .BEAT_LANES  (BEAT_LANES),
        .LINES       (LINES),
        .LINE_WORDS  (LINE_WORDS),
        .WORD_W      (WORD_W),
        .NUM_MSHRS   (NUM_MSHRS),
        .CLIENT_TAG_W(CLIENT_TAG_W)
    ) u_l1 (
        .clk               (clk),
        .rst_n             (rst_n),
        .flash_inv         (flash_inv),
        .cmd_valid_q       (co_cmd_valid_q),
        .cmd_is_store_q    (co_cmd_is_store_q),
        .cmd_line_addr_q   (co_cmd_line_addr_q),
        .cmd_line_addr_lo_q(co_cmd_line_addr_lo_q),
        .cmd_line_addr_hi_q(co_cmd_line_addr_hi_q),
        .cmd_line_sel_q    (co_cmd_line_sel_q),
        .cmd_size_q        (co_cmd_size_q),
        .cmd_signed_q      (co_cmd_signed_q),
        .cmd_mask_q        (co_cmd_mask_q),
        .cmd_off_q         (co_cmd_off_q),
        .cmd_tag_q         (co_cmd_tag_q),
        .cmd_wbeat_q       (co_cmd_wbeat_q),
        .cmd_stall         (l1_cmd_stall),
        .cmd_dtake         (l1_cmd_dtake),
        .cmd_done_q        (l1_cmd_done_q),
        .cmd_retry_q       (l1_cmd_retry_q),
        .cmd_reason_q      (l1_cmd_reason_q),
        // The extraction writeback goes straight to the gather file: the echoed tag names
        // the buffer row (invariant 2).
        .wb_valid_q        (l1_wb_valid_q),
        .wb_mask_q         (l1_wb_mask_q),
        .wb_tag_q          (l1_wb_tag_q),
        .wbb_valid_q       (l1_wbb_valid_q),
        .wbb_data_q        (l1_wbb_data_q),
        .wbb_srv_q         (l1_wbb_srv_q),
        .wbb_ph_oh_q       (l1_wbb_ph_oh_q),
        .wbb_last_q        (l1_wbb_last_q),
        .wbb_tag_q         (l1_wbb_tag_q),
        // The copy client's face: wires only; the arbitration is inside `l1_cluster`.
        .copy_rd_req_valid_q   (copy_rd_req_valid_q),
        .copy_rd_req_addr_q    (copy_rd_req_addr_q),
        .copy_rd_req_id_q      (copy_rd_req_id_q),
        .copy_rd_slot_staged   (copy_rd_slot_staged),
        .cache_rd_req_valid_q  (cache_rd_req_valid_q),
        .copy_resp_valid_q     (copy_resp_valid_q),
        .copy_resp_id_q        (copy_resp_id_q),
        .copy_resp_addr_q      (copy_resp_addr_q),
        .copy_resp_pop         (copy_resp_pop),
        .copy_fill_beat_valid_q(copy_fill_beat_valid_q),
        .copy_fill_beat_id_q   (copy_fill_beat_id_q),
        .copy_fill_beat_idx_q  (copy_fill_beat_idx_q),
        .copy_fill_beat_data_q (copy_fill_beat_data_q),
        .avl_read          (avl_read),
        .avl_write         (avl_write),
        .avl_address       (avl_address),
        .avl_burstcount    (avl_burstcount),
        .avl_writedata     (avl_writedata),
        .avl_byteenable    (avl_byteenable),
        .avl_waitrequest   (avl_waitrequest),
        .avl_readdatavalid (avl_readdatavalid),
        .avl_readdata      (avl_readdata),
        .st_idle_q         (l1_st_idle_q),
        .st_stall_q        (st_l1_stall_q),
        .mem_transport_idle(st_mem_transport_idle),
        .mem_rd_slot_staged(mem_rd_slot_staged)
    );

    // ==== The load gather buffer file (§5.2.1) ===========================================
    lsu_gather_file #(
        .LANES       (LANES),
        .WORD_W      (WORD_W),
        .BEAT_LANES  (BEAT_LANES),
        .NUM_WARPS   (NUM_WARPS),
        .WARP_W      (WARP_W),
        .ENTRIES     (ENTRIES),
        .CLIENT_TAG_W(CLIENT_TAG_W)
    ) u_gather (
        .clk        (clk),
        .rst_n      (rst_n),
        .gcl_valid_q(co_gcl_valid_q),
        .gcl_warp_q (co_gcl_warp_q),
        .gcl_entry_q(co_gcl_entry_q),
        .gcl_dest_q (co_gcl_dest_q),
        .gcl_mask_q (co_gcl_mask_q),
        .gb_busy_q  (gf_busy_q),
        .wb_valid_q (l1_wb_valid_q),
        .wb_mask_q  (l1_wb_mask_q),
        .wb_tag_q   (l1_wb_tag_q),
        .wbb_valid_q(l1_wbb_valid_q),
        .wbb_data_q (l1_wbb_data_q),
        .wbb_srv_q  (l1_wbb_srv_q),
        .wbb_ph_oh_q(l1_wbb_ph_oh_q),
        .wbb_last_q (l1_wbb_last_q),
        .wbb_tag_q  (l1_wbb_tag_q),
        .wbr_valid_q(wbr_valid_q),
        .wbr_warp_q (wbr_warp_q),
        .wbr_dest_q (wbr_dest_q),
        .wbr_mask_q (wbr_mask_q),
        .wbr_data_q (wbr_data_q),
        .wbr_accept (wbr_accept),
        .gxd_valid_q(gxd_valid_q),
        .gxd_warp_q (gxd_warp_q)
    );

    // ==== The composed quiescence condition — the node's only logic ======================
    // One term per structure that can hold work. `co_idle_q` can be set while the cache still
    // extracts a retired line request (the coalescer retires at the array's grant), and
    // `gf_busy_q` can be clear while a dropped `x0` buffer's cache traffic is in flight, so
    // neither implies that the cache side is done.
    assign st_idle = !busy_q
                     && (st_fifo_count_q == '0)
                     && co_idle_q
                     && l1_st_idle_q
                     && (gf_busy_q == '0)
                     && !wbr_valid_q;

endmodule
