// l1_cluster: the L1 data cache as one hierarchy node, the controller (`lsu_l1`) wired to
// `l1_tag_array`, `l1_pin_file`, `l1_mshr`, `l1_data_array`, `l1_fill_skid` and, through
// `lsu_mem_cluster`, the external-memory Avalon-MM port.
//
// Spec: §5.3 (and §5.3.1-§5.3.4), §5.6.1 (memory port, kernel-completion condition),
// §4.9.1 (L1 flash invalidate).
// Sim mirror: `L1Cache` (sim/src/timing/cache.cpp) with its `ExternalMemoryInterface`.
//
// The node's only logic is the §5.3.4 two-client arbitration on the transport: a priority
// select on the read slot, an OR of the response pops, and the AND that publishes the cache's
// staging decision. Every schedule and gate lives in `lsu_l1`, every structure in a leaf.
// Three datapaths bypass the controller: fill beats (skid head -> array install port, the
// array's `fill_beat_taken` as the skid's pop), extracted lanes (array `wbb_*` and
// `out_mask_q` / `out_tag_q` -> the gather face), and the external read request (`l1_mshr`
// -> transport, since the id is the MSHR index it just picked). The array command does not
// bypass: it comes off `lsu_l1`'s registered command rank.
//
// Ports:
//   cmd_*                  REGISTERED in from the coalescer (§5.3.3); `cmd_stall`,
//                          `cmd_dtake` COMBINATIONAL back; `cmd_done_q` / `cmd_retry_q` /
//                          `cmd_reason_q` REGISTERED out.
//   wb_*, wbb_*            REGISTERED out to the gather buffer, guaranteed-accept.
//   copy_rd_req_*_q        REGISTERED in from the copy engine, the second read client; the
//                          id is the full transport id. `copy_rd_slot_staged` COMBINATIONAL
//                          back (the yield wire); `cache_rd_req_valid_q` REGISTERED out.
//   copy_resp_*            REGISTERED out (the transport's show-ahead head); `copy_resp_pop`
//                          COMBINATIONAL in, ORed with the cache's pop.
//   copy_fill_beat_*       REGISTERED out, the transport's beat channel broadcast unchanged.
//   avl_*                  `lsu_mem_cluster`'s Avalon-MM master face verbatim.
//   st_*, mem_transport_idle, mem_rd_slot_staged
//                          status out.
//   flash_inv              REGISTERED in (§4.9.1), wired to the tag array.
//
// Parameters (guarded): BEAT_LANES * WORD_W == AVL_DATA_W (a lane beat is a transport beat);
// LANES / BEAT_LANES == LINE_BEATS (an install run pops exactly one line of beats);
// NUM_MSHRS <= MAX_READ_IDS. At the shipped WORD_W and AVL_DATA_W these fix BEAT_LANES at 8.
//
// Input contracts (the copy client owns them):
//   - A copy read request is presented only on a cycle `copy_rd_slot_staged` was low the
//     cycle before; the read slot has no backward wire, so a violation loses the copy read.
//     Checked by `tb_copy_mem_smem_cluster`.
//   - `copy_resp_pop` only for a valid head whose id is in the copy range.
//
// Invariants:
//   1. `copy_rd_slot_staged` equals the term `l1_mshr` flops into `rd_req_valid_q`, so
//      `cache_rd_req_valid_q == $past(copy_rd_slot_staged)`; checked by
//      `tb_copy_mem_smem_cluster`. A change to `l1_mshr`'s staging expression moves this term.
//   2. The two response pops are disjoint by id range (`lsu_l1` skips copy-range heads, the
//      engine pops only those), so their OR is the transport's single pop.
//   3. Fill beats need no mask: `l1_fill_skid`, `l1_mshr` and the copy client each screen
//      their own id range.
module l1_cluster #(
    // Lanes per warp (spec WARP_SIZE) and the lane<->line beat width.
    parameter int unsigned LANES        = 32,
    parameter int unsigned BEAT_LANES   = 8,
    // Direct-mapped sets and the line geometry.
    parameter int unsigned LINES        = 256,
    parameter int unsigned LINE_WORDS   = 32,
    parameter int unsigned WORD_W       = 32,
    // MSHR entries = the L1's share of the transport id space (§5.3.4).
    parameter int unsigned NUM_MSHRS    = lsu_pkg::NUM_MSHRS,
    // Opaque per-command tag (the gather-buffer / warp identity).
    parameter int unsigned CLIENT_TAG_W = 16,
    // The lane<->line port's walk: 1 = §5.3's banked phased walk, 0 = the whole-line port.
    // Passed to `l1_data_array`, which owns its legality guard.
    parameter bit          BANKED       = 1
) (
    input  logic                                 clk,
    input  logic                                 rst_n,

    // ---- §4.9.1 L1 flash invalidate in (REGISTERED, one-cycle pulse) ----
    // Clears the tag array's valid vector; L1 validity is cleared by kernel launch and
    // `GBARRIER` release, never by an ISA operation (§5.3).
    input  logic                                                flash_inv,

    // -----------------------------------------------------------------
    // Coalescer face — command in (§5.3.3's registered command slot)
    // -----------------------------------------------------------------
    input  logic                                 cmd_valid_q,
    input  logic                                 cmd_is_store_q,
    input  logic [lsu_pkg::ADDR_W-$clog2(lsu_pkg::LINE_BYTES)-1:0] cmd_line_addr_q,
    input  logic [lsu_pkg::ADDR_W-$clog2(lsu_pkg::LINE_BYTES)-1:0] cmd_line_addr_lo_q,
    input  logic [lsu_pkg::ADDR_W-$clog2(lsu_pkg::LINE_BYTES)-1:0] cmd_line_addr_hi_q,
    input  logic                                                   cmd_line_sel_q,
    input  logic [1:0]                           cmd_size_q,
    input  logic                                 cmd_signed_q,
    input  logic [LANES-1:0]                     cmd_mask_q,
    input  logic [LANES*$clog2(LINE_WORDS*WORD_W/8)-1:0] cmd_off_q,
    input  logic [CLIENT_TAG_W-1:0]              cmd_tag_q,
    // Store payload, one BEAT_LANES group per cycle (§5.3.3's beat bus): beat 0 stands
    // with the command, `cmd_dtake` starts the walk.
    input  logic [BEAT_LANES*WORD_W-1:0]         cmd_wbeat_q,

    // -----------------------------------------------------------------
    // Copy-engine client face — the second read client of §5.3.4
    // -----------------------------------------------------------------
    // Read request in (REGISTERED), muxed onto the transport's read slot under strict cache
    // priority. `copy_rd_req_id_q` is the full transport id, in the client's range.
    input  logic                                 copy_rd_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]           copy_rd_req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]         copy_rd_req_id_q,

    // Yield wire (COMBINATIONAL backward): the cache staged a read this cycle and holds the
    // slot next cycle. The counterpart of the sim's `next_read_request_staged()`.
    output logic                                 copy_rd_slot_staged,

    // The cache's own claim on the read slot this cycle (REGISTERED). No design consumer;
    // exported so header invariant 1 can be checked.
    output logic                                 cache_rd_req_valid_q,

    // Response head out (REGISTERED, show-ahead) and its pop (COMBINATIONAL backward).
    // `copy_resp_addr_q` has no consumer: the copy client routes a response by id alone.
    output logic                                 copy_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]         copy_resp_id_q,
    output logic [lsu_pkg::ADDR_W-1:0]           copy_resp_addr_q,
    input  logic                                 copy_resp_pop,

    // Fill beats out (REGISTERED, one presentation per beat, guaranteed-accept).
    output logic                                 copy_fill_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]         copy_fill_beat_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] copy_fill_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0]       copy_fill_beat_data_q,

    // COMBINATIONAL backward (asserted = blocking; hold the slot).
    output logic                                 cmd_stall,
    // COMBINATIONAL backward: the presented store's payload is consumed from this cycle on.
    output logic                                 cmd_dtake,

    // -----------------------------------------------------------------
    // Coalescer face — attempt outcome and the gather-buffer writeback
    // -----------------------------------------------------------------
    output logic                                 cmd_done_q,
    output logic                                 cmd_retry_q,
    output logic [1:0]                           cmd_reason_q,

    // Gather completion (REGISTERED): one data-free pulse on the run's last `wbb_*` beat,
    // with the lanes populated and the client tag.
    output logic                                 wb_valid_q,
    output logic [LANES-1:0]                     wb_mask_q,
    output logic [CLIENT_TAG_W-1:0]              wb_tag_q,

    // Gather data, one beat per cycle (REGISTERED, guaranteed-accept): `l1_data_array`'s
    // writeback beat face verbatim.
    output logic                                 wbb_valid_q,
    output logic [BEAT_LANES*WORD_W-1:0]         wbb_data_q,
    output logic [BEAT_LANES-1:0]                wbb_srv_q,
    output logic [LANES/BEAT_LANES-1:0]          wbb_ph_oh_q,
    output logic                                 wbb_last_q,
    output logic [CLIENT_TAG_W-1:0]              wbb_tag_q,

    // -----------------------------------------------------------------
    // Avalon-MM master (see mem_bus_wrapper)
    // -----------------------------------------------------------------
    output logic                                 avl_read,
    output logic                                 avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]           avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0]     avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]       avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]         avl_byteenable,
    input  logic                                 avl_waitrequest,
    input  logic                                 avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]       avl_readdata,

    // -----------------------------------------------------------------
    // Status out
    // -----------------------------------------------------------------
    // §5.6.1's kernel-completion condition, cache side only (no attempt in flight, no MSHR
    // active, no fill staged or installing, no drain pending, no write record held). A
    // consumer wanting the whole condition ANDs it with `mem_transport_idle`.
    output logic                                 st_idle_q,
    output logic [3:0]                           st_stall_q,

    // COMBINATIONAL (`lsu_mem_if`'s `transport_idle`): the transport holds no external-memory
    // transaction; the §5.6.1 condition's transport half.
    output logic                                 mem_transport_idle,

    // COMBINATIONAL from the transport: the shared read slot carries a claim from either
    // client this cycle (§5.3.4). Observability only; the yield reads `copy_rd_slot_staged`.
    output logic                                 mem_rd_slot_staged
);

    localparam int unsigned ADDR_W     = lsu_pkg::ADDR_W;
    localparam int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES;
    localparam int unsigned MEM_ID_W   = lsu_pkg::MEM_ID_W;
    localparam int unsigned LINE_BEATS = lsu_pkg::LINE_BEATS;
    localparam int unsigned AVL_DATA_W = lsu_pkg::AVL_DATA_W;
    localparam int unsigned MAX_IDS    = lsu_pkg::MAX_READ_IDS;

    localparam int unsigned SET_W  = $clog2(LINES);
    localparam int unsigned OFF_W  = $clog2(LINE_WORDS*WORD_W/8);
    localparam int unsigned LADR_W = ADDR_W - $clog2(LINE_BYTES);
    localparam int unsigned TAG_W  = ADDR_W - SET_W - $clog2(LINE_BYTES);
    localparam int unsigned IDX_W  = $clog2(NUM_MSHRS);
    // §5.3.1's request record as the MSHR metadata plane stores it: one control column written
    // whole at allocate, and PAY_COLS store-word columns accessed one BEAT_LANES beat at a time.
    localparam int unsigned META_CTL_W = 2 + 1 + LANES + LANES*OFF_W
                                         + CLIENT_TAG_W;
    localparam int unsigned PAY_BEAT_W = BEAT_LANES * WORD_W;
    localparam int unsigned PAY_COLS   = LANES / BEAT_LANES;

    // Elaboration guards (house static-assert idiom) for the header's parameter relations.
    localparam int BAD_BEAT_W    = ((BEAT_LANES * WORD_W) != AVL_DATA_W) ? 1 : 0;
    localparam int BAD_FILL_RUN  = ((LANES / BEAT_LANES) != LINE_BEATS) ? 1 : 0;
    localparam int BAD_ID_SPACE  = (NUM_MSHRS > MAX_IDS) ? 1 : 0;
    generate
    if (BAD_BEAT_W != 0) begin : g_beat_width_guard
        l1_cluster_lane_beat_must_be_one_transport_beat u_static_assert ();
    end
    if (BAD_FILL_RUN != 0) begin : g_fill_run_guard
        l1_cluster_install_run_must_be_one_line_of_beats u_static_assert ();
    end
    if (BAD_ID_SPACE != 0) begin : g_id_space_guard
        l1_cluster_mshr_count_must_fit_the_transport_id_space u_static_assert ();
    end
    endgenerate

    // ---- controller <-> tag array ------------------------------------------
    logic             tg_cmd_valid;
    logic [SET_W-1:0] tg_cmd_set;
    logic [TAG_W-1:0] tg_cmd_tag;
    logic             tg_ins_valid;
    logic [SET_W-1:0] tg_ins_set;
    logic [TAG_W-1:0] tg_ins_tag;
    logic             tg_lu_valid_q;
    logic             tg_lu_hit_q;
    logic             tg_lu_line_valid_q;
    logic [TAG_W-1:0] tg_lu_rtag_q;
    logic             tg_cmd_stall;

    // ---- controller <-> pin ledger -----------------------------------------
    logic             pin_set_valid_q;
    logic [SET_W-1:0] pin_set_set_q;
    logic             pin_clr_valid_q;
    logic [SET_W-1:0] pin_clr_set_q;
    logic             pin_lu_q_valid;
    logic [SET_W-1:0] pin_lu_q_set;
    logic             pin_lu_valid_q;
    logic             pin_lu_pinned_q;
    logic             pin_fl_q_valid;
    logic [SET_W-1:0] pin_fl_q_set;
    logic             pin_fl_valid_q;
    logic             pin_fl_pinned_q;

    // ---- controller <-> MSHR file -------------------------------------------
    logic              ms_alloc_valid;
    logic [LADR_W-1:0] ms_alloc_line_addr;
    logic [LADR_W-1:0] ms_alloc_line_addr_lo;
    logic [LADR_W-1:0] ms_alloc_line_addr_hi;
    logic              ms_alloc_line_sel;
    logic              ms_alloc_is_store;
    logic [META_CTL_W-1:0] ms_alloc_meta;
    logic                  ms_pay_wr_valid_q;
    logic [$clog2(PAY_COLS)-1:0] ms_pay_wr_beat_q;
    logic [PAY_BEAT_W-1:0] ms_pay_wr_data_q;
    logic              ms_alloc_done_q;
    logic [IDX_W-1:0]  ms_alloc_idx_q;
    logic              ms_alloc_secondary_q;
    logic              ms_rel_valid_q;
    logic [IDX_W-1:0]  ms_rel_idx_q;
    logic              ms_erd_req_valid;
    logic [IDX_W-1:0]  ms_erd_req_idx;
    logic              ms_erd_valid_q;
    logic [LADR_W-1:0] ms_erd_line_addr_q;
    logic              ms_erd_is_store_q;
    logic              ms_erd_secondary_q;
    logic              ms_erd_chained_q;
    logic [META_CTL_W-1:0] ms_erd_meta_q;
    logic              ms_drain_valid_q;
    logic [IDX_W-1:0]  ms_drain_idx_q;
    logic [LADR_W-1:0] ms_drain_line_addr_q;
    logic              ms_drain_is_store_q;
    logic              ms_drain_last_q;
    logic [META_CTL_W-1:0] ms_drain_meta_q;
    logic [IDX_W-1:0]  ms_pay_rd_idx;
    logic [$clog2(PAY_COLS)-1:0] ms_pay_rd_beat;
    logic [PAY_BEAT_W-1:0] ms_pay_rd_data;
    logic [NUM_MSHRS-1:0] ms_fill_ready_q;
    logic [NUM_MSHRS-1:0] ms_active_q;
    logic              ms_alloc_full;
    logic              ms_alloc_merge;
    logic [IDX_W-1:0]  ms_alloc_tail_idx;

    // ---- controller <-> data array ------------------------------------------
    logic                                 ar_valid_q;
    logic [1:0]                           ar_op_q;
    logic                                 ar_compose_only_q;
    logic [1:0]                           ar_size_q;
    logic                                 ar_signed_q;
    logic [LANES-1:0]                     ar_mask_q;
    logic [SET_W-1:0]                     ar_row_q;
    logic [LANES*OFF_W-1:0]               ar_off_q;
    logic [PAY_BEAT_W-1:0]                ar_payload_beat_q;
    logic [CLIENT_TAG_W-1:0]              ar_tag_q;
    logic                                 ar_out_valid_q;
    logic [1:0]                           ar_out_op_q;
    logic                                 ar_tap_valid_q;
    logic [LINE_WORDS*WORD_W-1:0]         ar_tap_data_q;
    logic [LINE_WORDS*WORD_W/8-1:0]       ar_tap_be_q;
    logic                                 ar_tap_last_q;
    logic                                 ar_cmd_stall;

    // ---- fill skid <-> data array (the beat path, controller-free) ----------
    logic                        sk_head_valid_q;
    logic [IDX_W-1:0]            sk_head_idx_q;
    logic [$clog2(LINE_BEATS)-1:0] sk_head_beat_q;
    logic [AVL_DATA_W-1:0]       sk_head_data_q;
    logic                        sk_head_pop;

    // ---- transport: the MSHR's own request, and the muxed slot -------------
    logic                          ms_rd_req_valid_q;
    logic [ADDR_W-1:0]             ms_rd_req_addr_q;
    logic [MEM_ID_W-1:0]           ms_rd_req_id_q;
    logic                          mem_rd_req_valid_q;
    logic [ADDR_W-1:0]             mem_rd_req_addr_q;
    logic [MEM_ID_W-1:0]           mem_rd_req_id_q;
    logic                          l1_rd_resp_pop;
    logic                          mem_wr_req_valid_q;
    logic [ADDR_W-1:0]             mem_wr_req_addr_q;
    logic [lsu_pkg::LINE_W-1:0]    mem_wr_req_data_q;
    logic [LINE_BYTES-1:0]         mem_wr_req_be_q;
    logic                          mem_wr_req_stall;
    logic                          mem_rd_resp_valid_q;
    logic [MEM_ID_W-1:0]           mem_rd_resp_id_q;
    logic [ADDR_W-1:0]             mem_rd_resp_addr_q;
    logic                          mem_rd_resp_pop;
    logic                          mem_fill_beat_valid_q;
    logic [MEM_ID_W-1:0]           mem_fill_beat_id_q;
    logic [$clog2(LINE_BEATS)-1:0] mem_fill_beat_idx_q;
    logic [AVL_DATA_W-1:0]         mem_fill_beat_data_q;

    // ---- controller ---------------------------------------------------------
    lsu_l1 #(
        .LANES       (LANES),
        .BEAT_LANES  (BEAT_LANES),
        .LINES       (LINES),
        .LINE_WORDS  (LINE_WORDS),
        .WORD_W      (WORD_W),
        .ADDR_W      (ADDR_W),
        .LINE_BYTES  (LINE_BYTES),
        .NUM_MSHRS   (NUM_MSHRS),
        .MEM_ID_W    (MEM_ID_W),
        .LINE_BEATS  (LINE_BEATS),
        .CLIENT_TAG_W(CLIENT_TAG_W)
    ) u_ctrl (
        .clk                 (clk),
        .rst_n               (rst_n),
        .cmd_valid_q         (cmd_valid_q),
        .cmd_is_store_q      (cmd_is_store_q),
        .cmd_line_addr_q     (cmd_line_addr_q),
        .cmd_line_addr_lo_q  (cmd_line_addr_lo_q),
        .cmd_line_addr_hi_q  (cmd_line_addr_hi_q),
        .cmd_line_sel_q      (cmd_line_sel_q),
        .cmd_size_q          (cmd_size_q),
        .cmd_signed_q        (cmd_signed_q),
        .cmd_mask_q          (cmd_mask_q),
        .cmd_off_q           (cmd_off_q),
        .cmd_tag_q           (cmd_tag_q),
        .cmd_wbeat_q         (cmd_wbeat_q),
        .cmd_stall           (cmd_stall),
        .cmd_dtake           (cmd_dtake),
        .cmd_done_q          (cmd_done_q),
        .cmd_retry_q         (cmd_retry_q),
        .cmd_reason_q        (cmd_reason_q),
        .gb_valid_q          (wb_valid_q),
        .tg_cmd_valid        (tg_cmd_valid),
        .tg_cmd_set          (tg_cmd_set),
        .tg_cmd_tag          (tg_cmd_tag),
        .tg_ins_valid        (tg_ins_valid),
        .tg_ins_set          (tg_ins_set),
        .tg_ins_tag          (tg_ins_tag),
        .tg_lu_valid_q       (tg_lu_valid_q),
        .tg_lu_hit_q         (tg_lu_hit_q),
        .tg_lu_line_valid_q  (tg_lu_line_valid_q),
        .tg_lu_rtag_q        (tg_lu_rtag_q),
        .tg_cmd_stall        (tg_cmd_stall),
        .pin_set_valid_q     (pin_set_valid_q),
        .pin_set_set_q       (pin_set_set_q),
        .pin_clr_valid_q     (pin_clr_valid_q),
        .pin_clr_set_q       (pin_clr_set_q),
        .pin_lu_q_valid      (pin_lu_q_valid),
        .pin_lu_q_set        (pin_lu_q_set),
        .pin_lu_valid_q      (pin_lu_valid_q),
        .pin_lu_pinned_q     (pin_lu_pinned_q),
        .pin_fl_q_valid      (pin_fl_q_valid),
        .pin_fl_q_set        (pin_fl_q_set),
        .pin_fl_valid_q      (pin_fl_valid_q),
        .pin_fl_pinned_q     (pin_fl_pinned_q),
        .ms_alloc_valid      (ms_alloc_valid),
        .ms_alloc_line_addr  (ms_alloc_line_addr),
        .ms_alloc_line_addr_lo (ms_alloc_line_addr_lo),
        .ms_alloc_line_addr_hi (ms_alloc_line_addr_hi),
        .ms_alloc_line_sel   (ms_alloc_line_sel),
        .ms_alloc_is_store   (ms_alloc_is_store),
        .ms_alloc_meta       (ms_alloc_meta),
        .ms_pay_wr_valid_q   (ms_pay_wr_valid_q),
        .ms_pay_wr_beat_q    (ms_pay_wr_beat_q),
        .ms_pay_wr_data_q    (ms_pay_wr_data_q),
        .ms_alloc_done_q     (ms_alloc_done_q),
        .ms_alloc_idx_q      (ms_alloc_idx_q),
        .ms_alloc_secondary_q(ms_alloc_secondary_q),
        .ms_rel_valid_q      (ms_rel_valid_q),
        .ms_rel_idx_q        (ms_rel_idx_q),
        .ms_erd_req_valid    (ms_erd_req_valid),
        .ms_erd_req_idx      (ms_erd_req_idx),
        .ms_erd_valid_q      (ms_erd_valid_q),
        .ms_erd_line_addr_q  (ms_erd_line_addr_q),
        .ms_erd_is_store_q   (ms_erd_is_store_q),
        .ms_erd_secondary_q  (ms_erd_secondary_q),
        .ms_erd_chained_q    (ms_erd_chained_q),
        .ms_erd_meta_q       (ms_erd_meta_q),
        .ms_drain_valid_q    (ms_drain_valid_q),
        .ms_drain_idx_q      (ms_drain_idx_q),
        .ms_drain_line_addr_q(ms_drain_line_addr_q),
        .ms_drain_is_store_q (ms_drain_is_store_q),
        .ms_drain_last_q     (ms_drain_last_q),
        .ms_drain_meta_q     (ms_drain_meta_q),
        .ms_pay_rd_idx       (ms_pay_rd_idx),
        .ms_pay_rd_beat      (ms_pay_rd_beat),
        .ms_pay_rd_data      (ms_pay_rd_data),
        .ms_fill_ready_q     (ms_fill_ready_q),
        .ms_active_q         (ms_active_q),
        .ms_alloc_full       (ms_alloc_full),
        .ms_alloc_merge      (ms_alloc_merge),
        .ms_alloc_tail_idx   (ms_alloc_tail_idx),
        .ar_valid_q          (ar_valid_q),
        .ar_op_q             (ar_op_q),
        .ar_compose_only_q   (ar_compose_only_q),
        .ar_size_q           (ar_size_q),
        .ar_signed_q         (ar_signed_q),
        .ar_mask_q           (ar_mask_q),
        .ar_row_q            (ar_row_q),
        .ar_off_q            (ar_off_q),
        .ar_payload_beat_q   (ar_payload_beat_q),
        .ar_tag_q            (ar_tag_q),
        .ar_out_valid_q      (ar_out_valid_q),
        .ar_out_op_q         (ar_out_op_q),
        .ar_tap_valid_q      (ar_tap_valid_q),
        .ar_tap_data_q       (ar_tap_data_q),
        .ar_tap_be_q         (ar_tap_be_q),
        .ar_tap_last_q       (ar_tap_last_q),
        .ar_cmd_stall        (ar_cmd_stall),
        .sk_head_valid_q     (sk_head_valid_q),
        .sk_head_idx_q       (sk_head_idx_q),
        .sk_head_beat_q      (sk_head_beat_q),
        .mem_rd_resp_valid_q (mem_rd_resp_valid_q),
        .mem_rd_resp_id_q    (mem_rd_resp_id_q),
        .mem_rd_resp_addr_q  (mem_rd_resp_addr_q),
        .mem_rd_resp_pop     (l1_rd_resp_pop),
        .mem_wr_req_valid_q  (mem_wr_req_valid_q),
        .mem_wr_req_addr_q   (mem_wr_req_addr_q),
        .mem_wr_req_data_q   (mem_wr_req_data_q),
        .mem_wr_req_be_q     (mem_wr_req_be_q),
        .mem_wr_req_stall    (mem_wr_req_stall),
        .st_idle_q           (st_idle_q),
        .st_stall_q          (st_stall_q)
    );

    // ---- leaves -------------------------------------------------------------
    l1_tag_array #(
        .ADDR_W    (ADDR_W),
        .LINES     (LINES),
        .LINE_BYTES(LINE_BYTES)
    ) u_tags (
        .clk            (clk),
        .rst_n          (rst_n),
        .flash_inv      (flash_inv),
        .cmd_valid_q    (tg_cmd_valid),
        .cmd_set_q      (tg_cmd_set),
        .cmd_tag_q      (tg_cmd_tag),
        .ins_valid_q    (tg_ins_valid),
        .ins_set_q      (tg_ins_set),
        .ins_tag_q      (tg_ins_tag),
        .lu_valid_q     (tg_lu_valid_q),
        .lu_hit_q       (tg_lu_hit_q),
        .lu_line_valid_q(tg_lu_line_valid_q),
        .lu_rtag_q      (tg_lu_rtag_q),
        .cmd_stall      (tg_cmd_stall)
    );

    l1_pin_file #(
        .LINES(LINES)
    ) u_pins (
        .clk             (clk),
        .rst_n           (rst_n),
        .cpin_set_valid_q(pin_set_valid_q),
        .cpin_set_set_q  (pin_set_set_q),
        .cpin_clr_valid_q(pin_clr_valid_q),
        .cpin_clr_set_q  (pin_clr_set_q),
        .lu_q_valid_q    (pin_lu_q_valid),
        .lu_q_set_q      (pin_lu_q_set),
        .lu_pin_valid_q  (pin_lu_valid_q),
        .lu_pinned_q     (pin_lu_pinned_q),
        .fl_q_valid_q    (pin_fl_q_valid),
        .fl_q_set_q      (pin_fl_q_set),
        .fl_pin_valid_q  (pin_fl_valid_q),
        .fl_pinned_q     (pin_fl_pinned_q)
    );

    l1_mshr #(
        .NUM_MSHRS (NUM_MSHRS),
        .ADDR_W    (ADDR_W),
        .LINE_BYTES(LINE_BYTES),
        .MEM_ID_W  (MEM_ID_W),
        .LINE_BEATS(LINE_BEATS),
        .META_CTL_W(META_CTL_W),
        .PAY_BEAT_W(PAY_BEAT_W),
        .PAY_COLS  (PAY_COLS)
    ) u_mshr (
        .clk               (clk),
        .rst_n             (rst_n),
        .alloc_valid_q     (ms_alloc_valid),
        .alloc_line_addr_q (ms_alloc_line_addr),
        .alloc_line_addr_lo_q (ms_alloc_line_addr_lo),
        .alloc_line_addr_hi_q (ms_alloc_line_addr_hi),
        .alloc_line_sel_q  (ms_alloc_line_sel),
        .alloc_is_store_q  (ms_alloc_is_store),
        .alloc_meta_q      (ms_alloc_meta),
        .pay_wr_valid_q    (ms_pay_wr_valid_q),
        .pay_wr_beat_q     (ms_pay_wr_beat_q),
        .pay_wr_data_q     (ms_pay_wr_data_q),
        .alloc_done_q      (ms_alloc_done_q),
        .alloc_idx_q       (ms_alloc_idx_q),
        .alloc_secondary_q (ms_alloc_secondary_q),
        .rel_valid_q       (ms_rel_valid_q),
        .rel_idx_q         (ms_rel_idx_q),
        .erd_req_valid_q   (ms_erd_req_valid),
        .erd_req_idx_q     (ms_erd_req_idx),
        .erd_valid_q       (ms_erd_valid_q),
        .erd_line_addr_q   (ms_erd_line_addr_q),
        .erd_is_store_q    (ms_erd_is_store_q),
        .erd_secondary_q   (ms_erd_secondary_q),
        .erd_chained_q     (ms_erd_chained_q),
        .erd_meta_q        (ms_erd_meta_q),
        .drain_valid_q     (ms_drain_valid_q),
        .drain_idx_q       (ms_drain_idx_q),
        .drain_line_addr_q (ms_drain_line_addr_q),
        .drain_is_store_q  (ms_drain_is_store_q),
        .drain_last_q      (ms_drain_last_q),
        .drain_meta_q      (ms_drain_meta_q),
        .pay_rd_idx        (ms_pay_rd_idx),
        .pay_rd_beat       (ms_pay_rd_beat),
        .pay_rd_data       (ms_pay_rd_data),
        .fill_ready_q      (ms_fill_ready_q),
        .active_q          (ms_active_q),
        .alloc_full        (ms_alloc_full),
        .alloc_merge       (ms_alloc_merge),
        .alloc_tail_idx    (ms_alloc_tail_idx),
        // Straight to the transport: the read id is the MSHR index just picked (§5.3.4).
        .rd_req_valid_q    (ms_rd_req_valid_q),
        .rd_req_addr_q     (ms_rd_req_addr_q),
        .rd_req_id_q       (ms_rd_req_id_q),
        .fill_beat_valid_q (mem_fill_beat_valid_q),
        .fill_beat_id_q    (mem_fill_beat_id_q),
        .fill_beat_idx_q   (mem_fill_beat_idx_q)
    );

    l1_data_array #(
        .LANES     (LANES),
        .BEAT_LANES(BEAT_LANES),
        .LINES     (LINES),
        .LINE_WORDS(LINE_WORDS),
        .WORD_W    (WORD_W),
        .TAG_W     (CLIENT_TAG_W),
        .BANKED    (BANKED)
    ) u_array (
        .clk               (clk),
        .rst_n             (rst_n),
        .cmd_valid_q       (ar_valid_q),
        .cmd_op_q          (ar_op_q),
        .cmd_compose_only_q(ar_compose_only_q),
        .cmd_size_q        (ar_size_q),
        .cmd_signed_q      (ar_signed_q),
        .cmd_mask_q        (ar_mask_q),
        .cmd_row_q         (ar_row_q),
        .cmd_off_q         (ar_off_q),
        .cmd_payload_beat_q(ar_payload_beat_q),
        .cmd_tag_q         (ar_tag_q),
        // Fill beat path: skid head in, its pop out; neither crosses the controller.
        .fill_beat_data_q  (sk_head_data_q),
        .out_valid_q       (ar_out_valid_q),
        .out_op_q          (ar_out_op_q),
        .out_mask_q        (wb_mask_q),
        .out_tag_q         (wb_tag_q),
        .wbb_valid_q       (wbb_valid_q),
        .wbb_data_q        (wbb_data_q),
        .wbb_srv_q         (wbb_srv_q),
        .wbb_ph_oh_q       (wbb_ph_oh_q),
        .wbb_last_q        (wbb_last_q),
        .wbb_tag_q         (wbb_tag_q),
        .tap_valid_q       (ar_tap_valid_q),
        .tap_data_q        (ar_tap_data_q),
        .tap_be_q          (ar_tap_be_q),
        .tap_last_q        (ar_tap_last_q),
        .fill_beat_taken   (sk_head_pop),
        .cmd_stall         (ar_cmd_stall)
    );

    l1_fill_skid #(
        .NUM_MSHRS (NUM_MSHRS),
        .MEM_ID_W  (MEM_ID_W),
        .LINE_BEATS(LINE_BEATS),
        .DATA_W    (AVL_DATA_W)
    ) u_skid (
        .clk              (clk),
        .rst_n            (rst_n),
        .fill_beat_valid_q(mem_fill_beat_valid_q),
        .fill_beat_id_q   (mem_fill_beat_id_q),
        .fill_beat_idx_q  (mem_fill_beat_idx_q),
        .fill_beat_data_q (mem_fill_beat_data_q),
        .head_valid_q     (sk_head_valid_q),
        .head_idx_q       (sk_head_idx_q),
        .head_beat_q      (sk_head_beat_q),
        .head_data_q      (sk_head_data_q),
        .head_pop         (sk_head_pop)
    );

    // ---- §5.3.4 two-client arbitration ---------------------------------------
    // Strict cache priority on the read slot. The copy arm never loses under the yield
    // contract; the priority mux makes a violation lose the copy read, not corrupt an address.
    assign mem_rd_req_valid_q = ms_rd_req_valid_q || copy_rd_req_valid_q;
    assign mem_rd_req_addr_q  = ms_rd_req_valid_q ? ms_rd_req_addr_q
                                                  : copy_rd_req_addr_q;
    assign mem_rd_req_id_q    = ms_rd_req_valid_q ? ms_rd_req_id_q
                                                  : copy_rd_req_id_q;

    // Yield wire: the term `l1_mshr` flops into `rd_req_valid_q` (`alloc_valid_q && !tail_hit`);
    // a client that reads it low this cycle owns the slot next cycle (header invariant 1).
    assign copy_rd_slot_staged  = ms_alloc_valid && !ms_alloc_merge;
    assign cache_rd_req_valid_q = ms_rd_req_valid_q;

    // The response head is broadcast; the two pops are disjoint by id range.
    assign copy_resp_valid_q = mem_rd_resp_valid_q;
    assign copy_resp_id_q    = mem_rd_resp_id_q;
    assign copy_resp_addr_q  = mem_rd_resp_addr_q;
    assign mem_rd_resp_pop   = l1_rd_resp_pop || copy_resp_pop;

    // The beat channel is broadcast unchanged; every consumer screens its own ids.
    assign copy_fill_beat_valid_q = mem_fill_beat_valid_q;
    assign copy_fill_beat_id_q    = mem_fill_beat_id_q;
    assign copy_fill_beat_idx_q   = mem_fill_beat_idx_q;
    assign copy_fill_beat_data_q  = mem_fill_beat_data_q;

    lsu_mem_cluster u_mem (
        .clk               (clk),
        .rst_n             (rst_n),
        .rd_req_valid_q    (mem_rd_req_valid_q),
        .rd_req_addr_q     (mem_rd_req_addr_q),
        .rd_req_id_q       (mem_rd_req_id_q),
        .rd_slot_staged    (mem_rd_slot_staged),
        .wr_req_valid_q    (mem_wr_req_valid_q),
        .wr_req_addr_q     (mem_wr_req_addr_q),
        .wr_req_data_q     (mem_wr_req_data_q),
        .wr_req_be_q       (mem_wr_req_be_q),
        .wr_req_stall      (mem_wr_req_stall),
        .rd_resp_valid_q   (mem_rd_resp_valid_q),
        .rd_resp_id_q      (mem_rd_resp_id_q),
        .rd_resp_addr_q    (mem_rd_resp_addr_q),
        .rd_resp_pop       (mem_rd_resp_pop),
        .fill_beat_valid_q (mem_fill_beat_valid_q),
        .fill_beat_id_q    (mem_fill_beat_id_q),
        .fill_beat_idx_q   (mem_fill_beat_idx_q),
        .fill_beat_data_q  (mem_fill_beat_data_q),
        .avl_read          (avl_read),
        .avl_write         (avl_write),
        .avl_address       (avl_address),
        .avl_burstcount    (avl_burstcount),
        .avl_writedata     (avl_writedata),
        .avl_byteenable    (avl_byteenable),
        .avl_waitrequest   (avl_waitrequest),
        .avl_readdatavalid (avl_readdatavalid),
        .avl_readdata      (avl_readdata),
        .transport_idle    (mem_transport_idle)
    );

endmodule
