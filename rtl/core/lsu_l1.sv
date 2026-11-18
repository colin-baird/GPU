// lsu_l1 — the L1 data cache controller: it sequences the §5.3 flows (read hit and miss, write
// hit, written-around and chained write miss, fill install, chain drain, pinning) and arbitrates
// the shared lane<->line port FILL > drain > HIT, holding no array storage of its own.
// Siblings: l1_tag_array, l1_pin_file, l1_mshr, l1_data_array, l1_fill_skid, lsu_mem_cluster.
//
// Spec: §5.2.1, §5.3, §5.3.1, §5.3.2, §5.3.3, §5.3.4, §5.4, §5.6.1.
// Sim mirror: `L1Cache` (sim/src/timing/cache.cpp): process_load, process_store,
// handle_responses, grant_fill_install, drain_chain_head; schedule = cache.h's L1_* constants.
//
// Port groups:
//   cmd_* in      REGISTERED forward from lsu_coalescer; fields held while cmd_stall, valid
//                 falls the cycle after acceptance; the slot is the only copy (§5.3.3).
//   cmd_stall, cmd_dtake   COMBINATIONAL backward to the coalescer.
//   cmd_done_q / cmd_retry_q / cmd_reason_q   REGISTERED forward, one pulse per attempt.
//   tg_*, pin_*, ms_*   driven from own flops, sibling *_q outputs or client-slot slices,
//                 qualified only by valid and priority logic; ms_alloc_full, ms_alloc_merge,
//                 ms_alloc_tail_idx, ms_pay_rd_idx and ms_pay_rd_data are COMBINATIONAL.
//   ar_* out      REGISTERED forward from the array command rank; ar_cmd_stall (COMBINATIONAL
//                 backward) drives enables and pulses; rank operands never depend on it.
//   ar_payload_beat_q   2:1 of settled sources on the array's grant-relative beat schedule.
//   sk_*          fill-skid head observation only.
//   mem_rd_resp_* metadata popped for ids in this cache's range (§5.3.4).
//   mem_wr_req_*  REGISTERED forward: the head record slot; mem_wr_req_stall COMBINATIONAL.
//   gb_valid_q, st_*   REGISTERED forward.
//
// Parameters: LINES and NUM_MSHRS powers of two; LANES == LINE_WORDS; BEATS = LANES/BEAT_LANES
// a power of two >= 2 and equal to LINE_BEATS; MEM_ID_W > $clog2(NUM_MSHRS). All guarded.
//
// Invariants:
//   1. One client command in flight: cmd_stall = busy_q || tg_cmd_stall.
//   2. Served directly only if the tag hits and no same-line chain is live (§5.4).
//   3. A retry has two causes, LINE_PINNED and TAG_STALE; resource waits hold in place.
//   4. An install's window is covered without a gap: tag cmd_stall, same-row interlock, stale_q.
//   5. A presentation in the array command rank is never re-decided or abandoned.
//   6. One fill at a time; its tag install lands on the install's completion cycle (§5.3).
//   7. An MSHR entry is released one cycle after its own drain's grant.
//   8. A pin set and a pin clear are never presented on one cycle.
//   9. A chain's pin is never cleared while the chain has an undrained member.
//  10. At most two write records are reserved; each reaches the transport in grant order.
//  11. A same-line miss allocate waits while a record the transport cannot see names its line.
//  12. st_idle_q is the cache-side half of §5.6.1 idle; lsu_mem_if's transport_idle is the other.
//
// Design note: resources/rtl_units/lsu_l1.md
module lsu_l1 #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES        = 32,
    // Lanes carried per lane<->line beat; BEATS = LANES / BEAT_LANES.
    parameter int unsigned BEAT_LANES   = 8,
    // Direct-mapped sets and the line geometry.
    parameter int unsigned LINES        = 256,
    parameter int unsigned LINE_WORDS   = 32,
    parameter int unsigned WORD_W       = 32,
    parameter int unsigned ADDR_W       = lsu_pkg::ADDR_W,
    parameter int unsigned LINE_BYTES   = lsu_pkg::LINE_BYTES,
    // MSHR entries = the L1's transport read ids (§5.3.4).
    parameter int unsigned NUM_MSHRS    = lsu_pkg::NUM_MSHRS,
    parameter int unsigned MEM_ID_W     = lsu_pkg::MEM_ID_W,
    // Beats a fetched line returns in (§5.6.1).
    parameter int unsigned LINE_BEATS   = lsu_pkg::LINE_BEATS,
    // Opaque per-command tag: the gather-buffer / warp identity the writeback
    // is routed by. Carried through untouched.
    parameter int unsigned CLIENT_TAG_W = 16
) (
    input  logic                                 clk,
    input  logic                                 rst_n,

    // -----------------------------------------------------------------
    // Client face — command in (§5.3.3's registered command slot)
    // -----------------------------------------------------------------
    // REGISTERED forward (lsu_coalescer's flops, §5.3.3). Fields are held from presentation
    // through the outcome pulse; cmd_valid_q falls the cycle after acceptance.
    input  logic                                 cmd_valid_q,
    input  logic                                 cmd_is_store_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_q,
    // The coalescer's two slot lines and its seat, unmuxed (see lsu_coalescer's
    // cmd_line_addr_lo_q): the live compares run on both and the seat selects the verdict.
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_lo_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_hi_q,
    input  logic                                 cmd_line_sel_q,
    input  logic [1:0]                           cmd_size_q,
    input  logic                                 cmd_signed_q,
    input  logic [LANES-1:0]                     cmd_mask_q,
    input  logic [LANES*$clog2(LINE_WORDS*WORD_W/8)-1:0] cmd_off_q,
    input  logic [CLIENT_TAG_W-1:0]              cmd_tag_q,

    // The store payload, one BEAT_LANES-wide beat per cycle: beat 0 stands while the command is
    // presented, and beat p stands during cycle dtake+p.
    input  logic [BEAT_LANES*WORD_W-1:0]         cmd_wbeat_q,

    // COMBINATIONAL backward (producer = this module, consumer = the
    // coalescer; asserted = blocking, so the slot must be held).
    output logic                                 cmd_stall,

    // COMBINATIONAL backward (producer = this module, consumer = the
    // coalescer). One pulse on the cycle a presented STORE's payload starts
    // being consumed — its array grant, or its chained-miss allocate.
    output logic                                 cmd_dtake,

    // -----------------------------------------------------------------
    // Client face — attempt outcome out
    // -----------------------------------------------------------------
    // REGISTERED forward, one pulse per resolved attempt. `cmd_retry_q` = the
    // producer must re-present the same command (LINE_PINNED / TAG_STALE);
    // otherwise the command is retired.
    output logic                                 cmd_done_q,
    output logic                                 cmd_retry_q,
    output logic [1:0]                           cmd_reason_q,

    // -----------------------------------------------------------------
    // Client face — gather-buffer writeback qualification
    // -----------------------------------------------------------------
    // The extraction's valid, on `l1_data_array`'s own result schedule: its
    // `out_valid_q` qualified by `out_op_q == GATHER`, both flop outputs. The
    // data, mask and tag travel from the array to the gather buffers directly
    // (they never enter this module).
    output logic                                 gb_valid_q,

    // -----------------------------------------------------------------
    // l1_tag_array face
    // -----------------------------------------------------------------
    output logic                                 tg_cmd_valid,
    output logic [$clog2(LINES)-1:0]             tg_cmd_set,
    output logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0] tg_cmd_tag,
    output logic                                 tg_ins_valid,
    output logic [$clog2(LINES)-1:0]             tg_ins_set,
    output logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0] tg_ins_tag,
    input  logic                                 tg_lu_valid_q,
    input  logic                                 tg_lu_hit_q,
    input  logic                                 tg_lu_line_valid_q,
    input  logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0] tg_lu_rtag_q,
    input  logic                                 tg_cmd_stall,

    // -----------------------------------------------------------------
    // l1_pin_file face
    // -----------------------------------------------------------------
    output logic                                 pin_set_valid_q,
    output logic [$clog2(LINES)-1:0]             pin_set_set_q,
    output logic                                 pin_clr_valid_q,
    output logic [$clog2(LINES)-1:0]             pin_clr_set_q,
    output logic                                 pin_lu_q_valid,
    output logic [$clog2(LINES)-1:0]             pin_lu_q_set,
    input  logic                                 pin_lu_valid_q,
    input  logic                                 pin_lu_pinned_q,
    output logic                                 pin_fl_q_valid,
    output logic [$clog2(LINES)-1:0]             pin_fl_q_set,
    input  logic                                 pin_fl_valid_q,
    input  logic                                 pin_fl_pinned_q,

    // -----------------------------------------------------------------
    // l1_mshr face
    // -----------------------------------------------------------------
    output logic                                 ms_alloc_valid,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_alloc_line_addr,
    // The same line, unmuxed, for the MSHR's merge scan (the pair and seat
    // above, passed through): the scan compares both and selects.
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_alloc_line_addr_lo,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_alloc_line_addr_hi,
    output logic                                 ms_alloc_line_sel,
    output logic                                 ms_alloc_is_store,
    // The CONTROL column only (§5.3.1's request record minus the store words).
    output logic [2+1+LANES+LANES*$clog2(LINE_WORDS*WORD_W/8)
                  +CLIENT_TAG_W-1:0]             ms_alloc_meta,
    // The payload columns, one beat group per cycle over the four cycles after
    // a chained STORE secondary's allocate. A load allocate never drives it.
    output logic                                 ms_pay_wr_valid_q,
    output logic [$clog2(LANES/BEAT_LANES)-1:0]  ms_pay_wr_beat_q,
    output logic [BEAT_LANES*WORD_W-1:0]         ms_pay_wr_data_q,
    input  logic                                 ms_alloc_done_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]         ms_alloc_idx_q,
    input  logic                                 ms_alloc_secondary_q,
    output logic                                 ms_rel_valid_q,
    output logic [$clog2(NUM_MSHRS)-1:0]         ms_rel_idx_q,
    output logic                                 ms_erd_req_valid,
    output logic [$clog2(NUM_MSHRS)-1:0]         ms_erd_req_idx,
    input  logic                                 ms_erd_valid_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_erd_line_addr_q,
    input  logic                                 ms_erd_is_store_q,
    input  logic                                 ms_erd_secondary_q,
    input  logic                                 ms_erd_chained_q,
    input  logic [2+1+LANES+LANES*$clog2(LINE_WORDS*WORD_W/8)
                  +CLIENT_TAG_W-1:0]             ms_erd_meta_q,
    input  logic                                 ms_drain_valid_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]         ms_drain_idx_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_drain_line_addr_q,
    input  logic                                 ms_drain_is_store_q,
    input  logic                                 ms_drain_last_q,
    input  logic [2+1+LANES+LANES*$clog2(LINE_WORDS*WORD_W/8)
                  +CLIENT_TAG_W-1:0]             ms_drain_meta_q,
    // The drained entry's payload columns, one beat per cycle; not REGISTERED forward. The
    // address is a combinational select of flops (the index the rank captured, then pay_idx_q),
    // never the live drain candidate; ms_pay_rd_data is l1_mshr's asynchronous LUTRAM read,
    // captured by the array the same cycle. Outside a replay nothing reads the data.
    output logic [$clog2(NUM_MSHRS)-1:0]         ms_pay_rd_idx,
    output logic [$clog2(LANES/BEAT_LANES)-1:0]  ms_pay_rd_beat,
    input  logic [BEAT_LANES*WORD_W-1:0]         ms_pay_rd_data,
    input  logic [NUM_MSHRS-1:0]                 ms_fill_ready_q,
    input  logic [NUM_MSHRS-1:0]                 ms_active_q,
    input  logic                                 ms_alloc_full,
    // COMBINATIONAL interrogation: the presented line matches a valid entry, so an allocate
    // would merge as a secondary (§5.3.1): a same-line chain still holds undrained members.
    // It forks a store miss between chaining and writing around and keeps a resident access
    // off the direct path (§5.4). The disposition registers it (act_merge_q); the act reads it
    // live only to refuse a disposition the chain has outlived.
    input  logic                                 ms_alloc_merge,
    // COMBINATIONAL companion of `ms_alloc_merge`: WHICH entry that allocate
    // would link onto. It is what makes the chain-growth verdict below an
    // index equality instead of a line-address compare.
    input  logic [$clog2(NUM_MSHRS)-1:0]         ms_alloc_tail_idx,

    // -----------------------------------------------------------------
    // l1_data_array face
    // -----------------------------------------------------------------
    // REGISTERED forward: the command fields are the array command rank's flop outputs; the
    // arbitration and the operand mux run one cycle earlier, into the rank. The payload beat
    // pin is the one exception.
    output logic                                 ar_valid_q,
    output logic [1:0]                           ar_op_q,
    output logic                                 ar_compose_only_q,
    output logic [1:0]                           ar_size_q,
    output logic                                 ar_signed_q,
    output logic [LANES-1:0]                     ar_mask_q,
    output logic [$clog2(LINES)-1:0]             ar_row_q,
    output logic [LANES*$clog2(LINE_WORDS*WORD_W/8)-1:0] ar_off_q,
    output logic [CLIENT_TAG_W-1:0]              ar_tag_q,
    // The payload beat pin, not a rank field: a 2:1 between the client's beat bus and the
    // drained entry's payload column, beat p during grant+p. Both sources are settled for the
    // whole cycle.
    output logic [BEAT_LANES*WORD_W-1:0]         ar_payload_beat_q,
    input  logic                                 ar_out_valid_q,
    input  logic [1:0]                           ar_out_op_q,
    input  logic                                 ar_tap_valid_q,
    input  logic [LINE_WORDS*WORD_W-1:0]         ar_tap_data_q,
    input  logic [LINE_WORDS*WORD_W/8-1:0]       ar_tap_be_q,
    // The array's end-of-run marker, coincident with the last `ar_tap_valid_q`
    // pulse of a scatter. It is what closes the write-through record, so this
    // module holds no beat arithmetic of its own for the tap run.
    input  logic                                 ar_tap_last_q,
    input  logic                                 ar_cmd_stall,

    // -----------------------------------------------------------------
    // l1_fill_skid face (head observation only — the beats themselves go
    // straight to the array, and the array's `fill_beat_taken` is the pop)
    // -----------------------------------------------------------------
    input  logic                                 sk_head_valid_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]         sk_head_idx_q,
    input  logic [$clog2(LINE_BEATS)-1:0]        sk_head_beat_q,

    // -----------------------------------------------------------------
    // lsu_mem_cluster face — response metadata and the write slot
    // -----------------------------------------------------------------
    input  logic                                 mem_rd_resp_valid_q,
    input  logic [MEM_ID_W-1:0]                  mem_rd_resp_id_q,
    input  logic [ADDR_W-1:0]                    mem_rd_resp_addr_q,
    output logic                                 mem_rd_resp_pop,
    output logic                                 mem_wr_req_valid_q,
    output logic [ADDR_W-1:0]                    mem_wr_req_addr_q,
    output logic [LINE_WORDS*WORD_W-1:0]         mem_wr_req_data_q,
    output logic [LINE_WORDS*WORD_W/8-1:0]       mem_wr_req_be_q,
    input  logic                                 mem_wr_req_stall,

    // -----------------------------------------------------------------
    // Status out (REGISTERED forward, observability)
    // -----------------------------------------------------------------
    // §5.6.1's completion condition, cache side only: no attempt in flight, no MSHR active, no
    // fill staged or installing, no drain pending, no write record held.
    output logic                                 st_idle_q,
    // Per-cycle stall attribution for the §5.3 counters:
    //   [0] PORT_BUSY   [1] MSHR_FULL   [2] WRITE_BUFFER_FULL
    //   [3] the §5.3 fill/lookup command refusal
    output logic [3:0]                           st_stall_q
);

    // ---- geometry -----------------------------------------------------------
    localparam int unsigned SET_W     = $clog2(LINES);
    localparam int unsigned OFF_W     = $clog2(LINE_WORDS*WORD_W/8);
    localparam int unsigned LADR_W    = ADDR_W - $clog2(LINE_BYTES);
    localparam int unsigned TAG_W     = ADDR_W - SET_W - $clog2(LINE_BYTES);
    localparam int unsigned IDX_W     = $clog2(NUM_MSHRS);
    localparam int unsigned BEATS     = LANES / BEAT_LANES;
    localparam int unsigned LINE_BE_W = LINE_WORDS * WORD_W / 8;
    localparam int unsigned BOFF_W    = $clog2(LINE_BYTES);

    // The MSHR request record's control column. The layout is this module's and l1_mshr stores
    // it untouched (§5.3.1); offsets ascend from bit 0. Store words travel separately, one
    // BEAT_LANES-wide payload column per beat.
    localparam int unsigned M_TAG      = 0;
    localparam int unsigned M_OFF      = M_TAG  + CLIENT_TAG_W;
    localparam int unsigned M_MASK     = M_OFF  + LANES*OFF_W;
    localparam int unsigned M_SGN      = M_MASK + LANES;
    localparam int unsigned M_SIZE     = M_SGN  + 1;
    localparam int unsigned META_CTL_W = M_SIZE + 2;

    // The payload beat pointer. One phase group of store words — BEAT_LANES *
    // WORD_W bits, the quantity every consumer of a store's payload takes per
    // cycle — is named by PCOL_W bits of column index.
    localparam int unsigned PCOL_W     = $clog2(BEATS);
    localparam logic [PCOL_W-1:0] PCOL_ONE  = {{(PCOL_W-1){1'b0}}, 1'b1};
    localparam int unsigned BEATS_M1       = BEATS - 1;
    localparam logic [PCOL_W-1:0] PCOL_LAST = BEATS_M1[PCOL_W-1:0];

    // l1_data_array's operation encoding, restated from its localparams; keep the two in sync.
    localparam logic [1:0] OP_GATHER  = 2'd0;
    localparam logic [1:0] OP_SCATTER = 2'd1;
    localparam logic [1:0] OP_FILL    = 2'd2;

    // Attempt outcomes on the client response channel.
    localparam logic [1:0] RSN_OK     = 2'd0;
    localparam logic [1:0] RSN_PINNED = 2'd1;
    localparam logic [1:0] RSN_STALE  = 2'd2;

    // Elaboration guards: a violated guard instantiates a nonexistent module named for it.
    localparam int BAD_LINES      = ((1 << SET_W) != LINES) ? 1 : 0;
    localparam int BAD_BEAT_LANES = (((LANES % BEAT_LANES) != 0)
                                     || (BEAT_LANES == 0)) ? 1 : 0;
    localparam int BAD_LANE_WORDS = (LANES != LINE_WORDS) ? 1 : 0;
    localparam int BAD_LINE_BYTES = ((LINE_WORDS*WORD_W/8) != LINE_BYTES)
                                    ? 1 : 0;
    localparam int BAD_FILL_RUN   = (BEATS != LINE_BEATS) ? 1 : 0;
    localparam int BAD_MSHR_COUNT = ((1 << IDX_W) != NUM_MSHRS) ? 1 : 0;
    localparam int BAD_ID_WIDTH   = (MEM_ID_W < IDX_W + 1) ? 1 : 0;
    // The payload beat pointer counts phases, so BEATS must be a power of two of at least two.
    localparam int BAD_BEAT_COUNT = (((1 << PCOL_W) != BEATS)
                                     || (BEATS < 2)) ? 1 : 0;
    generate
    if (BAD_LINES != 0) begin : g_lines_guard
        lsu_l1_lines_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_BEAT_LANES != 0) begin : g_beat_lanes_guard
        lsu_l1_beat_lanes_must_divide_the_lane_count u_static_assert ();
    end
    if (BAD_LANE_WORDS != 0) begin : g_lane_words_guard
        lsu_l1_lane_count_must_equal_the_line_word_count u_static_assert ();
    end
    if (BAD_LINE_BYTES != 0) begin : g_line_bytes_guard
        lsu_l1_line_geometry_must_agree_with_the_line_byte_count u_static_assert ();
    end
    // BEATS constrains only the install: a fill walks the identity presence pattern, so it runs
    // exactly BEATS beats and pops one transport line. A client operation's occupancy N (§5.3)
    // is not counted anywhere in this module.
    if (BAD_FILL_RUN != 0) begin : g_fill_run_guard
        lsu_l1_install_beat_run_must_equal_the_transport_line_beats u_static_assert ();
    end
    if (BAD_MSHR_COUNT != 0) begin : g_mshr_count_guard
        lsu_l1_mshr_count_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_ID_WIDTH != 0) begin : g_id_width_guard
        lsu_l1_transport_id_must_be_wider_than_the_mshr_index u_static_assert ();
    end
    if (BAD_BEAT_COUNT != 0) begin : g_beat_count_guard
        lsu_l1_phase_count_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    endgenerate

    // ---- the client slot, as pure slices ------------------------------------
    // Nothing here is stored. These are the producer's flop outputs, split the
    // way each sub-unit wants them (the split is the controller's job — every
    // sibling takes a set index, a tag or a line address, never an address).
    logic [SET_W-1:0]      cmd_set;
    logic [TAG_W-1:0]      cmd_tag_field;
    logic [META_CTL_W-1:0] cmd_meta;

    assign cmd_set       = cmd_line_addr_q[SET_W-1:0];
    assign cmd_tag_field = cmd_line_addr_q[LADR_W-1:SET_W];
    assign cmd_meta      = {cmd_size_q, cmd_signed_q, cmd_mask_q, cmd_off_q,
                            cmd_tag_q};

    // ---- the attempt rank ---------------------------------------------------
    // The only state an in-flight client command has here (§5.3.3). DIRECT means resident with
    // no same-line chain still draining; anything else joins the chain or writes around.
    localparam logic [1:0] A_GATHER = 2'd0;   // load served directly
    localparam logic [1:0] A_SCATTER= 2'd1;   // store served directly
    localparam logic [1:0] A_STMISS = 2'd2;   // store chains or writes around
    localparam logic [1:0] A_LDMISS = 2'd3;   // load allocates

    logic       busy_q;
    logic       act_valid_q;
    logic [1:0] act_kind_q;
    logic       act_merge_q;
    logic       stale_q;

    // ---- the ARRAY COMMAND RANK ---------------------------------------------
    // The one registered rank between every requester and l1_data_array's command port.
    // ar_src_q names the owner, so grant side effects (client retire, MSHR release, pin set and
    // clear, write-path arm) fire off the grant; ar_rel_idx_q / ar_last_q / ar_line_q are the
    // drain bookkeeping captured at the load, and ar_grew_q the chain-growth shadow.
    localparam logic [1:0] SRC_FILL   = 2'd0;
    localparam logic [1:0] SRC_PDRAIN = 2'd1;
    localparam logic [1:0] SRC_SDRAIN = 2'd2;
    localparam logic [1:0] SRC_HIT    = 2'd3;

    logic [1:0]        ar_src_q;
    logic [IDX_W-1:0]  ar_rel_idx_q;
    logic              ar_last_q;
    logic [LADR_W-1:0] ar_line_q;
    logic              ar_grew_q;
    logic              ar_src_drain;

    logic lu_accept;
    assign tg_cmd_valid   = cmd_valid_q && !busy_q;
    assign tg_cmd_set     = cmd_set;
    assign tg_cmd_tag     = cmd_tag_field;
    assign lu_accept      = tg_cmd_valid && !tg_cmd_stall;
    assign pin_lu_q_valid = lu_accept;
    assign pin_lu_q_set   = cmd_set;
    assign cmd_stall      = busy_q || tg_cmd_stall;

    // ---- the verdict cycle (C+2) --------------------------------------------
    logic verdict_now;
    logic dz_miss;
    logic dz_chain;
    logic dz_direct;
    logic dz_pin_block;
    logic dz_stale;
    logic [1:0] dz_kind;

    // tg_lu_* and pin_lu_* describe the same presentation cycle (l1_pin_file runs on
    // l1_tag_array's schedule); ANDing both valids parks a misaligned verdict rather than
    // resolving it against another cycle's pin bit. ms_alloc_merge is sampled here too.
    assign verdict_now  = busy_q && tg_lu_valid_q && pin_lu_valid_q;
    assign dz_miss      = !tg_lu_hit_q;
    // §5.4 Guaranteed: served directly only if resident AND no same-line chain holds an
    // undrained member; the tag answers HIT from the install on, while the chain still drains.
    assign dz_chain     = ms_alloc_merge;
    assign dz_direct    = !dz_miss && !dz_chain;
    // A written-around store miss reaches neither the pin gate nor MSHR_FULL (§5.3.1); a load
    // miss and a chaining store miss reach both. A resident chaining access installs no tag,
    // and the pinned line is its own.
    assign dz_pin_block = dz_miss && tg_lu_line_valid_q && pin_lu_pinned_q
                          && (!cmd_is_store_q || ms_alloc_merge);
    assign dz_stale     = stale_q;

    always_comb begin
        if (dz_direct) begin
            dz_kind = cmd_is_store_q ? A_SCATTER : A_GATHER;
        end else begin
            dz_kind = cmd_is_store_q ? A_STMISS : A_LDMISS;
        end
    end

    // ---- the fill FSM -------------------------------------------------------
    typedef enum logic [2:0] {
        F_IDLE,
        F_DESC,
        F_PIN,
        F_INSTALL,
        F_PDRAIN
    } fill_state_e;

    fill_state_e       fill_q;
    logic [IDX_W-1:0]  fill_idx_q;
    logic [SET_W-1:0]  fill_set_q;
    logic [TAG_W-1:0]  fill_tag_q;
    logic [1:0]        fill_warm_q;      // pin-query warm-up (2 cycles)
    logic              fill_head_start;
    logic              fill_defer_ok;
    logic              install_done;

    assign fill_head_start = sk_head_valid_q && (sk_head_beat_q == '0);
    // The verdict applies only after two full query cycles at this set; the
    // query is re-presented every cycle in F_PIN, so a parked fill re-tests the
    // ledger continuously and moves the cycle the pin clears.
    assign fill_defer_ok   = (fill_q == F_PIN) && fill_warm_q[1]
                             && pin_fl_valid_q && !pin_fl_pinned_q
                             && ms_fill_ready_q[fill_idx_q];
    assign install_done    = ar_out_valid_q && (ar_out_op_q == OP_FILL)
                             && (fill_q == F_INSTALL);

    assign pin_fl_q_valid = (fill_q == F_PIN);
    assign pin_fl_q_set   = fill_set_q;

    // The entry-read port belongs to the fill FSM: F_IDLE reads the skid head's entry once, and
    // F_INSTALL / F_PDRAIN re-read the same entry every cycle so ms_erd_meta_q stays live for
    // the primary's replay without a copy here.
    assign ms_erd_req_valid = (fill_head_start && (fill_q == F_IDLE))
                              || (fill_q == F_INSTALL) || (fill_q == F_PDRAIN);
    assign ms_erd_req_idx   = (fill_q == F_IDLE) ? sk_head_idx_q : fill_idx_q;

    // ---- the secondary-drain candidate and its suppression ------------------
    logic             rel_prev_valid_q;
    logic [IDX_W-1:0] rel_prev_idx_q;
    logic             sdrain_ok;

    // The candidate is blocked for three cycles after the rank takes it, or the same entry
    // drains twice (l1_mshr offers an entry until its release is visible):
    //   1. the rank holds the drain (load .. grant);
    //   2. the release is presented (grant+1);
    //   3. the candidate rank still shows the pre-release answer (grant+2, rel_prev_*).
    assign sdrain_ok = ms_drain_valid_q
                       && !(ar_valid_q && ar_src_drain
                            && (ms_drain_idx_q == ar_rel_idx_q))
                       && !(ms_rel_valid_q   && (ms_drain_idx_q == ms_rel_idx_q))
                       && !(rel_prev_valid_q && (ms_drain_idx_q == rel_prev_idx_q));

    // ---- the write-through record path --------------------------------------
    // Two record slots: the head is the transport's own write slot (mem_wr_req_*_q), the shadow
    // is sh_*_q. The record ledger holds one line address per record reserved but not yet
    // accepted, two deep, in order; it feeds the admission gate and the §5.4 read hold.
    logic [1:0]                   wrec_v_q;
    logic [2*LADR_W-1:0]          wrec_line_q;
    // A reservation's first cycle: set by a SCATTER's rank load and pushed into the ledger on
    // the next edge from ar_line_q; both ledger readers scan it, so it counts from the load.
    // Timing-driven split (the push reads a flop, not the arbitration mux); undoing it needs a
    // fit.
    logic                         wrec_pend_q;
    logic [LADR_W-1:0]            wthru_addr_q;
    logic                         tap_run_q;
    logic                         acc_shadow_q;
    logic                         sh_hold_q;
    logic [LINE_WORDS*WORD_W-1:0] sh_data_q;
    logic [LINE_BE_W-1:0]         sh_be_q;
    logic [ADDR_W-1:0]            sh_addr_q;
    logic                         wthru_free;
    logic                         wr_accept;
    logic                         wrec_blind_alias;

    // Occupancy is the ledger plus the pending reservation. wrec_v_q fills slot 0 first and the
    // pop shifts, so wrec_v_q[0] is "at least one".
    assign wthru_free = !(wrec_v_q[0] && (wrec_v_q[1] || wrec_pend_q));
    assign wr_accept  = mem_wr_req_valid_q && !mem_wr_req_stall;

    // §5.4 read hold. The transport's §5.3.2 screen sees a record only once the head slot
    // publishes it, so a same-line miss allocate (which issues the external read) waits while
    // any record still inside this module names its line: ledger entry 1, entry 0 until the
    // head is valid (records reach the transport in order, so entry 0 is the head's), and the
    // pending reservation, whose line stands in ar_line_q. Records drain independently of the
    // client, so the hold always clears.

    // Computed against both slot lines with the seat selecting the verdict, so the seat's
    // select is not in series with the compares.
    logic wrec_blind_alias_lo;
    logic wrec_blind_alias_hi;
    assign wrec_blind_alias_lo =
        (wrec_v_q[0] && !mem_wr_req_valid_q
         && (wrec_line_q[0 +: LADR_W] == cmd_line_addr_lo_q))
        || (wrec_v_q[1] && (wrec_line_q[LADR_W +: LADR_W] == cmd_line_addr_lo_q))
        || (wrec_pend_q && (ar_line_q == cmd_line_addr_lo_q));
    assign wrec_blind_alias_hi =
        (wrec_v_q[0] && !mem_wr_req_valid_q
         && (wrec_line_q[0 +: LADR_W] == cmd_line_addr_hi_q))
        || (wrec_v_q[1] && (wrec_line_q[LADR_W +: LADR_W] == cmd_line_addr_hi_q))
        || (wrec_pend_q && (ar_line_q == cmd_line_addr_hi_q));
    assign wrec_blind_alias = cmd_line_sel_q ? wrec_blind_alias_hi
                                             : wrec_blind_alias_lo;

    // ---- port requests, resolved at the RANK'S LOAD POINT -------------------
    // Every request term is a function of flops alone: none reads ar_cmd_stall or a sibling's
    // combinational output (the store fork rides act_merge_q).
    logic act_needs_port;
    logic act_store_port;
    logic fill_row_conflict;
    logic req_fill;
    logic req_pdrain;
    logic req_sdrain;
    logic req_hit;

    assign act_store_port = act_valid_q
                            && ((act_kind_q == A_SCATTER)
                                || ((act_kind_q == A_STMISS) && !act_merge_q));
    assign act_needs_port = act_valid_q
                            && ((act_kind_q == A_GATHER) || act_store_port);

    // Same-row fill interlock: while an install into this command's set is pending, a hit is
    // kept out of the rank; the array's turnaround would release it on the install's completion
    // cycle and extract the evicted line. stale_q bounces it one cycle later, so the two terms
    // are contiguous. Compose-only scatters are blocked too, for one uniform rule.
    assign fill_row_conflict = (fill_q == F_INSTALL) && (fill_set_q == cmd_set);

    assign req_fill   = fill_defer_ok;
    // The replay's operand record is ms_erd_meta_q, kept live by the per-cycle entry read.
    assign req_pdrain = ms_erd_valid_q
                        && (((fill_q == F_INSTALL) && install_done)
                            || (fill_q == F_PDRAIN));
    assign req_sdrain = sdrain_ok
                        && (!ms_drain_is_store_q || wthru_free);
    assign req_hit    = act_needs_port && !stale_q && !fill_row_conflict
                        && (!act_store_port || wthru_free);

    // ---- the rank's load rule ------------------------------------------------
    // The rank reloads on any cycle it is empty or being granted; a refused presentation holds.
    // ar_cmd_stall gates the load; the loaded value never depends on it.
    logic rank_free;
    logic ld_fill;
    logic ld_pdrain;
    logic ld_sdrain;
    logic ld_hit;
    logic ld_any;

    assign rank_free  = !ar_valid_q || !ar_cmd_stall;
    assign ld_fill    = rank_free && req_fill;
    assign ld_pdrain  = rank_free && !req_fill && req_pdrain;
    assign ld_sdrain  = rank_free && !req_fill && !req_pdrain && req_sdrain;
    assign ld_hit     = rank_free && !req_fill && !req_pdrain && !req_sdrain
                        && req_hit;
    assign ld_any     = ld_fill || ld_pdrain || ld_sdrain || ld_hit;

    // ---- the rank's data, muxed from registered sources ---------------------
    // The mux runs once, into the rank. A hit's operands come from the client slot, a secondary
    // drain's from ms_drain_meta_q, the primary replay's from ms_erd_meta_q; a fill's are zero.
    // Only the control column crosses it; store words reach the array on ar_payload_beat_q.
    logic [META_CTL_W-1:0] drain_ctl_sel;

    always_comb begin
        drain_ctl_sel = '0;
        if (ld_pdrain) begin
            drain_ctl_sel = ms_erd_meta_q;
        end else if (ld_sdrain) begin
            drain_ctl_sel = ms_drain_meta_q;
        end
    end

    logic [1:0]              ld_op;
    logic                    ld_compose_only;
    logic [1:0]              ld_size;
    logic                    ld_signed;
    logic [LANES-1:0]        ld_mask;
    logic [SET_W-1:0]        ld_row;
    logic [LANES*OFF_W-1:0]  ld_off;
    logic [CLIENT_TAG_W-1:0] ld_tag;
    logic [1:0]              ld_src;
    logic [IDX_W-1:0]        ld_rel_idx;
    logic                    ld_last;
    logic [LADR_W-1:0]       ld_line;

    always_comb begin
        ld_op           = OP_GATHER;
        ld_compose_only = 1'b0;
        ld_size         = 2'd0;
        ld_signed       = 1'b0;
        ld_mask         = '0;
        ld_row          = '0;
        ld_off          = '0;
        ld_tag          = '0;
        ld_src          = SRC_HIT;
        ld_rel_idx      = '0;
        ld_last         = 1'b0;
        ld_line         = '0;
        if (ld_fill) begin
            ld_op   = OP_FILL;
            ld_row  = fill_set_q;
            ld_src  = SRC_FILL;
            ld_line = {fill_tag_q, fill_set_q};
        end else if (ld_pdrain || ld_sdrain) begin
            // A chain primary is always a load (§5.3), so the replay is a
            // GATHER; a secondary is whichever its allocation recorded.
            ld_op      = (ld_sdrain && ms_drain_is_store_q) ? OP_SCATTER
                                                            : OP_GATHER;
            ld_line    = ld_pdrain ? ms_erd_line_addr_q : ms_drain_line_addr_q;
            ld_row     = ld_line[SET_W-1:0];
            ld_size    = drain_ctl_sel[M_SIZE +: 2];
            ld_signed  = drain_ctl_sel[M_SGN];
            ld_mask    = drain_ctl_sel[M_MASK +: LANES];
            ld_off     = drain_ctl_sel[M_OFF  +: LANES*OFF_W];
            ld_tag     = drain_ctl_sel[M_TAG  +: CLIENT_TAG_W];
            ld_src     = ld_pdrain ? SRC_PDRAIN : SRC_SDRAIN;
            ld_rel_idx = ld_pdrain ? fill_idx_q : ms_drain_idx_q;
            ld_last    = ld_pdrain ? !ms_erd_chained_q : ms_drain_last_q;
        end else if (ld_hit) begin
            ld_op           = cmd_is_store_q ? OP_SCATTER : OP_GATHER;
            ld_compose_only = (act_kind_q == A_STMISS);
            ld_row          = cmd_set;
            ld_size         = cmd_size_q;
            ld_signed       = cmd_signed_q;
            ld_mask         = cmd_mask_q;
            ld_off          = cmd_off_q;
            ld_tag          = cmd_tag_q;
            ld_src          = SRC_HIT;
            ld_line         = cmd_line_addr_q;
        end
    end

    // ---- the grant, one cycle later, off the rank's own flops ---------------
    logic ar_grant;
    logic grant_fill;
    logic grant_hit;
    logic grant_drain;
    logic grant_scatter;

    assign ar_grant      = ar_valid_q && !ar_cmd_stall;
    assign ar_src_drain  = (ar_src_q == SRC_PDRAIN) || (ar_src_q == SRC_SDRAIN);
    assign grant_fill    = ar_grant && (ar_src_q == SRC_FILL);
    assign grant_hit     = ar_grant && (ar_src_q == SRC_HIT);
    assign grant_drain   = ar_grant && ar_src_drain;
    assign grant_scatter = ar_grant && (ar_op_q == OP_SCATTER);

    // ---- the MSHR allocate --------------------------------------------------
    // Presented from the act rank with ms_alloc_full interrogated the same cycle (§5.3.1's
    // MSHR_FULL as a one-cycle stall). A written-around store miss never reaches here.

    // Held while a pin clear is presented (pin_clr_valid_q): on that cycle the same-line scan
    // still matches the departing tail, and a merge would orphan itself behind the dropping
    // pin. A chaining disposition whose chain has drained (act_chain_gone) is bounced, never
    // allocated: it would create a store primary (§5.3.1: chain primaries are loads).
    logic act_needs_alloc;
    logic act_chain_gone;

    assign act_chain_gone  = act_valid_q && act_merge_q && !ms_alloc_merge;
    assign act_needs_alloc = act_valid_q && !stale_q && !pin_clr_valid_q
                             && !act_chain_gone && !wrec_blind_alias
                             && ((act_kind_q == A_LDMISS)
                                 || ((act_kind_q == A_STMISS) && act_merge_q));

    assign ms_alloc_valid     = act_needs_alloc && !ms_alloc_full;
    assign ms_alloc_line_addr    = cmd_line_addr_q;
    assign ms_alloc_line_addr_lo = cmd_line_addr_lo_q;
    assign ms_alloc_line_addr_hi = cmd_line_addr_hi_q;
    assign ms_alloc_line_sel     = cmd_line_sel_q;
    assign ms_alloc_is_store  = cmd_is_store_q;
    assign ms_alloc_meta      = cmd_meta;

    // ---- the payload beat bus (grant .. grant+BEATS-1) -----------------------
    // A store's lane words move BEAT_LANES at a time; beat p stands on cmd_wbeat_q during
    // dtake+p. A store hit or write-around takes them at its array grant, a chained secondary
    // registers them into its MSHR payload columns after its allocate, and a store-secondary
    // drain replays them from those columns on the array's grant-relative schedule.

    // Source and index are captured at the grant, since the rank may reload then. The 2:1 is
    // steered by pay_run_q, not ar_grant, to keep cmd_stall out of the read-address cone:
    // pay_run_q is 0 on every grant cycle (earliest regrant is grant+N, N >= BEATS) and 1 on
    // grant+1 .. grant+BEATS-1, so it matches a grant-steered select on every captured cycle.
    localparam logic [1:0] PSRC_NONE   = 2'd0;
    localparam logic [1:0] PSRC_CLIENT = 2'd1;
    localparam logic [1:0] PSRC_DRAIN  = 2'd2;

    logic [1:0]        pay_src_now;
    logic [1:0]        pay_src_q;
    logic [1:0]        pay_src;
    logic [PCOL_W-1:0] pay_beat_q;
    logic              pay_run_q;
    logic [IDX_W-1:0]  pay_idx_q;

    // A FILL and a GATHER have no payload, and a PRIMARY drain is always a load
    // (§5.3), so PSRC_DRAIN can only be a secondary's — which is why the MSHR's
    // entry-read port carries no payload columns at all.
    always_comb begin
        pay_src_now = PSRC_NONE;
        if (ar_op_q == OP_SCATTER) begin
            pay_src_now = (ar_src_q == SRC_HIT) ? PSRC_CLIENT : PSRC_DRAIN;
        end
    end

    // The live rank while the burst is not running (including the grant cycle), the
    // grant-loaded register while it is.
    assign pay_src = pay_run_q ? pay_src_q : pay_src_now;

    always_comb begin
        case (pay_src)
            PSRC_CLIENT: ar_payload_beat_q = cmd_wbeat_q;
            PSRC_DRAIN:  ar_payload_beat_q = ms_pay_rd_data;
            default:     ar_payload_beat_q = '0;
        endcase
    end

    // The same steering for the payload read address, which leaves into l1_mshr's LUTRAM.
    assign ms_pay_rd_idx  = pay_run_q ? pay_idx_q : ar_rel_idx_q;
    assign ms_pay_rd_beat = pay_beat_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pay_beat_q <= '0;
            pay_run_q  <= 1'b0;
            pay_src_q  <= PSRC_NONE;
            pay_idx_q  <= '0;
        end else begin
            if (ar_grant) begin
                pay_src_q  <= pay_src_now;
                pay_idx_q  <= ar_rel_idx_q;
                pay_beat_q <= PCOL_ONE;
                pay_run_q  <= 1'b1;
            end else if (pay_run_q) begin
                if (pay_beat_q == PCOL_LAST) begin
                    pay_beat_q <= '0;
                    pay_run_q  <= 1'b0;
                end else begin
                    pay_beat_q <= pay_beat_q + PCOL_ONE;
                end
            end
        end
    end

    // ---- the MSHR payload column burst ---------------------------------------
    // A chained store secondary's four beats, captured off the client pin and presented to the
    // MSHR one column per cycle. l1_mshr addresses them with its last-allocate index; allocates
    // are at least five cycles apart, so a burst stays inside one allocate's window.
    logic              mpay_start;
    logic              mpay_run_q;
    logic [PCOL_W-1:0] mpay_beat_q;
    logic              mpay_cap;
    logic [PCOL_W-1:0] mpay_cap_beat;

    assign mpay_start    = ms_alloc_valid && cmd_is_store_q;
    assign mpay_cap      = mpay_start || mpay_run_q;
    assign mpay_cap_beat = mpay_start ? {PCOL_W{1'b0}} : mpay_beat_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mpay_run_q  <= 1'b0;
            mpay_beat_q <= '0;
        end else if (mpay_start) begin
            mpay_run_q  <= 1'b1;
            mpay_beat_q <= PCOL_ONE;
        end else if (mpay_run_q) begin
            if (mpay_beat_q == PCOL_LAST) begin
                mpay_run_q  <= 1'b0;
                mpay_beat_q <= '0;
            end else begin
                mpay_beat_q <= mpay_beat_q + PCOL_ONE;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ms_pay_wr_valid_q <= 1'b0;
        end else begin
            ms_pay_wr_valid_q <= mpay_cap;
        end
    end

    // no-reset: the write face's beat and data are read only while
    // ms_pay_wr_valid_q (reset) is set, and both are loaded by every capture.
    always_ff @(posedge clk) begin
        if (mpay_cap) begin
            ms_pay_wr_beat_q <= mpay_cap_beat;
            ms_pay_wr_data_q <= cmd_wbeat_q;
        end
    end

    // The producer's trigger. Exactly one pulse per store attempt that consumes
    // its payload: a store hit or write-around at its array grant, a chained
    // store miss at its allocate. The two are mutually exclusive per command —
    // a chaining store miss never enters the rank, and a store that does never
    // allocates — and a bounced attempt takes neither, which is what leaves
    // beat 0 standing for its re-presentation.
    assign cmd_dtake = (grant_hit && (ar_op_q == OP_SCATTER)) || mpay_start;

    // ---- the drain release and the pin clear --------------------------------
    // An entry is released one cycle after its own drain's grant (the array latched its operand
    // record there); the pin clear rides the release of a chain's last member unless the chain
    // grew. Everything either needs was captured into the rank at the load.

    // chain_grew: a merging allocate links onto the chain's tail, which for a last-member drain
    // is the entry being released, so growth is ms_alloc_tail_idx == ar_rel_idx_q. Three terms:
    // the allocate this cycle, one and two cycles ago; ar_last_q reflects file state from before
    // the rank's load, so the latter two are invisible to it. A suppressed clear never leaks a
    // pin: the new member is the tail and clears it at its own drain.
    logic                 alloc_link_now;
    logic [1:0]           alloc_link_q;
    logic [2*IDX_W-1:0]   alloc_tail_q;
    logic                 chain_grew;

    assign alloc_link_now = ms_alloc_valid && ms_alloc_merge;

    assign chain_grew = ar_valid_q && ar_src_drain
                        && ((alloc_link_now && (ms_alloc_tail_idx
                                                == ar_rel_idx_q))
                            || (alloc_link_q[0]
                                && (alloc_tail_q[0 +: IDX_W] == ar_rel_idx_q))
                            || (alloc_link_q[1]
                                && (alloc_tail_q[IDX_W +: IDX_W]
                                    == ar_rel_idx_q)));

    // ---- the tag install ----------------------------------------------------
    // On the install's completion cycle and nowhere else: §5.3's
    // install-before-drain rule, so a partially installed line is never
    // gatherable and a command presented on this cycle is refused by the tag
    // array's own `cmd_stall` and re-presented against the post-fill tags.
    assign tg_ins_valid = install_done;
    assign tg_ins_set   = fill_set_q;
    assign tg_ins_tag   = fill_tag_q;

    // ---- the transport response metadata ------------------------------------
    // §5.3.4's disjoint head ownership: an id in this cache's range is popped,
    // one outside it is left for the copy engine. The L1's own completion
    // signal is the MSHR receipt (§5.3.4 — "a read's completion receipt is its
    // LAST beat"), so the pop is pure bookkeeping and takes the head as soon as
    // it appears, which keeps the shared queue drained without precluding the
    // skip discipline.
    logic resp_mine;
    assign resp_mine       = mem_rd_resp_valid_q
                             && (mem_rd_resp_id_q[MEM_ID_W-1:IDX_W] == '0);
    assign mem_rd_resp_pop = resp_mine;

    // =====================================================================
    // Sequential state
    // =====================================================================

    // ---- the client attempt -------------------------------------------------
    logic attempt_retire;
    logic attempt_bounce;

    // Retired at the array grant, not the rank's load: only the client slot can be re-presented.
    // A rank-held hit is never bounced: the same-row interlock refused its load while an install
    // to its row was pending, and a disposition with act_merge_q never takes the port.
    assign attempt_bounce = act_valid_q && (stale_q || act_chain_gone);
    assign attempt_retire = grant_hit || ms_alloc_valid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy_q      <= 1'b0;
            act_valid_q <= 1'b0;
            stale_q     <= 1'b0;
            cmd_done_q  <= 1'b0;
            cmd_retry_q <= 1'b0;
        end else begin
            cmd_done_q  <= 1'b0;
            cmd_retry_q <= 1'b0;

            if (lu_accept) begin
                busy_q  <= 1'b1;
                stale_q <= 1'b0;
            end

    // An install into this command's set invalidates the verdict (TAG_STALE).
            if (busy_q && tg_ins_valid && (tg_ins_set == cmd_set)) begin
                stale_q <= 1'b1;
            end

            if (verdict_now) begin
                if (dz_stale || dz_pin_block) begin
                    busy_q      <= 1'b0;
                    act_valid_q <= 1'b0;
                    cmd_done_q  <= 1'b1;
                    cmd_retry_q <= 1'b1;
                end else begin
                    act_valid_q <= 1'b1;
                end
            end else if (attempt_bounce) begin
                busy_q      <= 1'b0;
                act_valid_q <= 1'b0;
                cmd_done_q  <= 1'b1;
                cmd_retry_q <= 1'b1;
            end else begin
                // The disposition is consumed by the rank's load; the command
                // itself stays in flight until that presentation is granted.
                if (ld_hit) begin
                    act_valid_q <= 1'b0;
                end
                if (attempt_retire) begin
                    busy_q      <= 1'b0;
                    act_valid_q <= 1'b0;
                    cmd_done_q  <= 1'b1;
                    cmd_retry_q <= 1'b0;
                end
            end
        end
    end

    // no-reset: the disposition and the response reason are read only while act_valid_q /
    // cmd_done_q (both reset) are set. act_merge_q registers the verdict cycle's same-line
    // answer, keeping the MSHR's comparators out of the rank's load cone. ms_alloc_merge can
    // only fall: for a miss the fall follows an install whose tag write bounces the attempt
    // first (stale_q); for a resident chaining disposition it is reachable and act_chain_gone
    // bounces.
    always_ff @(posedge clk) begin
        if (verdict_now) begin
            act_kind_q  <= dz_kind;
            act_merge_q <= ms_alloc_merge;
        end
    end

    always_ff @(posedge clk) begin
        if (verdict_now && (dz_stale || dz_pin_block)) begin
            cmd_reason_q <= dz_stale ? RSN_STALE : RSN_PINNED;
        end else if (attempt_bounce) begin
            cmd_reason_q <= RSN_STALE;
        end else if (attempt_retire) begin
            cmd_reason_q <= RSN_OK;
        end
    end

    // ---- the fill FSM -------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_q      <= F_IDLE;
            fill_warm_q <= 2'b00;
        end else begin
            fill_warm_q <= {fill_warm_q[0], (fill_q == F_PIN)};
            case (fill_q)
                F_IDLE: begin
                    if (fill_head_start) begin
                        fill_q <= F_DESC;
                    end
                end
                F_DESC: begin
                    if (ms_erd_valid_q) begin
                        fill_q      <= F_PIN;
                        fill_warm_q <= 2'b00;
                    end
                end
                // The FSM advances on the rank's LOAD, not on the array grant:
                // once a presentation is in the rank it is committed and must
                // not be re-requested, and the rank's own hold is what waits
                // for the port.
                F_PIN: begin
                    if (ld_fill) begin
                        fill_q <= F_INSTALL;
                    end
                end
                F_INSTALL: begin
                    if (install_done && !ld_pdrain) begin
                        fill_q <= F_PDRAIN;
                    end else if (install_done && ld_pdrain) begin
                        fill_q <= F_IDLE;
                    end
                end
                F_PDRAIN: begin
                    if (ld_pdrain) begin
                        fill_q <= F_IDLE;
                    end
                end
                default: begin
                    fill_q <= F_IDLE;
                end
            endcase
        end
    end

    // no-reset: the fill descriptor is read only while fill_q (reset) has left
    // F_IDLE, and it is loaded in full by the transition out of it.
    always_ff @(posedge clk) begin
        if ((fill_q == F_IDLE) && fill_head_start) begin
            fill_idx_q <= sk_head_idx_q;
        end
        if ((fill_q == F_DESC) && ms_erd_valid_q) begin
            fill_set_q <= ms_erd_line_addr_q[SET_W-1:0];
            fill_tag_q <= ms_erd_line_addr_q[LADR_W-1:SET_W];
        end
    end

    // ---- the array command rank (loaded C+3, presented C+4 for a hit) -------
    // Loaded by the arbitration, held while the array refuses, freed by the grant.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ar_valid_q <= 1'b0;
        end else if (ld_any) begin
            ar_valid_q <= 1'b1;
        end else if (ar_grant) begin
            ar_valid_q <= 1'b0;
        end
    end

    // no-reset: every rank field is read only while ar_valid_q (reset) is set,
    // and each load writes the whole record.
    always_ff @(posedge clk) begin
        if (ld_any) begin
            ar_op_q           <= ld_op;
            ar_compose_only_q <= ld_compose_only;
            ar_size_q         <= ld_size;
            ar_signed_q       <= ld_signed;
            ar_mask_q         <= ld_mask;
            ar_row_q          <= ld_row;
            ar_off_q          <= ld_off;
            ar_tag_q          <= ld_tag;
            ar_src_q          <= ld_src;
            ar_rel_idx_q      <= ld_rel_idx;
            ar_last_q         <= ld_last;
            ar_line_q         <= ld_line;
        end
    end

    // Sticky half of the chain-growth verdict: a chain_grew seen while the rank waited. The
    // clear also reads the live chain_grew, which covers growth on the grant cycle itself.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ar_grew_q <= 1'b0;
        end else if (ld_any) begin
            ar_grew_q <= 1'b0;
        end else if (chain_grew) begin
            ar_grew_q <= 1'b1;
        end
    end

    // Two-deep history of merging allocates and their tail indices, for chain_grew.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            alloc_link_q <= 2'b00;
        end else begin
            alloc_link_q <= {alloc_link_q[0], alloc_link_now};
        end
    end

    // no-reset: each history slot is read only while its own alloc_link_q bit
    // (reset) is set.
    always_ff @(posedge clk) begin
        alloc_tail_q <= {alloc_tail_q[0 +: IDX_W], ms_alloc_tail_idx};
    end

    // ---- the pin ledger commands (grant+1) ------------------------------------
    // A set is registered off a FILL grant and a clear off a DRAIN grant; the port grants one
    // per cycle, so l1_pin_file's same-set input contract holds structurally.

    // The clear is suppressed by ar_grew_q (growth while waiting) and the live chain_grew
    // (growth on the grant cycle, reachable by a resident access merging at any time). The
    // cycle after the grant is covered by the allocate's hold on pin_clr_valid_q.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pin_set_valid_q <= 1'b0;
            pin_clr_valid_q <= 1'b0;
        end else begin
            pin_set_valid_q <= grant_fill;
            pin_clr_valid_q <= grant_drain && ar_last_q
                               && !ar_grew_q && !chain_grew;
        end
    end

    // no-reset: each set index is read only while its own valid (reset) is set.
    always_ff @(posedge clk) begin
        if (grant_fill) begin
            pin_set_set_q <= ar_row_q;
        end
        if (grant_drain) begin
            pin_clr_set_q <= ar_line_q[SET_W-1:0];
        end
    end

    // ---- the MSHR release and the candidate-lag suppression -----------------
    // Every drain releases at grant+1, load and store alike. A store drain's payload replay
    // outlives the release but cannot collide with a reallocation's column write (design note,
    // Invariants).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ms_rel_valid_q   <= 1'b0;
            rel_prev_valid_q <= 1'b0;
        end else begin
            ms_rel_valid_q   <= grant_drain;
            rel_prev_valid_q <= ms_rel_valid_q;
        end
    end

    // no-reset: each index is read only while its own valid (reset) is set.
    always_ff @(posedge clk) begin
        if (grant_drain) begin
            ms_rel_idx_q <= ar_rel_idx_q;
        end
        if (ms_rel_valid_q) begin
            rel_prev_idx_q <= ms_rel_idx_q;
        end
    end

    // ---- the write-through record ------------------------------------------
    // Taps merge in place under their byte enables into the slot chosen at the run's first tap;
    // the slot closes on ar_tap_last_q. tap_run_q is a first-beat detect armed by the run, not
    // the grant, because a successor's grant can land inside its predecessor's tap window.

    // The write path is reserved at the rank's load (scat_load), the cycle wthru_free is
    // tested; reserving at the grant would let a third SCATTER into the freed rank.
    logic scat_load;
    logic tap_first;
    logic acc_shadow;
    logic shift_now;

    assign scat_load  = ld_any && (ld_op == OP_SCATTER);
    assign tap_first  = ar_tap_valid_q && !tap_run_q;
    // THE TARGET IS CHOSEN AT THE RUN'S FIRST TAP AND HELD FOR THE RUN. The head
    // takes the run only when nothing is pending anywhere — that is what keeps
    // the hand-off in order — and the choice is latched because the head can
    // drain mid-run.
    assign acc_shadow = tap_first ? (mem_wr_req_valid_q || sh_hold_q)
                                  : acc_shadow_q;
    // The hand-off. It is a load enable on the head's flops and nothing else,
    // and it may fire on the very cycle a new run writes beat 0 into the shadow:
    // that edge moves the older record out and the younger record's first beat
    // in, which is the one cycle the "shadow holds, head clear" state exists.
    assign shift_now  = sh_hold_q && !mem_wr_req_valid_q;

    // The record ledger: pushed from wrec_pend_q one edge after the SCATTER's rank load, popped
    // at the transport's accept, pop applied before push. The pending bit cannot back up: each
    // cycle it is set its edge pushes it, and the gate refused any load that would make a third
    // reservation, so the push always finds a free slot.
    logic [1:0]          wrec_v_d;
    logic [2*LADR_W-1:0] wrec_line_d;

    always_comb begin
        wrec_v_d    = wrec_v_q;
        wrec_line_d = wrec_line_q;
        if (wr_accept) begin
            wrec_v_d    = {1'b0, wrec_v_q[1]};
            wrec_line_d = {{LADR_W{1'b0}}, wrec_line_q[LADR_W +: LADR_W]};
        end
        if (wrec_pend_q) begin
            if (!wrec_v_d[0]) begin
                wrec_v_d[0]                   = 1'b1;
                wrec_line_d[0 +: LADR_W]      = ar_line_q;
            end else begin
                wrec_v_d[1]                   = 1'b1;
                wrec_line_d[LADR_W +: LADR_W] = ar_line_q;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wrec_v_q    <= 2'b00;
            wrec_pend_q <= 1'b0;
        end else begin
            wrec_v_q    <= wrec_v_d;
            wrec_pend_q <= scat_load;
        end
    end

    // no-reset: each ledger line address is read only while its own valid bit
    // (reset) is set, and every push writes its slot in full.
    always_ff @(posedge clk) begin
        wrec_line_q <= wrec_line_d;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tap_run_q          <= 1'b0;
            sh_hold_q          <= 1'b0;
            mem_wr_req_valid_q <= 1'b0;
        end else begin
            if (ar_tap_valid_q) begin
                tap_run_q <= !ar_tap_last_q;
            end
            if (wr_accept) begin
                mem_wr_req_valid_q <= 1'b0;
            end
            if (shift_now) begin
                sh_hold_q          <= 1'b0;
                mem_wr_req_valid_q <= 1'b1;
            end
            // The run's close. A close into the head cannot coincide with a
            // hand-off (a run reaches the head only when the shadow is empty,
            // and only a close fills it), and a close into the shadow cannot
            // coincide with one either (the shadow was empty when the run took
            // it); the ordering below is what makes the record survive if
            // either ever did.
            if (ar_tap_valid_q && ar_tap_last_q) begin
                if (acc_shadow) begin
                    sh_hold_q          <= 1'b1;
                end else begin
                    mem_wr_req_valid_q <= 1'b1;
                end
            end
        end
    end

    // no-reset: the target latch is read only while tap_run_q (reset) is set,
    // and every run's first tap loads it.
    always_ff @(posedge clk) begin
        if (tap_first) begin
            acc_shadow_q <= acc_shadow;
        end
    end

    // Merge: a later beat's byte replaces an earlier one's under its enable, as the array's
    // byte-enabled write does, so record and installed line agree even on a §5.2 same-byte
    // collision (value undefined, but the two views may not differ, §5.3.2); an OR across beats
    // would fabricate bytes. Within a beat the tap is already merged; the enables OR.

    // wthru_addr_q is captured at the grant and spent at the first tap only; a successor's grant
    // is at least N >= 4 cycles behind (the first tap's offset), and on a coincident cycle the
    // flop still holds the older address.

    // no-reset: wthru_addr_q is read only at a run's first tap, after its grant loaded it; each
    // record slot only while its valid (head) or hold (shadow) flag, both reset, is set.
    always_ff @(posedge clk) begin
        if (grant_scatter) begin
            wthru_addr_q <= ar_line_q;
        end
    end

    always_ff @(posedge clk) begin
        if (ar_tap_valid_q && !acc_shadow) begin
            for (int unsigned by = 0; by < LINE_BE_W; by++) begin
                if (ar_tap_be_q[by]) begin
                    mem_wr_req_data_q[by*8 +: 8] <= ar_tap_data_q[by*8 +: 8];
                end else if (!tap_run_q) begin
                    // A run's first beat clears what it does not name, so an
                    // unnamed byte is a defined zero under a clear enable
                    // rather than the previous record's residue.
                    mem_wr_req_data_q[by*8 +: 8] <= 8'h00;
                end
            end
            if (!tap_run_q) begin
                mem_wr_req_be_q   <= ar_tap_be_q;
                mem_wr_req_addr_q <= {wthru_addr_q, {BOFF_W{1'b0}}};
            end else begin
                mem_wr_req_be_q   <= mem_wr_req_be_q | ar_tap_be_q;
            end
        end else if (shift_now) begin
            // The hand-off, wholesale and combinational-free. It cannot collide
            // with the branch above: a run reaches the head only when the
            // shadow was empty at its first tap, and only a close fills the
            // shadow, so no cycle both accumulates into the head and hands one
            // over.
            mem_wr_req_data_q <= sh_data_q;
            mem_wr_req_be_q   <= sh_be_q;
            mem_wr_req_addr_q <= sh_addr_q;
        end
    end

    // The shadow, merged by exactly the same rule. Its record is read only by
    // the hand-off above.
    always_ff @(posedge clk) begin
        if (ar_tap_valid_q && acc_shadow) begin
            for (int unsigned by = 0; by < LINE_BE_W; by++) begin
                if (ar_tap_be_q[by]) begin
                    sh_data_q[by*8 +: 8] <= ar_tap_data_q[by*8 +: 8];
                end else if (!tap_run_q) begin
                    sh_data_q[by*8 +: 8] <= 8'h00;
                end
            end
            if (!tap_run_q) begin
                sh_be_q   <= ar_tap_be_q;
                sh_addr_q <= {wthru_addr_q, {BOFF_W{1'b0}}};
            end else begin
                sh_be_q   <= sh_be_q | ar_tap_be_q;
            end
        end
    end

    // ---- the gather-buffer writeback qualification --------------------------
    assign gb_valid_q = ar_out_valid_q && (ar_out_op_q == OP_GATHER);

    // ---- status -------------------------------------------------------------
    logic idle_now;
    // `wrec_pend_q` needs no term of its own here: it is set only on the edge
    // that loads the array command rank, so it can never stand while
    // `ar_valid_q` is clear.
    assign idle_now = !busy_q && !act_valid_q && !ar_valid_q
                      && (fill_q == F_IDLE)
                      && !sk_head_valid_q && (ms_active_q == '0)
                      && (wrec_v_q == 2'b00) && !mem_wr_req_valid_q
                      && !sh_hold_q && !ms_drain_valid_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st_idle_q  <= 1'b0;
            st_stall_q <= 4'b0000;
        end else begin
            st_idle_q     <= idle_now;
            // PORT_BUSY spans both halves of the two-cycle path: a hit that
            // wants the port and did not win the rank's load, and a hit that
            // holds the rank and is being refused by the array.
            st_stall_q[0] <= (act_needs_port && !ld_hit)
                             || (ar_valid_q && (ar_src_q == SRC_HIT)
                                 && ar_cmd_stall);
            st_stall_q[1] <= act_needs_alloc && ms_alloc_full;
            st_stall_q[2] <= act_store_port && !wthru_free;
            st_stall_q[3] <= cmd_valid_q && tg_cmd_stall;
        end
    end

    // ---- outputs this unit does not read ---------------------------------------
    // Sunk so the lint gate keeps its teeth: tg_lu_rtag_q (a trace field); ms_erd_is_store_q
    // and ms_erd_secondary_q (a chain primary is always a load); ms_alloc_done_q / _idx_q /
    // _secondary_q (an allocate presented with !ms_alloc_full is taken, and the merge outcome is
    // act_merge_q); mem_rd_resp_addr_q (the MSHR entry is the line's authority) and the id's low
    // bits (the id's range decides the pop).
    logic unused_sink;
    assign unused_sink = (|tg_lu_rtag_q) && ms_erd_is_store_q
                         && ms_erd_secondary_q && ms_alloc_done_q
                         && ms_alloc_secondary_q && (|ms_alloc_idx_q)
                         && (|mem_rd_resp_addr_q)
                         && (|mem_rd_resp_id_q[IDX_W-1:0]);

endmodule
