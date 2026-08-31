// l1_cluster — the L1 data cache as one hierarchy node: the controller
// (`lsu_l1`) wired to its six sibling units and, through `lsu_mem_cluster`, to
// the Cyclone V f2h_sdram port. Everything spec §5.3 calls "the L1" is inside
// this boundary, and what crosses it is exactly four faces:
//
//   - the COALESCER face (§5.3.3): one registered command slot in, a
//     combinational-backward `cmd_stall`, a registered attempt outcome out,
//     and the gather-buffer writeback the extraction produces;
//   - the COPY-CLIENT face (§5.3.4): the second read client of the transport
//     the L1 owns — see THE SECOND TRANSPORT CLIENT below;
//   - the AVALON-MM face (§5.6.1), `lsu_mem_cluster`'s verbatim;
//   - the STATUS face (§5.6.1's kernel-completion condition, cache side).
//
// THE NODE CONTAINS NO LOGIC BEYOND THE §5.3.4 TWO-CLIENT ARBITRATION — one
// 2:1 select on the transport's read-request slot, one OR on the response pop,
// and one AND that publishes the cache's staging decision. Everything else is
// wires, in the `lsu_mem_cluster` / `tensor_core_cluster` tradition: every
// schedule and gate lives in `lsu_l1`; every structure lives in a leaf. Its
// reasons to exist are the two those nodes have:
//
//   1. It is the DUT for the composed testbench. Each L1 leaf's contract is
//      only meaningful against the controller that paces it, and the
//      controller's is only meaningful against the real leaves — the tag
//      array's N+2 verdict, the pin ledger's matching schedule, the array's
//      beat run and the MSHR's candidate lag are ONE schedule, and nothing
//      below this node can be checked against it alone.
//   2. It is the fit-probe unit (P23). The leaves are separately probed (P18
//      the array, P19 the tags, P20 the MSHR + pin ledger, P21 the skid, P17
//      the transport, P22 the controller); what only the composition can
//      measure is the cones reaching ACROSS those boundaries — the verdict
//      conjunction into the disposition rank, the arbitration into the array's
//      command port, and the compose tap into the transport's write slot. P23
//      round 1 is what proved that necessary: the leaves were each priced
//      behind REGISTERED command pins, and the controller's original
//      pass-through stacked three of their cones into one period (client slot
//      -> the MSHR's same-line comparators -> the controller's steering -> the
//      array's grant rule -> its operand-record enable tree; 8 levels,
//      10.8 ns). `lsu_l1`'s ARRAY COMMAND RANK is the answer, and this node is
//      where its effect is measured.
//
// ---------------------------------------------------------------------
// THE WIRES THAT DO NOT PASS THROUGH THE CONTROLLER
//
// Most of the node is controller-to-leaf. Three edges deliberately bypass it,
// and each is a datapath the controller has no business widening; a fourth
// note records the one that deliberately does NOT bypass:
//
//   - THE FILL BEATS. `l1_fill_skid`'s head data goes straight to
//     `l1_data_array`'s install port, and the array's `fill_beat_taken` is the
//     skid's `head_pop`. The controller observes only the head's INDEX and
//     BEAT NUMBER, which is what it needs to know a line is installable; the
//     256-bit payload never enters it. The pop is legal by the controller's
//     own gate — a FILL is granted only with the head at a line's first beat
//     and the whole line staged, so `head_valid_q` holds for the run.
//   - (The array's COMMAND, by contrast, does NOT bypass: it comes off
//     `lsu_l1`'s registered command rank, so every `cmd_*` pin on
//     `l1_data_array` is a flop output and the wide operand mux terminates one
//     cycle earlier, inside the controller.)
//   - THE EXTRACTED LANES. `l1_data_array`'s writeback beat face (`wbb_*`, one
//     beat per gather cycle) and its completion metadata (`out_mask_q` /
//     `out_tag_q`) go straight to the gather-buffer face; the controller
//     publishes only the qualified completion valid (`gb_valid_q`, its
//     `out_valid_q` ANDed with `out_op_q == GATHER`). The beat face is
//     gather-qualified inside the array, at the source of its own valid, for
//     the same reason the fill beats bypass: the data never enters the
//     controller.
//   - THE EXTERNAL READ REQUEST. `l1_mshr` drives the transport's read slot
//     directly, because the request's id IS the index the file just picked
//     (§5.3.4) — routing it through the controller would add a cycle to the
//     miss→fetch path for nothing. That is the one edge on which the RTL and
//     the timing model agree exactly. (The copy client's request joins it at
//     the slot itself, under the mux below, not inside the controller.)
//
// ---------------------------------------------------------------------
// THE SECOND TRANSPORT CLIENT (spec §5.3.4, `lsu_mem_if`'s AMBIGUITY 1)
//
// The transport is INTERNAL to this node — "the L1 owns the port" — so the copy
// engine reaches it through a client face grown here rather than through a
// transport instance of its own. Four groups, and the whole of the arbitration
// between them:
//
//   REQUEST, MUXED UNDER STRICT CACHE PRIORITY. Both clients present a
//   REGISTERED request; the slot takes the cache's whenever it is valid and the
//   copy client's otherwise. The mux is combinational at the slot wires and has
//   no state, so it can neither delay nor reorder either client. The copy
//   client exports the FULL transport id (`NUM_MSHRS + slot`), not a bare slot
//   index, so this node never has to know where the §5.3.4 id partition falls.
//
//   WHY THE LOSING ARM IS UNREACHABLE, WHICH IS LOAD-BEARING. A request the mux
//   dropped would be LOST — the read slot has no backward wire (read acceptance
//   is unconditional, `lsu_mem_if`'s BY-CONSTRUCTION LEGALITIES), so a copy
//   request the cache overrode would never be retried and its line buffer would
//   wait forever. What makes the arm unreachable is the copy client's own YIELD
//   DECISION, taken one cycle earlier off `copy_rd_slot_staged`: that output is
//   the cache's STAGING decision — `ms_alloc_valid && !ms_alloc_merge`, exactly
//   the term `l1_mshr` flops into `rd_req_valid_q` — so a client that stages
//   only on cycles it reads low presents only on cycles the cache does not.
//   That is the same information the sim's pre-flop `next_read_request_staged()`
//   peek carries, one boundary earlier than the post-flop `mem_rd_slot_staged`
//   below, which is what AMBIGUITY 1 asks the muxing cluster to produce. The
//   input contract is therefore "a copy request is presented only on a cycle
//   `copy_rd_slot_staged` was low the cycle before"; a driver that broke it
//   would silently lose reads, so it is an SVA obligation on the driver at
//   settle rather than an arbiter here.
//
//   THAT EXPRESSION IS A RE-DERIVATION, AND IT IS PINNED RATHER THAN TRUSTED.
//   `l1_mshr` computes the same term privately, from its own `alloc_valid_q`
//   and `tail_hit`; this node rebuilds it from two exported ports, and nothing
//   in either module holds the two equal. So the cache's own claim is exported
//   beside it as `cache_rd_req_valid_q`, and the equality
//   `cache_rd_req_valid_q == $past(copy_rd_slot_staged)` — this cycle's request
//   IS last cycle's staging decision — is checked on every cycle of every
//   composed scenario (`tb/copy_mem_smem_cluster/`). ANY CHANGE TO `l1_mshr`'s
//   staging expression must move the term below with it; the invariant is what
//   makes that a red gate rather than a silent lost read.
//
//   RESPONSE METADATA, FANNED OUT WITH THE POPS ORed. Both clients see the same
//   show-ahead head; each pops only heads in its own id range (`lsu_l1` skips a
//   copy-range head, the engine pops exactly those), so the two pop wires are
//   DISJOINT BY CONSTRUCTION and their OR is the transport's single pop. A
//   client that popped outside its range would steal the other's completion —
//   the disjointness is the contract, and it is the reason no arbiter is needed
//   on this face either.
//
//   FILL BEATS, BROADCAST UNCHANGED. The beat channel is already
//   id-screened at its consumers (`l1_fill_skid` and `l1_mshr` both drop ids
//   outside [0, NUM_MSHRS)), so the copy client takes the same wires the skid
//   takes, with no mask and no fan-out logic.
//
// ---------------------------------------------------------------------
// GEOMETRY IS ONE SET OF NUMBERS, GUARDED HERE
//
// Four independent parameterizations meet at this node — the array's lane and
// word geometry, the tag array's set/tag split, the MSHR's id space, and the
// transport's Avalon attach shape — and three of the relations between them
// are load-bearing enough to fail elaboration rather than mis-elaborate:
//
//   - `BEAT_LANES * WORD_W == AVL_DATA_W`: the array's install port takes one
//     beat of the skid's record, so a lane<->line beat and a transport beat
//     are the same quantity of bytes.
//   - `LANES / BEAT_LANES == LINE_BEATS`: an install run pops exactly one
//     line's worth of beats, which is what makes `fill_beat_taken` a correct
//     pop and the run unable to underrun.
//   - `NUM_MSHRS <= MAX_READ_IDS`: the transport's queues are sized to the
//     §5.3.4 id ceiling, and the L1 owns `[0, NUM_MSHRS)` of it.
//
// The first two pin `BEAT_LANES` to 8 at the shipped `WORD_W` and line size —
// the quarter-line width the whole narrowing campaign settled on — so the
// node's parameter freedom is really `LINES`, `NUM_MSHRS` and the tag widths.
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
    // The lane<->line port's walk: 1 = §5.3's banked phased walk (the
    // architecture), 0 = the unconditional whole-line port (the regression
    // anchor). Passed straight to `l1_data_array`, which owns its legality
    // guard; nothing else in the node depends on it, because the controller
    // reads the walk's length off the array's own end markers.
    parameter bit          BANKED       = 1
) (
    input  logic                                 clk,
    input  logic                                 rst_n,

    // ---- §4.9.1 L1 flash invalidate in (REGISTERED forward, one cycle) ----
    // The grid barrier's release event, forwarded verbatim to the tag array's
    // valid vector (§5.3's RTL note: L1 validity is cleared by MECHANISMS —
    // kernel launch and `GBARRIER` release — never by an ISA operation). Pure
    // wire here.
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
    // The store payload, one eight-lane beat group per cycle (§5.3.3's beat
    // bus): beat 0 stands with the command, `cmd_dtake` starts the walk.
    input  logic [BEAT_LANES*WORD_W-1:0]         cmd_wbeat_q,

    // -----------------------------------------------------------------
    // Copy-engine client face — the second read client of §5.3.4
    // -----------------------------------------------------------------
    // REGISTERED forward request (the client's flop outputs), muxed onto the
    // transport's read slot under STRICT CACHE PRIORITY. `copy_rd_req_id_q` is
    // the FULL transport id, already in the client's range. INPUT CONTRACT,
    // UNGUARDED: a request is presented only on a cycle `copy_rd_slot_staged`
    // was low the cycle before — see THE SECOND TRANSPORT CLIENT for why a
    // violation loses the read outright.
    input  logic                                 copy_rd_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]           copy_rd_req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]         copy_rd_req_id_q,

    // COMBINATIONAL backward (producer = this node, consumer = the copy client;
    // asserted = the cache has STAGED a read this cycle and will hold the slot
    // NEXT cycle = blocking). This is the yield wire, one boundary earlier than
    // `mem_rd_slot_staged` below and the RTL counterpart of the sim's pre-flop
    // `next_read_request_staged()` peek.
    output logic                                 copy_rd_slot_staged,

    // The CACHE's own claim on the shared slot this cycle (the un-muxed arm),
    // REGISTERED forward. NO CONSUMER IN THE DESIGN: it exists so the yield
    // term above, which is a re-derivation of `l1_mshr`'s private staging
    // expression, can be pinned to it mechanically — see THE SECOND TRANSPORT
    // CLIENT.
    output logic                                 cache_rd_req_valid_q,

    // Response-metadata head out (REGISTERED forward, show-ahead — the
    // transport's head verbatim) and its COMBINATIONAL backward pop, ORed with
    // the cache's. Illegal while `!copy_resp_valid_q`, and illegal for a head
    // whose id is outside the client's range. `copy_resp_addr_q` has NO
    // CONSUMER TODAY — the copy client routes a response by its id alone, the
    // id being the line-buffer slot — and is carried for the settle-time
    // replay and SVA collateral at this face, which pairs completions with
    // line addresses.
    output logic                                 copy_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]         copy_resp_id_q,
    output logic [lsu_pkg::ADDR_W-1:0]           copy_resp_addr_q,
    input  logic                                 copy_resp_pop,

    // Fill BEATS out (REGISTERED forward, SINGLE PRESENTATION per beat,
    // guaranteed-accept — the transport's data channel verbatim, id-tagged and
    // screened by each consumer for itself).
    output logic                                 copy_fill_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]         copy_fill_beat_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] copy_fill_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0]       copy_fill_beat_data_q,

    // COMBINATIONAL backward (asserted = blocking; hold the slot).
    output logic                                 cmd_stall,
    // COMBINATIONAL backward: the presented store's payload is being consumed
    // from this cycle on.
    output logic                                 cmd_dtake,

    // -----------------------------------------------------------------
    // Coalescer face — attempt outcome and the gather-buffer writeback
    // -----------------------------------------------------------------
    output logic                                 cmd_done_q,
    output logic                                 cmd_retry_q,
    output logic [1:0]                           cmd_reason_q,

    // The extraction's COMPLETION event: one pulse on the run's last beat,
    // carrying the lanes it populated and the echoed client tag. It carries no
    // data — the values arrive on the beat face below, whose last beat shares
    // this cycle.
    output logic                                 wb_valid_q,
    output logic [LANES-1:0]                     wb_mask_q,
    output logic [CLIENT_TAG_W-1:0]              wb_tag_q,

    // The extraction's DATA, one beat per cycle (REGISTERED forward,
    // GUARANTEED-ACCEPT — `l1_data_array`'s writeback beat face verbatim). Each
    // beat carries BEAT_LANES finished lane words, the serve mask that says
    // which of them are live, the phase one-hot that places them in the warp's
    // 32-lane row, the run's end marker and the echoed client tag.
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
    // §5.6.1's kernel-completion condition, CACHE SIDE ONLY: no client attempt
    // in flight, no MSHR active, no fill staged or installing, no drain
    // pending and no write record held. The transport half of the condition
    // travels BESIDE it as `mem_transport_idle` below rather than folded in:
    // this pin's meaning is the cache's alone, and a consumer that wants the
    // whole §5.6.1 condition ANDs the two. The flush read that completes the
    // sequence is host/launch machinery either way.
    output logic                                 st_idle_q,
    output logic [3:0]                           st_stall_q,

    // COMBINATIONAL from the transport (`lsu_mem_if`'s `transport_idle`,
    // wires from there to here): no external-memory transaction is held in
    // the transport — no read staged, submitted or unclaimed, no write
    // buffered, and no command on the wrapper face. The §5.6.1 condition's
    // transport half, and the term `st_idle_q` cannot see.
    output logic                                 mem_transport_idle,

    // COMBINATIONAL backward from the transport: the shared read slot carries
    // a claim this cycle, from EITHER client (§5.3.4). An observability pin —
    // the copy client's yield reads `copy_rd_slot_staged` above, which reports
    // the cache's decision one cycle earlier.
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
    // §5.3.1's request record, split the way the metadata plane stores it: one
    // CONTROL column written whole at the allocate, and PAY_COLS store-word
    // columns written and read one eight-lane beat at a time.
    localparam int unsigned META_CTL_W = 2 + 1 + LANES + LANES*OFF_W
                                         + CLIENT_TAG_W;
    localparam int unsigned PAY_BEAT_W = BEAT_LANES * WORD_W;
    localparam int unsigned PAY_COLS   = LANES / BEAT_LANES;

    // Elaboration guards, in the house static-assert idiom (see the header for
    // why each of the three relations is load-bearing).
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

    // ---- transport ----------------------------------------------------------
    // The MSHR's own request, and the muxed slot the transport sees.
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

    // =====================================================================
    // The controller
    // =====================================================================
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

    // =====================================================================
    // The leaves
    // =====================================================================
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
        // The read request goes STRAIGHT to the transport: the id is the index
        // this file just picked (§5.3.4), so routing it through the controller
        // would cost the miss->fetch path a cycle for nothing.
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
        // The beat path: the skid's head data straight in, its pop straight
        // back out. Neither crosses the controller.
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

    // =====================================================================
    // The §5.3.4 two-client arbitration (the node's only logic)
    // =====================================================================
    // Strict cache priority on the read slot. The losing arm is unreachable
    // under the copy client's yield contract — see THE SECOND TRANSPORT CLIENT
    // — so this select never actually drops a request; it is written as a
    // priority mux rather than an OR so that a contract violation degrades to
    // "the copy read is lost" rather than to a corrupted address.
    assign mem_rd_req_valid_q = ms_rd_req_valid_q || copy_rd_req_valid_q;
    assign mem_rd_req_addr_q  = ms_rd_req_valid_q ? ms_rd_req_addr_q
                                                  : copy_rd_req_addr_q;
    assign mem_rd_req_id_q    = ms_rd_req_valid_q ? ms_rd_req_id_q
                                                  : copy_rd_req_id_q;

    // The yield wire: `l1_mshr` flops exactly this term into its request slot
    // (`rd_req_valid_q <= alloc_valid_q && !tail_hit`), so a client that reads
    // it low this cycle owns the slot next cycle. The equality is a
    // RE-DERIVATION and is pinned by exporting the flop beside it.
    assign copy_rd_slot_staged  = ms_alloc_valid && !ms_alloc_merge;
    assign cache_rd_req_valid_q = ms_rd_req_valid_q;

    // The response head is broadcast; the two pops are disjoint by id range.
    assign copy_resp_valid_q = mem_rd_resp_valid_q;
    assign copy_resp_id_q    = mem_rd_resp_id_q;
    assign copy_resp_addr_q  = mem_rd_resp_addr_q;
    assign mem_rd_resp_pop   = l1_rd_resp_pop || copy_resp_pop;

    // The beat channel is broadcast unchanged; every consumer screens its own
    // ids (`l1_fill_skid`, `l1_mshr`, and the copy client).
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
