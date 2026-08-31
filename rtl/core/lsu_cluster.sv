// lsu_cluster — the LOAD/STORE UNIT as one hierarchy node: address generation
// (§5.1), the decoupling FIFO (§5.1), the coalescing unit (§5.2), the load
// gather buffer file (§5.2.1) and the whole L1 data cache (`l1_cluster`, §5.3)
// wired into the single global-memory datapath the spec describes — a warp's
// operand vectors in at one edge, Avalon beats at the other, and a 32-lane
// writeback packet back.
//
// THE NODE CONTAINS NO LOGIC beyond wires and ONE reduction (`st_idle`) — the
// `l1_cluster` / `lsu_mem_cluster` / `tensor_core_cluster` tradition. Every
// sequencer, every election and every buffer lives in a leaf. Its reasons to
// exist are that node's two:
//
//   1. It is the DUT for the composed testbench, and the FIRST rung at which
//      END-TO-END DATA CORRECTNESS is checkable at all. Each leaf's contract is
//      only meaningful against the neighbours that pace it: the AGEN's beat
//      cadence IS the FIFO's write port, the FIFO's meta-last invariant IS the
//      coalescer's unload licence, the coalescer's residual advance IS the
//      cache's outcome channel, and the cache's extraction mask IS the gather
//      file's completion predicate. Nothing below this node can be checked
//      against that one chain, and a lane that took the wrong address, a group
//      that claimed the wrong buffer, or a store byte that lost its priority
//      contest are all invisible to a cycle count and all visible here.
//   2. It is the fit-probe unit for the composed LSU. The leaves are separately
//      probed; what only the composition can measure is the cones reaching
//      ACROSS those boundaries — the FIFO head into the coalescer's working
//      register, the election cone into the cache's client slot, and the
//      cache's extraction port into the gather RAM's byte enables.
//
// ---------------------------------------------------------------------
// THE SIX FACES THAT CROSS THIS BOUNDARY
//
//   - DISPATCH / OPERAND COLLECT in (`op_*_q`, `busy_q` out) — `lsu_dispatch`
//     owns that boundary (TB-driven in standalone builds); this is
//     `lsu_agen`'s port group verbatim, the sim's `accept(DispatchInput)`
//     shape as wires. Its two producer-owned
//     contracts travel with it unchanged and are restated in the port list.
//   - SHARED-MEMORY PUSH out (`s_*`). §2.4 routes SHLD/SHST off the same AGU
//     into the scratchpad's own queue (§5.7); the SMEM cluster is not part of
//     this node, so the face is exported and terminated by its consumer.
//   - THE COPY-CLIENT FACE (§5.3.4), `l1_cluster`'s verbatim: the second read
//     client of the transport the L1 owns — request in, staged-claim yield
//     wire out, response-metadata head and pop, and the broadcast fill beats.
//     Wires only here; the arbitration and its contracts live one level down
//     (`l1_cluster`'s THE SECOND TRANSPORT CLIENT), where the transport is.
//   - AVALON-MM (§5.6.1), `l1_cluster`'s verbatim.
//   - WRITEBACK REQUEST out (`wbr_*_q`, `wbr_accept` in): §4.7's writeback
//     arbiter is `issue_cluster`'s (not composed here), and this is
//     `lsu_gather_file`'s half of that boundary as §5.2.1 states it.
//   - STATUS out. The composed quiescence condition, the transport's own idle
//     report carried out beside it (a wire from `lsu_mem_if`; the two are the
//     cache and transport halves of §5.6.1 and are never folded into one pin),
//     plus the observables the absent neighbours will read (§4.3's issue gate reads the FIFO occupancy
//     AND its committed push total — the two together are the gate's in-flight
//     arithmetic — and the two completion pulses the gather writeback does not
//     carry: the coalescer's entry-retire (every store, and a seed-empty load)
//     and the gather file's §5.2.1 `x0` drop (`gxd_*_q`, a live-lane load that
//     assembles in full and is released without presenting). The three events
//     together are what §4.3's per-warp LSU-outstanding counter is decremented
//     by, and they partition the entries exactly once each; the cache's stall
//     vector is its own diagnosis.
//
// ---------------------------------------------------------------------
// WHAT CROSSES EACH INTERNAL BOUNDARY, AND ITS CLASSIFICATION
//
// Every internal edge is REGISTERED FORWARD or COMBINATIONAL BACKWARD
// (timing_discipline.md); there is no combinational forward data anywhere in
// this node, which is what keeps its module boundaries A/B-able against the
// timing model's stage boundaries.
//
//   AGEN -> ADDR FIFO (the global push face)
//     REGISTERED forward: `beat_push_q` + the 512-bit beat record, and
//     `meta_push_q` + the 44-bit meta record on the cycle of the FINAL beat.
//     GUARANTEED-ACCEPT — there is no backward wire, because the AGEN gates
//     the whole walk on `entry_free_q` before it starts one.
//     REGISTERED backward-ish: `entry_free_q`, the occupancy the AGEN's entry
//     gate reads once per operation.
//
//   ADDR FIFO -> COALESCER (the two show-ahead heads)
//     REGISTERED forward: the meta head unpacked into its fields, and the beat
//     head. The load-bearing invariant travels with them — a visible meta head
//     IMPLIES its BEATS beats are already queued — which is what licenses the
//     coalescer's unconditional BEATS-cycle unload.
//     COMBINATIONAL backward: `bh_pop` / `mh_pop`, each illegal while its own
//     head is invalid.
//
//   COALESCER -> GATHER FILE (the claim)
//     REGISTERED forward: a one-cycle `gcl_valid_q` pulse carrying the warp,
//     the ENTRY within that warp's set, the destination register and the load's
//     active mask. GUARANTEED-ACCEPT; the backward wire is `gb_busy_q`, read a
//     cycle earlier at the coalescer's IDLE gate (§5.2.1's structural hazard,
//     which at ENTRIES buffers per warp reads "the warp's entry set is full").
//     REGISTERED backward: `gb_busy_q`, the whole NUM_WARPS*ENTRIES vector,
//     packed {warp, entry}.
//
//   COALESCER -> L1 (§5.3.3's client face)
//     REGISTERED forward: the command slot — the coalescer's flops ARE the
//     slot, and the cache keeps no copy of it — plus `cmd_wbeat_q`, the store
//     payload's eight-lane beat bus. That pin is an asynchronous LUTRAM read of
//     a registered address rather than a bare flop output: settled for the whole
//     cycle, captured in the consumer's flop, no cycle of its own.
//     COMBINATIONAL backward: `cmd_stall`, and `cmd_dtake` — the pulse that
//     starts the payload walk, one per store attempt that consumes it.
//     REGISTERED forward (return leg): `cmd_done_q` / `cmd_retry_q` /
//     `cmd_reason_q`, one pulse per resolved attempt.
//
//   L1 -> GATHER FILE (the extraction writeback, two faces)
//     REGISTERED forward: `wbb_*`, one BEAT of extracted lane words per cycle
//     with the serve mask, phase placement, run-end marker and echoed tag that
//     make it one byte-enabled write into the buffer's row; and `wb_*`, the
//     COMPLETION pulse on the run's last beat, carrying the mask of lanes this
//     line request grouped and the same tag. Both GUARANTEED-ACCEPT — the cache
//     has already committed the line, at most one beat exists per cycle across
//     all warps (§5.2.1's single extraction port), and neither face can be
//     backpressured.
//
// THE TAG CONVENTION IS THE ONE THING TWO NON-ADJACENT LEAVES SHARE. The
// coalescer builds `cmd_tag_q` as the claiming warp's id in the low `WARP_W`
// bits and the claimed ENTRY in the `ENTRY_W` bits above them; the cache treats
// the whole field as opaque and echoes it on `wb_tag_q`; the gather file
// unpacks both to name the buffer ROW. THAT THE CACHE STAYS OPAQUE IS THE POINT
// — widening the routing key from a warp to a (warp, entry) pair cost `lsu_l1`
// and its MSHR file nothing, because the tag already rides the request's meta.
// Everything else the writeback needs — destination register, expected mask —
// travels on the CLAIM instead, which is what keeps the tag this narrow and
// this node's wiring a straight `cmd_tag_q -> wb_tag_q` pass-through through
// the cache.
//
// ---------------------------------------------------------------------
// TWO BEAT WIDTHS MEET HERE, AND THEY ARE NOT THE SAME KNOB
//
// `AGEN_BEAT_LANES` is §5.1's address-generation cadence — how many adders the
// AGU has, and therefore how many lanes a FIFO beat record carries.
// `BEAT_LANES` is §5.3's `line_port_beat_lanes` — the width of the cache's
// lane<->line datapath. The spec sets them EQUAL at 8 ("matching the 8-lane
// address-generation cadence"), and the shipped defaults do, but they are two
// architectural parameters and this node keeps them separable in every place
// but one. THE STORE PAYLOAD BEAT BUS IS THAT ONE PLACE: the coalescer stores a
// warp's store words as one row per FIFO beat and presents them a row at a time
// on `cmd_wbeat_q`, and the cache consumes them a LINE-PORT beat at a time — so
// the two quantities have to be the same row, and the guard below says so
// rather than letting a mismatched build produce a width-truncated payload.
// `BEAT_LANES` is pinned to 8 anyway by `l1_cluster`'s own transport guard, so
// the guard binds `AGEN_BEAT_LANES` to 8 with it; separating them again is a
// width converter in the coalescer's bank, not a parameter change here.
//
// ---------------------------------------------------------------------
// GEOMETRY IS ONE SET OF NUMBERS, GUARDED HERE
//
// Five parameterizations meet at this node and four relations between them are
// load-bearing enough to fail elaboration rather than mis-elaborate:
//
//   - `WARP_W == $clog2(NUM_WARPS)`: the gather file's row index, the
//     coalescer's busy-vector index and the AGEN's meta warp field are one
//     quantity, and the tag convention above rests on it.
//   - `CLIENT_TAG_W >= WARP_W + $clog2(ENTRIES)`: the tag has to hold both
//     fields the gather file unpacks out of it.
//   - `DEST_W == 5`: RV32's architectural rd width (§2.1). The coalescer's and
//     the gather file's destination pins are fixed at five bits, so a node that
//     let the AGEN's meta field disagree would mis-wire silently.
//   - `AGEN_BEAT_LANES == BEAT_LANES`: the store payload beat bus is one row on
//     both sides of the client face (see TWO BEAT WIDTHS MEET HERE).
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
    // §5.1's decoupling-FIFO depth (the sim's `addr_gen_fifo_depth`).
    parameter int unsigned FIFO_ENTRIES    = 4,
    // Resident warps (§5.2.1), and the gather buffers each of them owns.
    parameter int unsigned NUM_WARPS       = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W          = lsu_pkg::WARP_W,
    parameter int unsigned ENTRIES         = 4,
    // Architectural rd width (RV32, spec §2.1).
    parameter int unsigned DEST_W          = 5,
    // Opaque per-command tag on the cache's client face.
    parameter int unsigned CLIENT_TAG_W    = 16,
    // Derived record widths on the exported shared-memory push face. They are
    // parameters rather than body localparams because the port list needs
    // them; the elaboration guards below pin them to their derivations.
    parameter int unsigned BEAT_REC_W      = 2 * AGEN_BEAT_LANES * WORD_W,
    parameter int unsigned META_W          = LANES + 1 + 2 + 1 + DEST_W + WARP_W
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ---- §4.9.1 L1 flash invalidate in (REGISTERED forward, one cycle) ----
    // The grid barrier's release event, forwarded verbatim to the tag array's
    // valid vector (§5.3's RTL note: L1 validity is cleared by MECHANISMS —
    // kernel launch and `GBARRIER` release — never by an ISA operation). Pure
    // wire here.
    input  logic                                            flash_inv,

    // -----------------------------------------------------------------
    // Dispatch / operand-collect face in (PROVISIONAL — see the header)
    // -----------------------------------------------------------------
    // REGISTERED forward. INPUT CONTRACTS, owned by the producer and unguarded
    // here exactly as in `lsu_agen`:
    //   - `op_valid_q` is a ONE-CYCLE presentation, made only while the unit
    //     is idle; the producer guarantees idleness by issue spacing (§5.1's
    //     `unit_busy_[LDST]` countdown), not by reading `busy_q` same-cycle.
    //   - EVERY `op_*` field is held stable from the presentation cycle
    //     through the last cycle `busy_q` is high. The AGU keeps no copy and
    //     reads lanes late.
    //   - Every lane's access is NATURALLY ALIGNED and therefore lies wholly
    //     inside one 128-byte line (§5.1, §2.1). Misalignment is excluded
    //     upstream — the functional model faults at issue.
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

    // -----------------------------------------------------------------
    // Shared-memory push face out (§2.4 routing / §5.7) — TB-terminated
    // -----------------------------------------------------------------
    // `lsu_agen`'s second push face, exported verbatim: REGISTERED forward,
    // GUARANTEED-ACCEPT, `s_meta_push_q` sharing its cycle with the entry's
    // FINAL `s_beat_push_q`. The scratchpad's queue takes it at integration.
    output logic                             s_beat_push_q,
    output logic [BEAT_REC_W-1:0]            s_beat_data_q,
    output logic                             s_meta_push_q,
    output logic [META_W-1:0]                s_meta_data_q,
    // REGISTERED occupancy in, the shared face's half of the AGU's entry gate.
    // EXPORTED RATHER THAN TIED: tying it high would hard-code "the scratchpad
    // queue is never full" into this node, which is the one thing the AGU's
    // entry gate exists to be told otherwise about — and a tie would make the
    // deferral path on the shared face unreachable and therefore untestable.
    // The consumer that terminates the face owns this pin.
    input  logic                             s_entry_free_q,

    // -----------------------------------------------------------------
    // Copy-engine client face (§5.3.4, `l1_cluster`'s face verbatim)
    // -----------------------------------------------------------------
    // Passed straight through: the transport, the priority mux and the pop OR
    // are all inside `l1_cluster`, and every contract on this face is stated
    // there. REGISTERED forward request in, COMBINATIONAL backward yield wire
    // out, show-ahead response head out with its COMBINATIONAL backward pop,
    // and the broadcast fill-beat channel out.
    input  logic                             copy_rd_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]       copy_rd_req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]     copy_rd_req_id_q,
    output logic                             copy_rd_slot_staged,
    // The cache's own claim on the slot (the un-muxed arm). No consumer in the
    // design: it is what pins the yield term to `l1_mshr`'s staging expression
    // (`l1_cluster`'s THE SECOND TRANSPORT CLIENT).
    output logic                             cache_rd_req_valid_q,

    // `copy_resp_addr_q` has NO CONSUMER TODAY -- the copy client routes a
    // response by its id alone -- and is carried for the settle-time replay and
    // SVA collateral at this face.
    output logic                             copy_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]     copy_resp_id_q,
    output logic [lsu_pkg::ADDR_W-1:0]       copy_resp_addr_q,
    input  logic                             copy_resp_pop,

    output logic                             copy_fill_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]     copy_fill_beat_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] copy_fill_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   copy_fill_beat_data_q,

    // -----------------------------------------------------------------
    // Avalon-MM master (§5.6.1, `l1_cluster`'s face verbatim)
    // -----------------------------------------------------------------
    output logic                             avl_read,
    output logic                             avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]       avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]   avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]     avl_byteenable,
    input  logic                             avl_waitrequest,
    input  logic                             avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]   avl_readdata,

    // -----------------------------------------------------------------
    // Writeback request out (PROVISIONAL — §4.7's arbiter face)
    // -----------------------------------------------------------------
    // REGISTERED forward, HELD until `wbr_accept`.
    output logic                             wbr_valid_q,
    output logic [WARP_W-1:0]                wbr_warp_q,
    output logic [DEST_W-1:0]                wbr_dest_q,
    output logic [LANES-1:0]                 wbr_mask_q,
    output logic [LANES*WORD_W-1:0]          wbr_data_q,

    // COMBINATIONAL backward (producer = the writeback arbiter, consumer =
    // the gather file). ILLEGAL while `!wbr_valid_q`.
    input  logic                             wbr_accept,

    // -----------------------------------------------------------------
    // Status out
    // -----------------------------------------------------------------
    // THE COMPOSED QUIESCENCE CONDITION, and the node's only logic: the AGU
    // holds nothing, the decoupling FIFO is empty, the coalescer holds no
    // entry, the cache side of §5.6.1's kernel-completion condition is met, no
    // gather buffer is claimed, and no writeback is owed. COMBINATIONAL, and
    // deliberately so: every term is a flop output of a leaf, and registering
    // the reduction would give a wires-only node state of its own AND publish
    // the condition a cycle after it became true. Carries no `_q` suffix for
    // exactly that reason (the `mem_rd_slot_staged` precedent).
    //
    // It is a CACHE-SIDE condition in the same sense `l1_cluster`'s is: an
    // accepted-but-undrained store burst is the transport's, and it is
    // reported separately on `st_mem_transport_idle` below rather than folded
    // in here, so this pin keeps meaning exactly what its consumers already
    // read it as.
    output logic                             st_idle,
    // The §5.6.1 condition's TRANSPORT half, from `lsu_mem_if` by wires:
    // nothing held in the external-memory transport — no read staged,
    // submitted or unclaimed, no write buffered, and no command on the bus
    // face. COMBINATIONAL, same classification and same reasons as `st_idle`,
    // so the two compose on one time base.
    output logic                             st_mem_transport_idle,
    // REGISTERED pass-throughs. `st_fifo_count_q` is §5.1's decoupling-FIFO
    // occupancy and `st_fifo_pushes_q` its entry-grain committed push total —
    // the pair §4.3's issue gate reads together, forming the in-transit
    // population as (its own issued total - st_fifo_pushes_q) and adding
    // st_fifo_count_q (no RTL consumer yet). `st_fifo_pushes_q` WRAPS, so that
    // subtraction is modular; it counts ONE PER ACCEPTED OPERATION, at the
    // entry's meta push. See `lsu_addr_fifo`'s port list for the grain note on
    // pairing it with the count, which opens an entry one walk earlier.
    // `st_l1_stall_q` is the cache's own stall vector.
    output logic [$clog2(FIFO_ENTRIES+1)-1:0] st_fifo_count_q,
    output logic [$clog2(FIFO_ENTRIES+1):0]  st_fifo_pushes_q,
    output logic [3:0]                       st_l1_stall_q,
    // The coalescer's entry-retire event, exported verbatim (REGISTERED
    // forward, one cycle per completed entry that has NO GATHER-FILE
    // OBSERVABLE — every store, and a seed-empty load — naming its warp).
    // §4.3's per-warp LSU-outstanding issue gate is its consumer and does not
    // exist yet; every OTHER entry is retired by the gather writeback on
    // `wbr_*_q`, so the two faces partition the entries rather than being two
    // mechanisms for the same ones.
    output logic                             eret_valid_q,
    output logic [WARP_W-1:0]                eret_warp_q,
    // The gather file's §5.2.1 `x0` DROP, exported verbatim (REGISTERED
    // forward, one cycle per dropped buffer, naming its warp). The third of the
    // three events that end a global entry and the only one with no observable
    // on either face above: a load to `x0` with live lanes assembles in full,
    // is released without presenting, and so is invisible on `wbr_*_q` while
    // being none of `eret_*_q`'s business either. §4.3's per-warp
    // LSU-outstanding gate needs all three, and a missing arm here wedges the
    // warp at `ENTRIES` such loads.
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

    // Elaboration guards, in the house static-assert idiom (an instance of a
    // module that does not exist, so a violation fails elaboration under the
    // assertion's NAME and costs nothing when it holds). The relations each
    // leaf owns are guarded inside that leaf; what is guarded HERE is only what
    // the MEETING of two leaves requires — see the header.
    localparam int BAD_WARPS      = ((1 << WARP_W) != NUM_WARPS) ? 1 : 0;
    localparam int BAD_TAG_WIDTH  = (CLIENT_TAG_W < (WARP_W + ENTRY_W)) ? 1 : 0;
    localparam int BAD_DEST_W     = (DEST_W != 5) ? 1 : 0;
    localparam int BAD_BEAT_REC_W = (BEAT_REC_W != (2 * AGEN_BEAT_LANES * WORD_W))
                                    ? 1 : 0;
    // The store payload beat bus: the coalescer's row and the cache's line-port
    // beat are the same eight lanes (see TWO BEAT WIDTHS MEET HERE).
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

    // ---- AGEN <-> addr FIFO (the global push face) --------------------------
    logic                  ag_beat_push_q;
    logic [BEAT_REC_W-1:0] ag_beat_data_q;
    logic                  ag_meta_push_q;
    logic [META_W-1:0]     ag_meta_data_q;
    logic                  fi_entry_free_q;

    // ---- addr FIFO <-> coalescer (the two show-ahead heads and the pops) ----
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

    // ---- coalescer <-> gather file (the claim) ------------------------------
    logic                        co_gcl_valid_q;
    logic [WARP_W-1:0]           co_gcl_warp_q;
    logic [ENTRY_W-1:0]          co_gcl_entry_q;
    logic [DEST_W-1:0]           co_gcl_dest_q;
    logic [LANES-1:0]            co_gcl_mask_q;
    logic [NUM_WARPS*ENTRIES-1:0] gf_busy_q;

    // ---- coalescer <-> L1 (§5.3.3's client face) ----------------------------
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

    // ---- L1 -> gather file (the extraction writeback, two faces) ------------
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

    // =====================================================================
    // Address generation (§5.1)
    // =====================================================================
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

    // =====================================================================
    // The decoupling FIFO (§5.1)
    // =====================================================================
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

    // =====================================================================
    // The coalescing unit (§5.2, §5.2.1's claim gate, §5.3.3's client face)
    // =====================================================================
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

    // =====================================================================
    // The L1 data cache, as one node (§5.3 and below)
    // =====================================================================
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
        // The extraction writeback goes STRAIGHT to the gather file, both
        // faces: the tag the cache echoes IS the buffer index (see THE TAG
        // CONVENTION), so nothing between the two has a decision to make.
        .wb_valid_q        (l1_wb_valid_q),
        .wb_mask_q         (l1_wb_mask_q),
        .wb_tag_q          (l1_wb_tag_q),
        .wbb_valid_q       (l1_wbb_valid_q),
        .wbb_data_q        (l1_wbb_data_q),
        .wbb_srv_q         (l1_wbb_srv_q),
        .wbb_ph_oh_q       (l1_wbb_ph_oh_q),
        .wbb_last_q        (l1_wbb_last_q),
        .wbb_tag_q         (l1_wbb_tag_q),
        // The copy client's face is wires from this node's boundary to the
        // cache's; the arbitration is inside `l1_cluster`.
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

    // =====================================================================
    // The load gather buffer file (§5.2.1)
    // =====================================================================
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

    // =====================================================================
    // The composed quiescence condition — the node's only logic
    // =====================================================================
    // Six terms, one per structure that can hold work. The two that look
    // redundant are not: `co_idle_q` can be set while the cache is still
    // extracting a retired line request into a gather buffer (the coalescer
    // retires at the array's GRANT, the data lands beats later), and
    // `gf_busy_q` can be clear while a dropped `x0` buffer's cache traffic is
    // still in flight. Each term is a flop output of a leaf, so the reduction
    // is combinational off registered state.
    assign st_idle = !busy_q
                     && (st_fifo_count_q == '0)
                     && co_idle_q
                     && l1_st_idle_q
                     && (gf_busy_q == '0)
                     && !wbr_valid_q;

endmodule
