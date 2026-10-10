// sm_top — THE WHOLE SINGLE-SM GPU as one hierarchy node: `sm_outer_cluster`
// (front end + issue/execute/writeback + the §2.6 divergence stack + MULTIPLY +
// SFU), the four dispatch shims, `copy_mem_smem_cluster` (the copy engine, the
// load/store unit with its L1 and Avalon master, and the scratchpad) and
// `tensor_core_cluster` (the orchestrator, the systolic array and TMEM). Given a
// preloaded instruction image and a launch pulse, a real RV32 program with the
// full custom ISA runs end to end with NO MODEL ANYWHERE in the path.
//
// Sim mirror: the whole of `TimingModel` — every stage object it owns, at the
// same boundaries.
//
// THIS NODE IS WIRES ONLY. Four expressions exist here and each is named in the
// wiring inventory below as a FOLD of a producer face into the shape its
// consumer's port declares (the §4.3 parity pair, the gather release, the
// three outstanding-counter reductions); everything else is a named connection.
// The arbitration, the shim translation and the freeze discipline all live one
// level down, in modules that own them.
//
// ---------------------------------------------------------------------
// THE WIRING INVENTORY
//
// Direction R = REGISTERED forward, C = COMBINATIONAL backward (per
// timing_discipline.md), F = a fold this node forms.
//
//   producer face            consumer face                    dir  contract
//   ----------------------   ------------------------------   ---  -----------
//   DISPATCH (§4.4/§4.5's broadcast pull model — each shim self-selects)
//   outer dp_valid_q/        lsu_dispatch, smem-side,          R   the four
//     dp_bundle_q/             tensor_dispatch, copy_dispatch      shims'
//     dp_op_a_q/dp_op_b_q                                          dp_* face
//   outer tmrow_q         -> tensor_dispatch tmrow_q           R   the §2.2
//                                                                  resolved row;
//                                                                  the shim's own
//                                                                  pipe_delay
//                                                                  applies the
//                                                                  operand-collect
//                                                                  rank
//   outer cps_valid_q     -> copy_dispatch cps_valid_q         R   §2.7.1's
//                                                                  CPSHAPE marker;
//                                                                  same rank rule
//   lch_valid             -> copy_dispatch lch_valid           R   §2.7.1's
//                                                                  shape-file clear
//   lsu_dispatch op_*_q   -> memory cluster op_*_q             R   §5.1's
//                                                                  operation face
//   tensor_dispatch       -> tensor cluster disp_valid_q/      R   §4.6.1's
//     disp_*                   disp_cmd_q                          command push
//   copy_dispatch acc_*_q -> memory cluster cp_acc_*_q         R   §2.7.2's
//                                                                  descriptor
//
//   SHARED-MEMORY ROUTE (§2.4/§5.1/§5.7 — smem_front sits BETWEEN the two)
//   memory s_beat_push_q/  -> smem_front s_beat_push_q/        R   the AGU's
//     s_beat_data_q/            s_beat_data_q/                     beat/meta
//     s_meta_push_q/            s_meta_push_q/                     record pair
//     s_meta_data_q             s_meta_data_q
//   smem_front             -> memory s_entry_free_q            R   the AGU's
//     s_entry_free_q                                               pre-walk gate
//   smem_front fifo_push/  -> memory sm_fifo_push/             R   §5.7's SIMT
//     fifo_entry                sm_fifo_entry                      queue push
//   memory sm_fifo_size_q  -> smem_front fifo_size_q           R   the committed
//                                                                  occupancy the
//                                                                  gate counts
//                                                                  against
//
//   WRITEBACK CLIENTS (§4.7 — into the arbiter inside sm_outer_cluster)
//   memory wbr_*_q         -> outer wbr_*_q                    R   the gather
//   outer wbr_accept       -> memory wbr_accept                C   file's tier-1
//                                                                  client
//   memory sm_wb_*_q       -> outer swb_*_q                    R   the scratchpad
//   outer swb_take         -> memory sm_wb_take                C   client
//
//   SCOREBOARD COMPLETIONS (§4.6.1/§4.6.2/§5.2/§5.2.1, §8)
//   tensor comp_valid/warp -> outer tcomp_valid/tcomp_warp     C   row 22
//   memory cp_comp_*_q     -> outer ccomp_*_q                  R   row 26
//   (fold) gdec_valid      -> outer gdec_valid/gdec_warp       F   row 28 — see
//                                                                  THE GATHER
//                                                                  RELEASE below
//   memory gxd_*_q         -> outer gxd_*_q                    R   §5.2.1's x0
//                                                                  drop — see
//                                                                  THE GATHER
//                                                                  RELEASE below
//   memory eret_*_q        -> outer eret_*_q                   R   row 29
//
//   §4.3 OCCUPANCY GATES (each producer's committed depth + its wrapping total)
//   tensor size_q/pushes_q -> outer ten_size_q/ten_pushes_q    R   row 21(b)
//   memory cp_fifo_size_q/ -> outer cp_size_q/cp_pushes_q/     R   §4.6.2
//     cp_fifo_pushes_q/         cp_full_q
//     cp_fifo_full_q
//   memory st_fifo_count_q/-> outer st_fifo_count_q/           R   §5.1
//     st_fifo_pushes_q          st_fifo_pushes_q
//   memory sm_fifo_size_q/ -> outer sm_fifo_size_q/            R   §5.7 (the
//     sm_completions_q/         sm_completions_q/                  SHLD deadline
//     sm_store_path_            sm_store_path_quiescent_q          gate + §4.9)
//     quiescent_q
//   (fold) par_conflict    -> outer par_conflict               F   §4.3/§7.1 —
//                                                                  see THE PARITY
//                                                                  FOLD below
//
//   TMEMRD SIDE FILE (§4.6/§7.1)
//   outer tm_req/          -> tensor rd_valid_q/rd_row_q       C-fwd the ALU's
//     tm_req_row                                                   EX0 query
//   tensor rd_data_q       -> +1 rank -> outer tm_row          R   the row the
//                                                                  ALU's EX3
//                                                                  writeback mux
//                                                                  selects
//
//   The +1 rank is this composition's, and it is load-bearing: the port
//   answers in two cycles (grant at c0, presented at c2 — tensor_mem's
//   documented read timing) while the ALU captures at EX3, THREE cycles
//   after its EX0 grant. An isolated read survives the gap on `rd_data_q`'s
//   hold, but two grants one cycle apart would overwrite the older row a
//   cycle before its EX3 capture. The rank sits on the RETURN side because
//   the request side is arbitrated by §7.1's drain-parity gate — delaying the
//   grant would shift the read against the published parity and void the
//   no-collision guarantee, while delaying the data
//   leaves the arbitration exactly as the gate assumes.
//
//   SCRATCHPAD STREAMER (§5.7, timing_discipline.md row 21(a))
//   tensor smem_rd_en/     -> memory sm_strm_rd_en/            C-fwd the RAM
//     smem_rd_addr              sm_strm_rd_addr                    address port
//   memory sm_strm_rd_     -> tensor smem_rd_data_q            R   the bank row
//     data_q
//   tensor smem_owned_q    -> memory sm_strm_owned_q           R   the committed
//                                                                  grant
//   tensor smem_acquire    -> memory sm_strm_acquire           C   the tie the
//                                                                  streamer wins
//   memory sm_strm_port_   -> tensor smem_port_busy_q          R   read BEFORE
//     busy_q                                                       acquiring
//
// ---------------------------------------------------------------------
// THE PARITY FOLD (§4.3/§7.1)
//
// `tensor_drain` publishes its three-ahead drain read as a valid + a PARITY
// BIT — three because the scheduler evaluates the gate in its SELECT rank and
// the TMEMRD it admits presents its row query three edges later;
// `warp_scheduler` reads a two-bit vector INDEXED BY THE CANDIDATE'S OWN
// resolved row parity (`par_conflict[v_par]`, where `v_par` is the row's LSB).
// The fold is therefore a decode of one bit into a one-hot pair:
//
//   par_conflict[1] = the ODD slice is claimed  = valid && parity
//   par_conflict[0] = the EVEN slice is claimed = valid && !parity
//
// Both bits are zero while the drain publishes nothing, which opens the gate —
// the correct idle posture, since `tensor_mem`'s slices are free.
//
// ---------------------------------------------------------------------
// THE GATHER RELEASE, AND THE DROP THE RELEASE CANNOT SEE
// (§5.2.1, timing_discipline.md row 28)
//
// `scoreboard`'s `gdec_*` edge is the gather file's WRITEBACK RELEASE, which is
// COMBINATIONAL backward: the release is known within the cycle the arbiter
// grants it, and `lsu_gather_file` publishes no release pin of its own — the
// grant IS the event. So the fold is the conjunction of the presentation and
// its grant, with the warp read off the presentation:
//
//   gdec_valid = wbr_valid_q && wbr_accept       gdec_warp = wbr_warp_q
//
// Both terms are this node's own wires (one a memory-cluster output, one an
// `sm_outer_cluster` output), so the fold introduces no new edge — it names an
// event that already exists on the boundary.
//
// THE FOLD IS NOT THE WHOLE STORY, AND ASSUMING IT WAS IS A COUNTER LEAK.
// §5.2.1's `x0` DROP ends an entry with no grant at all: a global load whose
// `rd` is `x0` and which has at least one live lane claims a buffer, runs the
// access in full, and is released WITHOUT EVER PRESENTING. No `wbr_accept` ever
// fires for it, so the conjunction above is blind to it, and a warp that issued
// `GATHER_ENTRIES` such loads would sit at its §4.3 cap forever. That edge is
// therefore a face of its own — `gxd_*_q`, REGISTERED forward from the gather
// file straight through to the scoreboard's third LSU decrement arm, wires the
// whole way and folded nowhere. It is deliberately outside the freeze: neither
// `lsu_cluster` nor `scoreboard` takes `wb_stall_q`, and the drop fires on
// frozen cycles (unlike the release, which cannot, because an arbiter that
// preempts a due writeback grants nothing to the gather file).
//
// ---------------------------------------------------------------------
// THE FREEZE ASYMMETRY (§4.7) — LOAD-BEARING, AND DELIBERATELY UNEVEN
//
// The freeze is REGISTERED: `wb_arbiter` computes the §4.7 stall equation
// combinationally off its clients' registered faces and lands it in a bank of
// identical one-rank replicas, `wb_stall_q`, so the whole domain holds its
// state at the edge ending the cycle AFTER the collision. The asymmetry below
// is unchanged by that — the same members freeze and the same ones do not; only
// the edge on which they freeze moves by one. The lag itself is covered inside
// the fixed units: each keeps a skid rank behind its result rank and selects
// between them under its own replica, presenting one face to the arbiter.
//
// The bank is what makes the wire routable at the whole-SM scale: a
// combinational cone cannot be register-duplicated, a registered one can. Every
// consumer takes exactly ONE index — a second rank anywhere would lag two
// cycles and break the depth the skid is sized for — and this node holds the
// tail of a map whose head is in `issue_cluster`'s header:
//
//    8  `u_lsu_dispatch`     the LDST shim's dedup gate
//    9  `u_tensor_dispatch`  the TENSOR shim's gate and row-sideband rank
//   10  `u_copy_dispatch`    the COPY shim's gate and marker rank
//   11  `u_mem`              the copy engine's `cp_stall`
//   12  the TMEMRD return rank below
//   13 ..                    `u_tensor`, a CONTIGUOUS SLICE: the tensor
//                            cluster holds more frozen registers than the
//                            rest of the SM together, so it takes one replica
//                            per sub-unit and one per PE row rather than one
//                            for the whole cluster — and `tensor_stage`, whose
//                            staging buffer is the densest clock-enable load
//                            in the SM, splits its own share further, one
//                            replica per tile store.
//                            `tensor_core_cluster`'s FREEZE section holds that
//                            inner map and `tensor_stage`'s holds the map
//                            inside it.
//
// Two of those entries are FREEZES of whole units — `tensor_core_cluster`'s
// `stall` and the copy engine's `cp_stall` — and they are the only two here.
// The three units this node skips each skip the freeze for their own reason:
//
//   `lsu_cluster` HAS NO FREEZE PORT. Its producer spaces presentations
//   instead (§4.3's LDST countdown), and a freeze synthesized for it would
//   drop queue entries mid-walk.
//   `smem_unit` is STRUCTURALLY EXEMPT (§4.7's exemption bullet): the
//   scratchpad's writeback is a loser-holds client of the same arbiter, so
//   freezing it would deadlock the stall it is a party to.
//   The four SHIMS take `wb_stall_q` as a DEDUP GATE, not a freeze:
//   `!wb_stall_q` selects the one cycle of a held presentation on which the
//   one-cycle push fires (each shim's header derives it, and the derivation is
//   indifferent to the registration because the face's producer keys on the
//   same net). `smem_front` has no such pin at all, because its input is the
//   AGU's push face, which `lsu_dispatch` has already deduplicated.
//
// Making the fan-out uniform in either direction is a bug, not a cleanup.
//
// STALL_REPL == 1 IS THE OTHER LEGAL SHAPE: one flop for the whole domain,
// carried by a dedicated high-fan-out distribution network instead of by
// replication. Every scalar index in the map resolves to 0 through
// `stall_idx()` and the tensor slice becomes a fan-out of replica 0, so the map
// is written the one way and the collapse is a width choice made here. The
// asymmetry above is untouched by it: the same members freeze and the same ones
// do not. `wb_arbiter` keeps the stall EQUATION as a named node in either
// shape, so a physical assignment can target the equation rather than its
// replicas.
//
// ---------------------------------------------------------------------
// THE HOST CONTROL PLANE IS STILL ABSENT (§6.2/§6.3/§6.7)
//
// No CSR block and no DMA engine exist, so their faces leave this node as
// harness ports: §4.1's image write port, §6.3's argument preload, §2.3.3's SFU
// table image, §6.2's launch pulse, §6.6's TMEM zero-sweep start, and the
// Avalon-MM master that a system integration attaches to the HPS bridge. The
// panic controller (D5) does not exist either, so `panic_issue_inhibit` and
// `fl_flush` are inputs a harness ties low and the two panic REPORT faces leave
// the node for observation.
//
// NO STORAGE IS THIS NODE'S. The composed total is the members': 72 M10K in the
// outer loop (the GPRF's 64 bank replicas + the 8-block instruction image) plus
// the SFU's table/descriptor image, 135 M10K in the copy/memory/scratchpad
// cluster, the tensor cluster's TMEM slices, `reconv_stack`'s 56 MLABs, and the
// MLAB/DSP costs of the multiply, SFU and tensor datapaths.
module sm_top #(
    // Resident warps and the warp tag (spec §3). Every member's own warp width
    // comes from its package; the guards below pin the five to one value.
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,

    // §4.2's per-warp instruction-buffer depth and §4.1's image size.
    parameter int unsigned IB_DEPTH   = 3,
    parameter int unsigned IMEM_WORDS = 8192,

    // §2.6's `divergence_stack_depth` (a power of two >= 2).
    parameter int unsigned RECONV_DEPTH = 32,

    // The §4.3 gate geometry. Each cap must equal the depth of the producer it
    // gates, and here BOTH sides are present — so each value below is passed to
    // the scheduler AND to its producer, and the ones a producer takes from its
    // package instead are pinned by an elaboration guard.
    parameter int unsigned GATHER_ENTRIES    = 4,
    parameter int unsigned LDST_FIFO_ENTRIES = 4,
    parameter int unsigned SMEM_FIFO_DEPTH   = smem_pkg::FIFO_DEPTH,
    parameter int unsigned TENSOR_FIFO_DEPTH = tensor_pkg::TENSOR_FIFO_DEPTH,
    parameter int unsigned COPY_FIFO_DEPTH   = 16,
    parameter int unsigned LC_W              = 16,

    // §5.1's address-generation cadence, shared by the AGU's shared-memory push
    // face and the front end that assembles it.
    parameter int unsigned AGEN_BEAT_LANES = 8,

    // §4.7's writeback-stall replica count: the width of `wb_arbiter`'s flop
    // bank and the design's one physical shape knob (header: THE FREEZE
    // ASYMMETRY). The default is one replica per freeze-domain consumer — 13
    // scalar consumers plus the tensor cluster's slice, whose width
    // `tensor_core_cluster`'s FREEZE map fixes. The only other legal value is
    // 1, the collapsed single flop. Behaviourally identical either way: every
    // replica carries the same bit on every cycle.
    parameter int unsigned STALL_REPL =
        13 + 3 * dispatch_pkg::WB_SKID_REPL
           + (tensor_pkg::TENSOR_ARRAY_DIM + 5
              + (2 * tensor_pkg::TENSOR_STAGE_PAIR_SLOTS + 1))
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // =====================================================================
    // Host control plane (harness-driven — no CSR block / DMA engine yet)
    // =====================================================================

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // One pulse, four consumers: the fetch PC file and residency, the
    // scheduler's residency plane, §2.6's divergence state, and §2.7.1's copy
    // shape file.
    input  logic                                   lch_valid,
    input  logic [31:0]                            lch_pc,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- §6.4 SM identity straps in (constant per instance) ---------------
    // `soc_top` ties sm_id to the instance index and num_sms to NUM_SMS; a
    // single-SM composition ties 0 and 1.
    input  logic [7:0]                             sm_id,
    input  logic [7:0]                             num_sms,

    // ---- program load in (REGISTERED forward, §4.1) -----------------------
    // `instr_mem`'s second port, idle during execution. No backpressure.
    input  logic                                   im_we,
    input  logic [$clog2(IMEM_WORDS)-1:0]          im_waddr,
    input  logic [31:0]                            im_wdata,

    // ---- argument preload in (REGISTERED forward, §6.3) -------------------
    // INPUT CONTRACT: machine-idle only, never with `pl_reg == 0`.
    input  logic                                   pl_we,
    input  logic [dispatch_pkg::WARP_W-1:0]        pl_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        pl_reg,
    input  logic [dispatch_pkg::WORD_W-1:0]        pl_data,

    // ---- SFU table/descriptor load in (§2.3.3/§6.2) -----------------------
    // INPUT CONTRACT: before launch.
    input  logic                                   tl_wen,
    input  logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    input  logic [dispatch_pkg::WORD_W-1:0]        tl_data,

    // ---- TMEM zero sweep in (REGISTERED forward pulse, §6.6) --------------
    // CTRL.RESET / the kernel-launch hook. Its eventual producer is the host
    // control plane, so it leaves the node with the other three load faces
    // rather than being tied off here.
    input  logic                                   zero_start,

    // ---- panic control in (§4.8.1; PROVISIONAL — no controller exists) ----
    // Harness-tied low. CONTRACT: an inhibit without the same-cycle flush lets
    // the held issue present once more (`warp_scheduler`'s header).
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // =====================================================================
    // Grid barrier (§4.9.1) — the SM's two faces on the sync node
    // =====================================================================

    // ---- ready out (REGISTERED forward) -----------------------------------
    // §4.9.1's SM-local ready condition, whole: every RESIDENT warp parked on
    // the grid plane (`warp_scheduler`'s registered predicate) AND the §6.5
    // drain predicate MINUS warp-inactivity — the write buffer, MSHRs and the
    // external-memory interface idle, the shared-memory store path quiescent,
    // the copy engine quiescent with no outstanding copies, the tensor
    // pipeline empty with no outstanding tensor ops, and the TMEM zero sweep
    // done. `all_inactive` is DELIBERATELY not a term: a parked warp is
    // resident, and a fully retired SM joins the release condition through the
    // composition's own `all_inactive` plane instead (§4.9.1's
    // ready-or-retired).
    //
    // MONOTONE UNTIL RELEASE, by construction rather than by hysteresis: with
    // every warp parked the SM issues nothing, so no drain term can go from
    // quiet back to busy. Its ONE fall is the release's — see
    // `warp_scheduler`'s `gbar_all_arrived_q`, which forces a low the cycle
    // after a grant so the node can re-arm.
    output logic                                   gbar_ready_q,

    // ---- drain out (REGISTERED forward) -----------------------------------
    // The SAME conjunction `gbar_ready_q` ANDs, exported on its own. §4.9.1's
    // release condition is "every SM ready OR RETIRED", and retired there means
    // §6.5 `DONE` — which includes the drain. `all_inactive` alone rises at the
    // ECALL's DISPATCH, several cycles before the last store reaches external
    // memory, so a node joining on `all_inactive` by itself could release
    // before a retiring SM's bytes landed and let a released sibling read
    // them stale. The sync node therefore ANDs this plane into its retired arm.
    // §6.5's stated-once rule is respected: the conjunction has ONE home
    // (`gbar_drained` below) and two consumers, each with its own output
    // register, so both planes reach the node on the same schedule.
    output logic                                   gbar_drained_q,

    // ---- release in (REGISTERED forward, one cycle wide) ------------------
    // The sync node's grant. It has TWO consumers and they are ONE event, not
    // a sequence: the scheduler's plane clear and the L1 flash invalidate,
    // driven off this same pin with no rank between them, so no released warp
    // can race the invalidate (§4.9.1: "the clear and the invalidate are the
    // release event, not a follow-on sequence"). In a single-SM composition
    // the platform plays the node — `SmTopHarness` runs `gbar_sync_node`'s
    // ranks (input rank, fire, release register), so this pin rises two
    // cycles after `gbar_ready_q` — which is what gives a standalone SM the
    // num_sms == 1 self-release semantics with no special case in here.
    input  logic                                   gbar_release,

    // =====================================================================
    // Avalon-MM master (§5.6.1) — the external-memory attach
    // =====================================================================
    output logic                                   avl_read,
    output logic                                   avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]             avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0]       avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]         avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]           avl_byteenable,
    input  logic                                   avl_waitrequest,
    input  logic                                   avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]         avl_readdata,

    // =====================================================================
    // Status out (§6.5/§6.6's drain predicates)
    // =====================================================================
    // §6.5's termination is `all_inactive` PLUS a quiet machine: every long-
    // latency structure drained. The per-warp planes leave the node beside the
    // folded bits so a stuck warp is identifiable, not just detectable.
    output logic [NUM_WARPS-1:0]                   active_q,
    output logic                                   all_inactive,
    output logic                                   lsu_idle,
    // §5.6.1's TRANSPORT half, beside `lsu_idle`'s cache half: no external-
    // memory transaction is held in the SM's transport — no read staged,
    // submitted or unclaimed, no write buffered, and no command on the Avalon
    // face. COMBINATIONAL, as `lsu_idle` is. It cannot see past the port: a
    // write is posted (§5.6.1 defines no write response), so this asserting
    // means every write has been handed to the port, not that the bytes have
    // landed in the array.
    output logic                                   mem_transport_idle,
    output logic                                   lsu_busy_q,
    output logic                                   smem_store_quiescent_q,
    output logic                                   copy_busy_q,
    output logic                                   tensor_empty,
    output logic                                   tmem_zero_busy_q,
    output logic                                   any_outstanding_tensor,
    output logic                                   any_outstanding_copy,
    output logic                                   any_outstanding_lsu,
    output logic [NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0] pending_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q,

    // =====================================================================
    // Panic report out (§4.8.1; PROVISIONAL — the controller's future input)
    // =====================================================================
    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,
    output logic                                   pn_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        pn_warp,
    output logic [31:0]                            pn_pc,
    output logic [3:0]                             pn_cause,

    // =====================================================================
    // Observability out (no consumer in the design)
    // =====================================================================
    // The dispatch face is the architectural trace at this boundary — one
    // record per executed instruction, with the GPRF read data beside it — and
    // the arbiter/redirect/head group is what the standing composition
    // invariants are written over.
    output logic                                   dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_a_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_b_q,
    output logic [NUM_WARPS-1:0]                   hd0_valid_q,
    output logic [NUM_WARPS-1:0]                   hd1_valid_q,
    output logic [NUM_WARPS-1:0]                   hd_pop,
    output logic [NUM_WARPS-1:0]                   ib_full_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,
    output logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,
    output logic                                   rdr_alu_valid,
    output logic                                   rdr_walk_valid,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_take,
    output logic                                   dv_valid_q,
    output logic                                   dv_due_q,
    output logic                                   dv_take,
    output logic                                   dv_busy_q,
    output logic                                   gwb_valid_q,
    output logic                                   gwb_accept,
    output logic                                   swb_valid_q,
    output logic                                   swb_take,
    output logic                                   cmt_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        cmt_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         cmt_mask_q,
    // The §4.7 global freeze (REGISTERED backward), exported so a testbench
    // can see the cycles the whole machine is frozen on. Replica 0 of the bank
    // — every replica carries the same bit, and the in-design fan-out is the
    // index map in THE FREEZE ASYMMETRY.
    output logic                                   wb_stall_q,
    // The two TMEMRD arbitration observables (§7.1): `tensor_mem`'s port
    // conflict, which gate-obeying traffic must never see, and the read port's
    // own data valid, which the ALU's face has no pin for.
    output logic                                   obs_tmemrd_stall,
    output logic                                   obs_tmemrd_data_valid_q,
    // The streamer's §5.7 request term, which the scratchpad has no port for
    // (the `tensor_smem_cluster` precedent: re-exported so the handshake stays
    // interpretable at this boundary).
    output logic                                   obs_strm_req
);

    // Geometry aliases (no import — the frontend-intersection subset,
    // rtl_coding_standard.md § Imports).
    localparam int unsigned LANES  = dispatch_pkg::LANES;
    localparam int unsigned WORD_W = dispatch_pkg::WORD_W;
    localparam int unsigned DEST_W = dispatch_pkg::DEST_W;

    // The AGU's shared-memory push record widths, as both `lsu_cluster` and
    // `smem_front` derive them.
    localparam int unsigned BEAT_REC_W = 2 * AGEN_BEAT_LANES * WORD_W;
    localparam int unsigned META_W     = LANES + 1 + 2 + 1 + DEST_W + WARP_W;

    // The four §4.3 occupancy pin widths, one per producer.
    localparam int unsigned TEN_SIZE_W = $clog2(TENSOR_FIFO_DEPTH + 1);
    localparam int unsigned CP_SIZE_W  = $clog2(COPY_FIFO_DEPTH + 1);
    localparam int unsigned ST_SIZE_W  = $clog2(LDST_FIFO_ENTRIES + 1);
    localparam int unsigned SM_SIZE_W  = $clog2(SMEM_FIFO_DEPTH + 1);

    // =========================================================================
    // Elaboration guards — the cross-cluster agreements the wiring assumes
    // =========================================================================
    // Every member reads its own geometry from its own package (the package
    // layer is a forest, rtl_coding_standard.md § Packages), so this node is
    // the first place all five are visible at once and therefore the merge
    // point where their agreement is checked. Each guard below covers a
    // connection whose failure mode is a SILENT width truncation rather than an
    // elaboration error.
    localparam int BAD_WARP_W =
        ((WARP_W != issue_pkg::WARP_W)
         || (WARP_W != dispatch_pkg::WARP_W)
         || (WARP_W != lsu_pkg::WARP_W)
         || (WARP_W != smem_pkg::WARP_W)
         || (WARP_W != tensor_pkg::TENSOR_WARP_W)) ? 1 : 0;
    localparam int BAD_NUM_WARPS =
        ((NUM_WARPS != issue_pkg::NUM_WARPS)
         || (NUM_WARPS != dispatch_pkg::NUM_WARPS)
         || (NUM_WARPS != lsu_pkg::NUM_WARPS)) ? 1 : 0;
    localparam int BAD_DEST_W = ((DEST_W != smem_pkg::DEST_W)
                                 || (DEST_W != issue_pkg::DEST_W)) ? 1 : 0;
    localparam int BAD_LANES  = ((LANES != smem_pkg::LANES)
                                 || (WORD_W != smem_pkg::WORD_W)) ? 1 : 0;
    // §5.7's queue depth is a PACKAGE constant inside `smem_unit`, so the
    // scheduler's cap is the only place it can be overridden and the two must
    // be pinned to each other.
    localparam int BAD_SMEM_DEPTH =
        (SMEM_FIFO_DEPTH != smem_pkg::FIFO_DEPTH) ? 1 : 0;
    // The TMEMRD row is a whole GPRF row of the ALU's writeback mux (§7.1's
    // TMEM_COLS INT32 accumulators == §2.6's LANES words), and its row index is
    // the ALU's hard-coded 12-bit query field.
    localparam int BAD_TMEM_ROW =
        ((tensor_pkg::TMEM_FULL_ROW_BITS != dispatch_pkg::OPERAND_W)
         || (tensor_pkg::TMEM_ROW_W != 12)) ? 1 : 0;
    // The scratchpad streamer's read port: the tensor cluster and the
    // scratchpad each name the bank-row geometry from their own package.
    localparam int BAD_STRM =
        ((tensor_pkg::SMEM_ADDR_W != smem_pkg::ADDR_W)
         || ((tensor_pkg::SMEM_BANKS * 32) != smem_pkg::BANK_ROW_BITS)) ? 1 : 0;

    generate
    if (BAD_WARP_W != 0) begin : g_warp_w_guard
        sm_top_warp_width_must_agree_across_every_member_package u_static_assert ();
    end
    if (BAD_NUM_WARPS != 0) begin : g_num_warps_guard
        sm_top_resident_warp_count_must_agree_across_every_member_package u_static_assert ();
    end
    if (BAD_DEST_W != 0) begin : g_dest_w_guard
        sm_top_destination_register_width_must_agree_across_members u_static_assert ();
    end
    if (BAD_LANES != 0) begin : g_lanes_guard
        sm_top_lane_geometry_must_agree_across_members u_static_assert ();
    end
    if (BAD_SMEM_DEPTH != 0) begin : g_smem_depth_guard
        sm_top_scratchpad_queue_depth_must_match_the_issue_side_gate u_static_assert ();
    end
    if (BAD_TMEM_ROW != 0) begin : g_tmem_row_guard
        sm_top_tmem_row_must_be_one_gprf_row_at_a_twelve_bit_index u_static_assert ();
    end
    if (BAD_STRM != 0) begin : g_strm_guard
        sm_top_streamer_read_port_geometry_must_agree u_static_assert ();
    end
    endgenerate

    // =========================================================================
    // Internal faces
    // =========================================================================

    // ---- issue-face sidebands (outer -> the two shims that delay them) ------
    logic [tensor_pkg::TMEM_ROW_W-1:0] tmrow_q;
    logic                              cps_valid_q;

    // ---- the LDST operation face (lsu_dispatch -> memory cluster) ----------
    logic                    op_valid_q;
    logic [WARP_W-1:0]       op_warp_q;
    logic [DEST_W-1:0]       op_dest_q;
    logic                    op_is_store_q;
    logic                    op_is_shared_q;
    logic [1:0]              op_size_q;
    logic                    op_signed_q;
    logic [LANES-1:0]        op_mask_q;
    logic [WORD_W-1:0]       op_imm_q;
    logic [LANES*WORD_W-1:0] op_base_q;
    logic [LANES*WORD_W-1:0] op_stdata_q;

    // ---- the shared-memory route (memory cluster <-> smem_front <-> ...) ---
    logic                    s_beat_push_q;
    logic [BEAT_REC_W-1:0]   s_beat_data_q;
    logic                    s_meta_push_q;
    logic [META_W-1:0]       s_meta_data_q;
    logic                    s_entry_free_q;
    logic                    sm_fifo_push;
    smem_pkg::smem_fifo_entry_t sm_fifo_entry;
    logic [SM_SIZE_W-1:0]    sm_fifo_size_q;

    // ---- the tensor dispatch face (tensor_dispatch -> tensor cluster) ------
    logic                    tn_disp_valid_q;
    tensor_pkg::tensor_cmd_t tn_disp_cmd_q;

    // ---- the copy descriptor face (copy_dispatch -> memory cluster) --------
    logic                    cp_acc_valid_q;
    logic [WARP_W-1:0]       cp_acc_warp_q;
    logic [31:0]             cp_acc_g_q;
    logic [31:0]             cp_acc_d_q;
    logic [31:0]             cp_acc_s_q;
    logic [15:0]             cp_acc_l_q;
    logic [11:0]             cp_acc_r_q;
    logic [3:0]              cp_acc_mode_q;

    // ---- the writeback clients (memory cluster -> the §4.7 arbiter) --------
    logic [WARP_W-1:0]       wbr_warp_q;
    logic [DEST_W-1:0]       wbr_dest_q;
    logic [LANES-1:0]        wbr_mask_q;
    logic [LANES*WORD_W-1:0] wbr_data_q;
    logic [WARP_W-1:0]       swb_warp_q;
    logic [DEST_W-1:0]       swb_dest_q;
    logic [LANES*WORD_W-1:0] swb_data_q;

    // ---- the §4.3 occupancy pins (each producer -> the scheduler) ----------
    logic [TEN_SIZE_W-1:0]   ten_size_q;
    logic [TEN_SIZE_W:0]     ten_pushes_q;
    logic [CP_SIZE_W-1:0]    cp_size_q;
    logic [CP_SIZE_W:0]      cp_pushes_q;
    logic                    cp_full_q;
    logic [ST_SIZE_W-1:0]    st_fifo_count_q;
    logic [ST_SIZE_W:0]      st_fifo_pushes_q;
    logic [SM_SIZE_W:0]      sm_completions_q;
    logic                    drain_parity_valid_q;
    logic                    drain_parity_q;
    logic [1:0]              par_conflict;

    // ---- §4.9.1's SM-local all-arrived predicate (the scheduler's) ---------
    logic                    gbar_all_arrived_q;

    // ---- the scoreboard completion edges -----------------------------------
    logic                    tcomp_valid;
    logic [WARP_W-1:0]       tcomp_warp;
    tensor_pkg::tensor_op_e  tcomp_op;
    logic                    ccomp_valid_q;
    logic [WARP_W-1:0]       ccomp_warp_q;
    logic                    gdec_valid;
    logic                    gxd_valid_q;
    logic [WARP_W-1:0]       gxd_warp_q;
    logic                    eret_valid_q;
    logic [WARP_W-1:0]       eret_warp_q;

    // ---- the §4.7 freeze replica bank (header: THE FREEZE ASYMMETRY) -------
    // `wb_arbiter`'s registered stall, one identical replica per freeze-domain
    // consumer in the whole composition. The index map is absolute: 0..4 are
    // `issue_cluster`'s, 5..7 `sm_outer_cluster`'s, 8..12 this node's scalar
    // consumers, 13..24 the three wide units' WB_SKID_REPL-wide skid-select
    // slices (ALU, multiply, SFU), and 25 upward the tensor cluster's
    // contiguous slice.
    localparam int unsigned WB_STALL_LSU_SHIM    = 8;
    localparam int unsigned WB_STALL_TENSOR_SHIM = 9;
    localparam int unsigned WB_STALL_COPY_SHIM   = 10;
    localparam int unsigned WB_STALL_COPY        = 11;
    localparam int unsigned WB_STALL_TMROW_RET   = 12;
    localparam int unsigned WB_STALL_TENSOR      = 25;

    // The tensor cluster's slice width, and the bank width the whole map
    // needs. `tensor_core_cluster` guards the first against its own FREEZE
    // map, so a drift between the two is an elaboration error, not a miswire.
    // `tensor_stage`'s share of that slice is one replica per tile store plus
    // one for its control state, which its own FREEZE map guards.
    localparam int unsigned TENSOR_STAGE_STALL_REPL =
        2 * tensor_pkg::TENSOR_STAGE_PAIR_SLOTS + 1;
    localparam int unsigned TENSOR_STALL_REPL =
        tensor_pkg::TENSOR_ARRAY_DIM + 5 + TENSOR_STAGE_STALL_REPL;
    localparam int unsigned STALL_REPL_FULL   = WB_STALL_TENSOR + TENSOR_STALL_REPL;

    // Index selector: the absolute map above, or replica 0 when the bank has
    // collapsed to a single flop (header).
    function automatic int unsigned stall_idx(input int unsigned idx);
        stall_idx = (STALL_REPL == 1) ? 0 : idx;
    endfunction

    // Elaboration guard, in the house static-assert idiom: the two legal
    // shapes are the full per-consumer bank and the single collapsed flop.
    localparam int BAD_STALL_REPL =
        (STALL_REPL != 1 && STALL_REPL < STALL_REPL_FULL) ? 1 : 0;
    generate
    if (BAD_STALL_REPL != 0) begin : g_stall_repl_guard
        sm_top_stall_bank_must_be_one_flop_or_cover_the_whole_map u_static_assert ();
    end
    endgenerate

    logic [STALL_REPL-1:0]   wb_stall_repl_q;

    // The tensor cluster's replicas: its slice of the bank, or a fan-out of
    // the single flop.
    logic [TENSOR_STALL_REPL-1:0] tensor_stall_q;
    generate
    if (STALL_REPL == 1) begin : g_tensor_stall_one
        assign tensor_stall_q = {TENSOR_STALL_REPL{wb_stall_repl_q[0]}};
    end else begin : g_tensor_stall_bank
        assign tensor_stall_q = wb_stall_repl_q[WB_STALL_TENSOR +: TENSOR_STALL_REPL];
    end
    endgenerate

    // The single-bit export: replica 0, the same index `issue_cluster` gives
    // `opcol`. Every replica carries
    // the same bit, so which one leaves the node is observability, not
    // semantics.
    assign wb_stall_q = wb_stall_repl_q[0];

    // ---- the TMEMRD side file (§4.6/§7.1) ----------------------------------
    logic                    tm_req;
    logic [11:0]             tm_req_row;
    logic [dispatch_pkg::OPERAND_W-1:0] tm_row_port_q;
    logic [dispatch_pkg::OPERAND_W-1:0] tm_row;

    // The composition-owned return rank (header: TMEMRD SIDE FILE),
    // freeze-gated: both endpoints live in freeze-gated logical time
    // (`tensor_mem` advances every register under `!stall` and the ALU's EX
    // pipe freezes on the same wire), so the rank must too — a free-running
    // copy would advance past a row whose EX3 capture is frozen behind it
    // and hand that grant its successor's row. Gated, every grant pattern
    // reduces to a pure logical-time pipeline: grant +2 (port) +1 (rank)
    // = EX3 exactly, and the port's hold covers the gaps.
    always_ff @(posedge clk) begin
        if (!wb_stall_repl_q[stall_idx(WB_STALL_TMROW_RET)]) begin
            tm_row <= tm_row_port_q;
        end
    end

    // ---- the scratchpad streamer read port (§5.7, row 21(a)) ---------------
    logic                    strm_rd_en;
    logic [smem_pkg::ADDR_W-1:0] strm_rd_addr;
    logic [smem_pkg::BANK_ROW_BITS-1:0] strm_rd_data_q;
    logic                    strm_owned_q;
    logic                    strm_acquire;
    logic                    strm_port_busy_q;

    // ---- the unconsumed member outputs (sunk below) ------------------------
    // Declared here rather than beside the sinks so every instantiation's
    // connections are declared before use.
    logic                           unused_was_frozen_q;
    logic                           unused_is_valid_q;
    dispatch_pkg::dispatch_bundle_t unused_is_bundle_q;
    logic                           unused_shld_valid_q;
    logic [LC_W-1:0]                unused_shld_deadline_q;
    logic [LC_W-1:0]                unused_logical_cycle_q;
    logic                           unused_deact_valid_q;
    logic [WARP_W-1:0]              unused_deact_warp_q;
    logic [NUM_WARPS-1:0]           unused_bs_clear;
    logic [NUM_WARPS-1:0]           unused_sb_set_oh;
    logic [NUM_WARPS-1:0][DEST_W-1:0] unused_sb_set_reg_w;
    logic [NUM_WARPS-1:0]           unused_rdz_clear;
    logic                           unused_fd_valid_q;
    logic [WARP_W-1:0]              unused_fd_warp_q;
    logic [31:0]                    unused_fd_pc_q;
    logic [31:0]                    unused_fd_instr_q;
    logic                           unused_fetch_busy_q;
    logic                           unused_arr_taken;
    logic [31:0]                    unused_arr_next_pc;
    logic                           unused_skip_backpressure;
    logic                           unused_skip_all_full;
    logic [NUM_WARPS-1:0]           unused_rc_hold;
    logic [NUM_WARPS-1:0]           unused_rc_clear;
    logic                           unused_jn_valid;
    logic                           unused_dv_push;
    logic [3:0]                     unused_l1_stall_q;
    logic                           unused_mem_rd_slot_staged;
    logic                           unused_obs_copy_rd_req_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]   unused_obs_copy_rd_req_id_q;
    logic                           unused_obs_copy_rd_slot_staged;
    logic                           unused_obs_l1_rd_req_valid_q;
    logic                           unused_obs_copy_resp_valid_q;
    logic [lsu_pkg::MEM_ID_W-1:0]   unused_obs_copy_resp_id_q;
    logic                           unused_obs_copy_resp_pop;
    logic                           unused_obs_eng_cl_en;
    logic                           unused_obs_eng_owned_q;
    logic                           unused_obs_eng_acquire;
    logic                           unused_obs_eng_wr_port_busy_q;
    logic                           unused_sm_fifo_full_q;
    logic                           unused_tensor_full_q;

    // =========================================================================
    // The three folds (header)
    // =========================================================================

    // §4.3/§7.1: one published parity bit decoded into the scheduler's
    // one-hot-per-slice pair (THE PARITY FOLD).
    assign par_conflict = {drain_parity_valid_q &&  drain_parity_q,
                           drain_parity_valid_q && !drain_parity_q};

    // §5.2.1/row 28: the gather file's release IS its granted presentation
    // (THE GATHER RELEASE).
    assign gdec_valid = gwb_valid_q && gwb_accept;

    // §6.5's drain predicates: the per-warp outstanding planes reduced to one
    // bit per family. The planes leave the node too — a folded bit says the
    // machine is not quiet, the plane says which warp is holding it up.
    always_comb begin
        any_outstanding_tensor = 1'b0;
        any_outstanding_copy   = 1'b0;
        any_outstanding_lsu    = 1'b0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (outstanding_tensor_q[w] != '0) any_outstanding_tensor = 1'b1;
            if (outstanding_copy_q[w]   != '0) any_outstanding_copy   = 1'b1;
            if (outstanding_lsu_q[w]    != '0) any_outstanding_lsu    = 1'b1;
        end
    end

    // The tensor orchestrator is quiet when its command queue holds nothing
    // accepted-but-not-completed (§4.6.1's size_q definition).
    assign tensor_empty = (ten_size_q == '0);

    // =========================================================================
    // §4.9.1's SM-local ready reduction
    // =========================================================================
    //
    // The drain half is the §6.5 predicate family stated at ONE place — §6.5
    // itself — minus the warp-inactivity term, and every operand below is this
    // node's own internal status wire, the same one the corresponding output
    // port exports. That identity is the point: a drain source added to §6.5's
    // termination is added here by the same edit, which is what keeps the
    // launch boundary and the epoch boundary from drifting apart.
    //
    // `gbar_drained` has TWO consumers and is stated once: the ready reduction
    // here, and the `gbar_drained_q` export the sync node ANDs into its
    // retired arm (§4.9.1's retired-means-DONE). Both take their own output
    // register off this one node, so the two planes reach the node together.
    //
    // Registered on their way out, so the node reads committed levels; the AND
    // is deliberately NOT freeze-gated, because both halves are committed
    // state that cannot move on a frozen cycle anyway and because the release
    // low the node re-arms on must keep its one-cycle width through every rank
    // on the way (`warp_scheduler`'s `gbar_all_arrived_q`).
    logic gbar_drained;
    assign gbar_drained = lsu_idle && !lsu_busy_q && mem_transport_idle
                       && smem_store_quiescent_q
                       && !copy_busy_q
                       && tensor_empty && !tmem_zero_busy_q
                       && !any_outstanding_tensor
                       && !any_outstanding_copy
                       && !any_outstanding_lsu;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gbar_ready_q   <= 1'b0;
            gbar_drained_q <= 1'b0;
        end else begin
            gbar_ready_q   <= gbar_all_arrived_q && gbar_drained;
            gbar_drained_q <= gbar_drained;
        end
    end

    // =========================================================================
    // The SM's outer loop (§2.6, §4.1-§4.7, §8)
    // =========================================================================

    sm_outer_cluster #(
        .NUM_WARPS                 (NUM_WARPS),
        .WARP_W                    (WARP_W),
        .IB_DEPTH                  (IB_DEPTH),
        .IMEM_WORDS                (IMEM_WORDS),
        .RECONV_DEPTH              (RECONV_DEPTH),
        .GATHER_ENTRIES            (GATHER_ENTRIES),
        .LDST_FIFO_ENTRIES         (LDST_FIFO_ENTRIES),
        .SMEM_FIFO_DEPTH           (SMEM_FIFO_DEPTH),
        .TENSOR_FIFO_DEPTH         (TENSOR_FIFO_DEPTH),
        .COPY_FIFO_DEPTH           (COPY_FIFO_DEPTH),
        .LC_W                      (LC_W),
        .STALL_REPL                (STALL_REPL)
    ) u_outer (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .lch_valid                 (lch_valid),
        .lch_pc                    (lch_pc),
        .lch_warps                 (lch_warps),
        .gbar_all_arrived_q        (gbar_all_arrived_q),
        .gbar_release              (gbar_release),
        .sm_id                     (sm_id),
        .num_sms                   (num_sms),
        .im_we                     (im_we),
        .im_waddr                  (im_waddr),
        .im_wdata                  (im_wdata),
        .pl_we                     (pl_we),
        .pl_warp                   (pl_warp),
        .pl_reg                    (pl_reg),
        .pl_data                   (pl_data),
        .tl_wen                    (tl_wen),
        .tl_addr                   (tl_addr),
        .tl_data                   (tl_data),
        .ten_size_q                (ten_size_q),
        .ten_pushes_q              (ten_pushes_q),
        .cp_size_q                 (cp_size_q),
        .cp_pushes_q               (cp_pushes_q),
        .cp_full_q                 (cp_full_q),
        .st_fifo_count_q           (st_fifo_count_q),
        .st_fifo_pushes_q          (st_fifo_pushes_q),
        .sm_fifo_size_q            (sm_fifo_size_q),
        .sm_completions_q          (sm_completions_q),
        .sm_store_path_quiescent_q (smem_store_quiescent_q),
        .par_conflict              (par_conflict),
        .tcomp_valid               (tcomp_valid),
        .tcomp_warp                (tcomp_warp),
        .ccomp_valid_q             (ccomp_valid_q),
        .ccomp_warp_q              (ccomp_warp_q),
        .gdec_valid                (gdec_valid),
        .gdec_warp                 (wbr_warp_q),
        .gxd_valid_q               (gxd_valid_q),
        .gxd_warp_q                (gxd_warp_q),
        .eret_valid_q              (eret_valid_q),
        .eret_warp_q               (eret_warp_q),
        .wbr_valid_q               (gwb_valid_q),
        .wbr_warp_q                (wbr_warp_q),
        .wbr_dest_q                (wbr_dest_q),
        .wbr_mask_q                (wbr_mask_q),
        .wbr_data_q                (wbr_data_q),
        .swb_valid_q               (swb_valid_q),
        .swb_warp_q                (swb_warp_q),
        .swb_dest_q                (swb_dest_q),
        .swb_data_q                (swb_data_q),
        .tm_row                    (tm_row),
        .panic_issue_inhibit       (panic_issue_inhibit),
        .fl_flush                  (fl_flush),
        .dp_valid_q                (dp_valid_q),
        .dp_bundle_q               (dp_bundle_q),
        .dp_op_a_q                 (dp_op_a_q),
        .dp_op_b_q                 (dp_op_b_q),
        .tm_req                    (tm_req),
        .tm_req_row                (tm_req_row),
        .wbr_accept                (gwb_accept),
        .swb_take                  (swb_take),
        .fx_take                   (fx_take),
        .fx_valid                  (fx_valid),
        .dv_valid_q                (dv_valid_q),
        .dv_due_q                  (dv_due_q),
        .dv_take                   (dv_take),
        .dv_busy_q                 (dv_busy_q),
        .cmt_valid_q               (cmt_valid_q),
        .cmt_warp_q                (cmt_warp_q),
        .cmt_dest_q                (cmt_dest_q),
        .cmt_mask_q                (cmt_mask_q),
        .was_frozen_q              (unused_was_frozen_q),
        .wb_stall_q                (wb_stall_repl_q),
        .is_valid_q                (unused_is_valid_q),
        .is_bundle_q               (unused_is_bundle_q),
        .diag_q                    (diag_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .tmrow_q                   (tmrow_q),
        .cps_valid_q               (cps_valid_q),
        .shld_valid_q              (unused_shld_valid_q),
        .shld_deadline_q           (unused_shld_deadline_q),
        .logical_cycle_q           (unused_logical_cycle_q),
        .deact_valid_q             (unused_deact_valid_q),
        .deact_warp_q              (unused_deact_warp_q),
        .bs_clear                  (unused_bs_clear),
        .sb_set_oh                 (unused_sb_set_oh),
        .sb_set_reg_w              (unused_sb_set_reg_w),
        .pending_q                 (pending_q),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q),
        .hd0_valid_q               (hd0_valid_q),
        .hd1_valid_q               (hd1_valid_q),
        .hd_pop                    (hd_pop),
        .ib_full_q                 (ib_full_q),
        .rdz_clear                 (unused_rdz_clear),
        .fd_valid_q                (unused_fd_valid_q),
        .fd_warp_q                 (unused_fd_warp_q),
        .fd_pc_q                   (unused_fd_pc_q),
        .fd_instr_q                (unused_fd_instr_q),
        .busy_q                    (unused_fetch_busy_q),
        .arr_taken                  (unused_arr_taken),
        .arr_next_pc                (unused_arr_next_pc),
        .skip_backpressure         (unused_skip_backpressure),
        .skip_all_full             (unused_skip_all_full),
        .active_q                  (active_q),
        .all_inactive              (all_inactive),
        .rdr_valid                 (rdr_valid),
        .rdr_warp                  (rdr_warp),
        .rdr_target                (rdr_target),
        .rdr_alu_valid             (rdr_alu_valid),
        .rdr_walk_valid            (rdr_walk_valid),
        .mask_q                    (mask_q),
        .rc_hold                   (unused_rc_hold),
        .rc_clear                  (unused_rc_clear),
        .jn_valid                  (unused_jn_valid),
        .dv_push                   (unused_dv_push),
        .pn_valid                  (pn_valid),
        .pn_warp                   (pn_warp),
        .pn_pc                     (pn_pc),
        .pn_cause                  (pn_cause)
    );

    // =========================================================================
    // The four dispatch shims (§4.5's pull model — each self-selects)
    // =========================================================================
    // All four read the same broadcast face and all four take the registered
    // stall as their once-per-presentation DEDUP gate, not as a freeze, each
    // off its own replica (header).

    lsu_dispatch #(
        .LANES          (LANES),
        .WORD_W         (WORD_W),
        .WARP_W         (WARP_W),
        .DEST_W         (DEST_W)
    ) u_lsu_dispatch (
        .clk            (clk),
        .dp_valid_q     (dp_valid_q),
        .dp_bundle_q    (dp_bundle_q),
        .dp_op_a_q      (dp_op_a_q),
        .dp_op_b_q      (dp_op_b_q),
        .op_valid_q     (op_valid_q),
        .op_warp_q      (op_warp_q),
        .op_dest_q      (op_dest_q),
        .op_is_store_q  (op_is_store_q),
        .op_is_shared_q (op_is_shared_q),
        .op_size_q      (op_size_q),
        .op_signed_q    (op_signed_q),
        .op_mask_q      (op_mask_q),
        .op_imm_q       (op_imm_q),
        .op_base_q      (op_base_q),
        .op_stdata_q    (op_stdata_q),
        .wb_stall_q     (wb_stall_repl_q[stall_idx(WB_STALL_LSU_SHIM)])
    );

    // The shared-memory route's shape adapter: `lsu_cluster`'s beat/meta record
    // pair in, one whole `smem_fifo_entry_t` out, plus the AGU's pre-walk entry
    // gate. It has NO dispatch-face connection and no `wb_stall_q` pin — its
    // input is already deduplicated by `lsu_dispatch` (header).
    smem_front #(
        .LANES          (LANES),
        .WORD_W         (WORD_W),
        .BEAT_LANES     (AGEN_BEAT_LANES),
        .WARP_W         (WARP_W),
        .DEST_W         (DEST_W),
        .FIFO_DEPTH     (SMEM_FIFO_DEPTH)
    ) u_smem_front (
        .clk            (clk),
        .rst_n          (rst_n),
        .s_beat_push_q  (s_beat_push_q),
        .s_beat_data_q  (s_beat_data_q),
        .s_meta_push_q  (s_meta_push_q),
        .s_meta_data_q  (s_meta_data_q),
        .s_entry_free_q (s_entry_free_q),
        .fifo_push      (sm_fifo_push),
        .fifo_entry     (sm_fifo_entry),
        .fifo_size_q    (sm_fifo_size_q)
    );

    tensor_dispatch u_tensor_dispatch (
        .clk          (clk),
        .dp_valid_q   (dp_valid_q),
        .dp_bundle_q  (dp_bundle_q),
        .dp_op_a_q    (dp_op_a_q),
        .dp_op_b_q    (dp_op_b_q),
        .tmrow_q      (tmrow_q),
        .disp_valid_q (tn_disp_valid_q),
        .disp_cmd_q   (tn_disp_cmd_q),
        .wb_stall_q   (wb_stall_repl_q[stall_idx(WB_STALL_TENSOR_SHIM)])
    );

    copy_dispatch #(
        .NUM_WARPS   (NUM_WARPS)
    ) u_copy_dispatch (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_valid_q),
        .dp_bundle_q (dp_bundle_q),
        .dp_op_a_q   (dp_op_a_q),
        .dp_op_b_q   (dp_op_b_q),
        .cps_valid_q (cps_valid_q),
        .lch_valid   (lch_valid),
        .acc_valid_q (cp_acc_valid_q),
        .acc_warp_q  (cp_acc_warp_q),
        .acc_g_q     (cp_acc_g_q),
        .acc_d_q     (cp_acc_d_q),
        .acc_s_q     (cp_acc_s_q),
        .acc_l_q     (cp_acc_l_q),
        .acc_r_q     (cp_acc_r_q),
        .acc_mode_q  (cp_acc_mode_q),
        .wb_stall_q  (wb_stall_repl_q[stall_idx(WB_STALL_COPY_SHIM)])
    );

    // =========================================================================
    // The copy / memory / scratchpad cluster (§2.7, §4.6.2, §5.1-§5.7)
    // =========================================================================
    // `cp_stall` is one of the freeze's TWO destinations from this node; the
    // LSU has no freeze port and the scratchpad is §4.7-exempt (header).

    copy_mem_smem_cluster #(
        .COPY_FIFO_DEPTH        (COPY_FIFO_DEPTH),
        .LANES                  (LANES),
        .AGEN_BEAT_LANES        (AGEN_BEAT_LANES),
        .WORD_W                 (WORD_W),
        .FIFO_ENTRIES           (LDST_FIFO_ENTRIES),
        .NUM_WARPS              (NUM_WARPS),
        .WARP_W                 (WARP_W),
        .ENTRIES                (GATHER_ENTRIES),
        .DEST_W                 (DEST_W)
    ) u_mem (
        .clk                    (clk),
        .rst_n                  (rst_n),
        // §4.9.1's release event reaches the L1 valid vector straight off the
        // input pin, on the same edge the scheduler's plane clear commits.
        .flash_inv              (gbar_release),
        .cp_stall               (wb_stall_repl_q[stall_idx(WB_STALL_COPY)]),
        .cp_acc_valid_q         (cp_acc_valid_q),
        .cp_acc_warp_q          (cp_acc_warp_q),
        .cp_acc_g_q             (cp_acc_g_q),
        .cp_acc_d_q             (cp_acc_d_q),
        .cp_acc_s_q             (cp_acc_s_q),
        .cp_acc_l_q             (cp_acc_l_q),
        .cp_acc_r_q             (cp_acc_r_q),
        .cp_acc_mode_q          (cp_acc_mode_q),
        .cp_fifo_full_q         (cp_full_q),
        .cp_fifo_size_q         (cp_size_q),
        .cp_fifo_pushes_q       (cp_pushes_q),
        .cp_comp_valid_q        (ccomp_valid_q),
        .cp_comp_warp_q         (ccomp_warp_q),
        .cp_busy_q              (copy_busy_q),
        .op_valid_q             (op_valid_q),
        .op_warp_q              (op_warp_q),
        .op_dest_q              (op_dest_q),
        .op_is_store_q          (op_is_store_q),
        .op_is_shared_q         (op_is_shared_q),
        .op_size_q              (op_size_q),
        .op_signed_q            (op_signed_q),
        .op_mask_q              (op_mask_q),
        .op_imm_q               (op_imm_q),
        .op_base_q              (op_base_q),
        .op_stdata_q            (op_stdata_q),
        .lsu_busy_q             (lsu_busy_q),
        .s_beat_push_q          (s_beat_push_q),
        .s_beat_data_q          (s_beat_data_q),
        .s_meta_push_q          (s_meta_push_q),
        .s_meta_data_q          (s_meta_data_q),
        .s_entry_free_q         (s_entry_free_q),
        .avl_read               (avl_read),
        .avl_write              (avl_write),
        .avl_address            (avl_address),
        .avl_burstcount         (avl_burstcount),
        .avl_writedata          (avl_writedata),
        .avl_byteenable         (avl_byteenable),
        .avl_waitrequest        (avl_waitrequest),
        .avl_readdatavalid      (avl_readdatavalid),
        .avl_readdata           (avl_readdata),
        .wbr_valid_q            (gwb_valid_q),
        .wbr_warp_q             (wbr_warp_q),
        .wbr_dest_q             (wbr_dest_q),
        .wbr_mask_q             (wbr_mask_q),
        .wbr_data_q             (wbr_data_q),
        .wbr_accept             (gwb_accept),
        .st_idle                (lsu_idle),
        .st_mem_transport_idle  (mem_transport_idle),
        .st_fifo_count_q        (st_fifo_count_q),
        .st_fifo_pushes_q       (st_fifo_pushes_q),
        .st_l1_stall_q          (unused_l1_stall_q),
        .eret_valid_q           (eret_valid_q),
        .eret_warp_q            (eret_warp_q),
        .gxd_valid_q            (gxd_valid_q),
        .gxd_warp_q             (gxd_warp_q),
        .mem_rd_slot_staged     (unused_mem_rd_slot_staged),
        .obs_copy_rd_req_valid_q(unused_obs_copy_rd_req_valid_q),
        .obs_copy_rd_req_id_q   (unused_obs_copy_rd_req_id_q),
        .obs_copy_rd_slot_staged(unused_obs_copy_rd_slot_staged),
        .obs_l1_rd_req_valid_q  (unused_obs_l1_rd_req_valid_q),
        .obs_copy_resp_valid_q  (unused_obs_copy_resp_valid_q),
        .obs_copy_resp_id_q     (unused_obs_copy_resp_id_q),
        .obs_copy_resp_pop      (unused_obs_copy_resp_pop),
        .obs_eng_cl_en          (unused_obs_eng_cl_en),
        .obs_eng_owned_q        (unused_obs_eng_owned_q),
        .obs_eng_acquire        (unused_obs_eng_acquire),
        .obs_eng_wr_port_busy_q (unused_obs_eng_wr_port_busy_q),
        .sm_fifo_push           (sm_fifo_push),
        .sm_fifo_entry          (sm_fifo_entry),
        .sm_fifo_full_q         (unused_sm_fifo_full_q),
        .sm_fifo_size_q         (sm_fifo_size_q),
        .sm_wb_valid_q          (swb_valid_q),
        .sm_wb_warp_q           (swb_warp_q),
        .sm_wb_dest_q           (swb_dest_q),
        .sm_wb_data_q           (swb_data_q),
        .sm_wb_take             (swb_take),
        .sm_strm_rd_en          (strm_rd_en),
        .sm_strm_rd_addr        (strm_rd_addr),
        .sm_strm_rd_data_q      (strm_rd_data_q),
        .sm_strm_owned_q        (strm_owned_q),
        .sm_strm_acquire        (strm_acquire),
        .sm_strm_port_busy_q    (strm_port_busy_q),
        .sm_completions_q       (sm_completions_q),
        .sm_store_path_quiescent_q(smem_store_quiescent_q)
    );

    // =========================================================================
    // The tensor cluster (§4.6.1, §7.1)
    // =========================================================================
    // `stall` is the freeze's OTHER destination from this node (header).

    tensor_core_cluster #(
        .CMD_DEPTH            (TENSOR_FIFO_DEPTH),
        .TC_STALL_REPL        (TENSOR_STALL_REPL)
    ) u_tensor (
        .clk                  (clk),
        .rst_n                (rst_n),
        .disp_valid_q         (tn_disp_valid_q),
        .disp_cmd_q           (tn_disp_cmd_q),
        .rd_valid_q           (tm_req),
        .rd_row_q             (tm_req_row),
        .zero_start           (zero_start),
        .smem_rd_data_q       (strm_rd_data_q),
        .smem_port_busy_q     (strm_port_busy_q),
        .full_q               (unused_tensor_full_q),
        .size_q               (ten_size_q),
        .pushes_q             (ten_pushes_q),
        .drain_parity_valid_q (drain_parity_valid_q),
        .drain_parity_q       (drain_parity_q),
        .rd_data_valid_q      (obs_tmemrd_data_valid_q),
        .rd_data_q            (tm_row_port_q),
        .zero_busy_q          (tmem_zero_busy_q),
        .smem_rd_en           (strm_rd_en),
        .smem_rd_addr         (strm_rd_addr),
        .smem_req             (obs_strm_req),
        .smem_owned_q         (strm_owned_q),
        .comp_valid           (tcomp_valid),
        .comp_warp            (tcomp_warp),
        .comp_op              (tcomp_op),
        .smem_acquire         (strm_acquire),
        .rd_stall             (obs_tmemrd_stall),
        .stall                (tensor_stall_q)
    );

    // =========================================================================
    // Unconsumed member outputs — the sinks
    // =========================================================================
    // Each is a real face of a real unit whose consumer lives outside this
    // design — a future panic controller, the settle-time replay and SVA
    // collateral, or a testbench one level down that already covers it — and
    // each is sunk in the tree's idiom so the lint gate keeps its teeth
    // elsewhere. Nothing here is a signal this node computes.
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused_outer_sink;
    logic unused_mem_sink;
    logic unused_tensor_sink;
    /* verilator lint_on UNUSEDSIGNAL */

    assign unused_outer_sink =
        ^{unused_was_frozen_q, unused_is_valid_q, unused_is_bundle_q,
          unused_shld_valid_q, unused_shld_deadline_q, unused_logical_cycle_q,
          unused_deact_valid_q, unused_deact_warp_q, unused_bs_clear,
          unused_sb_set_oh, unused_sb_set_reg_w,
          unused_rdz_clear, unused_fd_valid_q, unused_fd_warp_q,
          unused_fd_pc_q, unused_fd_instr_q, unused_fetch_busy_q,
          unused_arr_taken, unused_arr_next_pc, unused_skip_backpressure,
          unused_skip_all_full, unused_rc_hold, unused_rc_clear,
          unused_jn_valid, unused_dv_push};

    assign unused_mem_sink =
        ^{unused_l1_stall_q, unused_mem_rd_slot_staged,
          unused_obs_copy_rd_req_valid_q, unused_obs_copy_rd_req_id_q,
          unused_obs_copy_rd_slot_staged, unused_obs_l1_rd_req_valid_q,
          unused_obs_copy_resp_valid_q, unused_obs_copy_resp_id_q,
          unused_obs_copy_resp_pop, unused_obs_eng_cl_en,
          unused_obs_eng_owned_q, unused_obs_eng_acquire,
          unused_obs_eng_wr_port_busy_q, unused_sm_fifo_full_q};

    // `comp_op` is the retiring tensor op's class: the scoreboard decrements on
    // the warp alone (§4.6.1), and the class exists for the trace collateral.
    // `full_q` restates `size_q == CMD_DEPTH`, which §4.3's gate derives from
    // the occupancy pair instead.
    assign unused_tensor_sink = ^{unused_tensor_full_q, tcomp_op};

endmodule
