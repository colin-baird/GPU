// issue_cluster — the composed issue→execute→writeback loop (spec §4.3–§4.7,
// §8): `warp_scheduler` + `scoreboard` + the spine (`opcol` + `gprf_file` +
// `wb_arbiter`) + `alu_unit` + `divide_unit`, WIRES ONLY. It is the first DUT
// in the tree that closes the machine's own loop: an instruction is selected
// from a warp's buffer head, presents on the issue face, collects its
// operands, executes, arbitrates for the single writeback port, commits into
// the register file, and clears its own scoreboard pending bit — with no
// modeled scheduler, no modeled arbiter and no modeled register image
// anywhere in the path.
//
// WHAT CLOSING THE LOOP BUYS. Three contracts that were TB-legality
// obligations in every earlier composition become MECHANICAL here:
//   - §4.7's central arbiter input contract — at most one DUE writeback (one
//     fixed client valid, or the divide due) presents on any cycle. It is now
//     enforced by the real §4.3 writeback bitmap rather than by a TB's model
//     of one (wb_arbiter.sv:9-16).
//   - §7's GPRF input contract — no read and write of one {warp, register} in
//     one cycle. It is now enforced by the real §8 pending discipline.
//   - §4.3's branch shadow closes through `alu_unit`'s real `bs_clear`
//     correct-resolve pulse, and §6.5's ECALL retirement through `opcol`'s
//     real `deact_*` pulse.
//
// COMPOSITION SCOPE (the campaign's non-goals). MULTIPLY, SFU, LDST, SMEM,
// TENSOR and COPY are NOT composed: their dispatch-side consumption is the
// broadcast dispatch face exported below (§4.5's pull model — a unit that is
// not here simply does not self-select), and their backward faces stay at the
// cluster edge, TB-driven with legal traffic. Every such pin below is
// pin-for-pin its real producer's, so integration is wiring:
//   - the four FIFO-occupancy pin pairs (§4.3's gates) and the TMEM
//     row-parity verdict;
//   - the four scoreboard completion faces (§4.6.1, §4.6.2, §5.2/§5.2.1);
//   - the writeback arbiter's gather and SMEM client faces, and the two
//     UNUSED fixed client faces (MUL = FIXED_MUL, SFU = FIXED_SFU — the fixed
//     array is three wide and the ALU holds index FIXED_ALU). A TB that
//     presents on those two faces owes the §4.3 bitmap discipline the
//     scheduler enforces for the ALU: present only at the slot the issue that
//     produced the result reserved.
// The panic controller (D5) does not exist; its faces are likewise real ports
// here, tagged PROVISIONAL. The front end (fetch/decode's instruction buffers
// and PC redirect, D4) and the reconvergence unit (`reconv_stack` — the active
// masks, the JOIN outcome, and the arm face this node now exports) DO exist
// but are not composed here yet, so their faces stay TB-driven at this
// boundary and the D3/D4 tags mean "not yet wired" rather than "not yet
// built".
//
// THE FREEZE IS REGISTERED, AND REPLICATED (§4.7). `wb_arbiter` emits
// `wb_stall_q`, a bank of `STALL_REPL` identical one-rank replicas of the
// stall equation; every freeze-domain member holds its state at the edge
// ending the cycle it reads its replica high. The bank is passed OUT of this
// node whole, and each consumer anywhere in the composition takes exactly ONE
// index — never a re-registered copy, which would lag two cycles and break the
// depth the skid rank is sized for. One flop per consumer is what keeps each
// replica's clock-enable fan-out inside the size class the fabric routes from
// a single driver. The index map is GLOBAL to the composition; the five
// consumers that live here take:
//
//   0  `u_opcol` — also the index every level re-exports as its single-bit
//      observable
//   1  `u_ws`            the warp scheduler's TOTAL freeze
//   2  `u_alu`           the ALU's ranks and JOIN drain advance
//   3  `u_div`           the divide (its `dv_take` clear is exempt)
//   4  `u_tmrow_delay`   the §2.2 TMEM row sideband's operand-collect rank
//
// `sm_outer_cluster` takes 5..7 and `sm_top` 8..12 plus the tensor cluster's
// contiguous slice above them; their headers name theirs.
//
// STALL_REPL == 1 is the OTHER legal shape: a single flop for the whole
// domain, distributed on a dedicated high-fan-out network rather than
// replicated into the consumers. Every index in the map resolves to 0 there,
// via `stall_idx()` — the map stays written the one way, and the collapse is
// a width choice made at the top.
//
// The one-cycle lag is covered inside each fixed unit, which selects between
// its result rank and the held rank behind it under its own stall replica and
// presents ONE face. `alu_unit` drives its face from inside this node; the two
// un-composed fixed clients present theirs at this boundary as `mul_fx_*` /
// `sfu_fx_*`. This node packs all three client-major for the arbiter.
//
// ALMOST NO LOGIC LIVES HERE. The non-instantiation statements are the packed
// client-major assembly of the arbiter's three-wide fixed-client vectors
// (§4.7's port shape) and the deactivation-warp alias — fan-wiring, not
// behavior — plus ONE piece of state: the §6.4 launched-warp count, a
// popcount of the launch mask latched on the launch pulse and read by
// `alu_unit`'s CSR constant mux (its own comment below). It lives here
// because this is where §6.2's launch face and its CSR consumer meet. The one
// member beyond the seven units is a `pipe_delay`: the single rank that
// carries the scheduler's §2.2 TMEM row sideband from the issue face to the
// dispatch face, where `alu_unit`'s `TMEMRD` query reads it (its own comment
// at the instantiation). Storage is the members': 64 M10K (`gprf_file`'s bank
// replicas) and nothing else — 0 MLAB, 0 DSP.
module issue_cluster #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,

    // The scheduler's §4.3 gate geometry, forwarded verbatim (see
    // `warp_scheduler`'s parameter comments — each occupancy cap must track
    // its producer's own depth at integration). NUM_WARPS additionally must
    // equal `dispatch_pkg::NUM_WARPS`: the spine and the execution units read
    // that copy, and a mismatch shows up as a port-width error here.
    parameter int unsigned GATHER_ENTRIES    = 4,
    parameter int unsigned LDST_FIFO_ENTRIES = 4,
    parameter int unsigned SMEM_FIFO_DEPTH   = 4,
    parameter int unsigned TENSOR_FIFO_DEPTH = 128,
    parameter int unsigned COPY_FIFO_DEPTH   = 16,
    parameter int unsigned LC_W              = 16,

    // Stall-flop replicas (§4.7), forwarded to `wb_arbiter`. The index map in
    // the header is absolute, so a bank narrower than the floor the guard
    // below pins would put a consumer's index out of range; 1 is the separate
    // legal shape, the collapsed single flop. Behaviourally identical for any
    // legal value — the replicas always carry the same bit.
    parameter int unsigned STALL_REPL        = 17
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- instruction-buffer head face in (REGISTERED forward) -------------
    // PROVISIONAL (D4 as revised): the per-warp buffers belong to
    // fetch/decode. TWO entries per warp — `hd0` the head, `hd1` the one
    // behind it — flat (`issue_pkg::ib_entry_t` per slice), with the per-warp
    // active mask riding beside them (D3). The two-deep face is what lets the
    // three-rank issue path sustain one issue per cycle from a single warp;
    // `issue_pkg` states the contract.
    input  logic [NUM_WARPS-1:0]                   hd0_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    input  logic [NUM_WARPS-1:0]                   hd1_valid_q,
    input  logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 pending bits of each entry's three register fields, maintained
    // by the buffer beside the entry (`instr_buffer`'s header) and read by
    // the §4.3 RAW/WAW gate in place of an index into the pending plane. The
    // plane, the arbiter's clear and this cluster's `set_prev_*_q` export are
    // what the buffer maintains them from, and all three already leave here.
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd0_pend_q,
    input  logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0] hd1_pend_q,
    input  logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,
    // Buffer pop out (COMBINATIONAL backward): the selected warp's one-cycle
    // pulse, advancing that warp's pair by one; nothing pops on a frozen or
    // inhibited cycle.
    output logic [NUM_WARPS-1:0]                   hd_pop,

    // ---- front-end control in --------------------------------------------
    // `rdz_clear` is fetch's redirect-applied branch-shadow clear
    // (COMBINATIONAL backward, §4.3) — PROVISIONAL. The other shadow clear,
    // the ALU's correct-resolve, is INTERNAL here.
    input  logic [NUM_WARPS-1:0]                   rdz_clear,
    // `rc_hold` is `reconv_stack`'s veto on both shadow clears (§2.6) —
    // PROVISIONAL, the reconvergence unit is not composed here yet. It rides
    // beside the mask face, whose producer it also is.
    input  logic [NUM_WARPS-1:0]                   rc_hold,
    input  logic [NUM_WARPS-1:0]                   rc_clear,
    // Panic control (§4.8.1): `panic_issue_inhibit` COMBINATIONAL backward,
    // `fl_flush` REGISTERED forward. PROVISIONAL (D5). CONTRACT: an inhibit
    // without the same-cycle flush lets the held issue present once more
    // (`warp_scheduler` header).
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // ---- launch face in (§6.2) --------------------------------------------
    // Passed through to `warp_scheduler`'s residency plane — the same pulse
    // the front end's fetch residency takes at composition, so the two
    // residency copies load the same warp set on the same edge.
    input  logic                                   lch_valid,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- §4.9.1 grid-barrier plane (wires to `warp_scheduler`) ------------
    // `gbar_all_arrived_q` REGISTERED forward out (every resident warp parked
    // on the grid plane); `gbar_release` REGISTERED forward in (the sync
    // node's grant, which clears the plane atomically). This node adds no
    // logic to either — the drain half of §4.9.1's ready condition is
    // `sm_top`'s, where the §6.5 predicates live.
    output logic                                   gbar_all_arrived_q,
    input  logic                                   gbar_release,

    // ---- §6.4 SM identity straps in ---------------------------------------
    // Constant per instance (soc_top ties sm_id to the instance index);
    // passed through to `alu_unit`'s CSR constant mux.
    input  logic [7:0]                             sm_id,
    input  logic [7:0]                             num_sms,

    // ---- argument-preload face in (§6.3) ----------------------------------
    // The host control plane's pre-launch GPRF write: one whole-warp register
    // per pulse, the 32-bit value replicated to every lane (kernel arguments
    // are warp-uniform, §6.3). Muxed ahead of the writeback arbiter's drive
    // with preload priority. INPUT CONTRACT: asserted only while the machine
    // is idle (§6.2 orders argument staging before the launch pulse), and
    // never with `pl_reg == 0` (the §7 x0 discard is the driver's).
    input  logic                                   pl_we,
    input  logic [dispatch_pkg::WARP_W-1:0]        pl_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        pl_reg,
    input  logic [dispatch_pkg::WORD_W-1:0]        pl_data,

    // ---- unit occupancy pins in (REGISTERED forward, §4.3) ----------------
    // The four FIFO-occupancy gates' producer pins, each a committed depth
    // plus a free-running WRAPPING push (or completion) total the scheduler
    // takes a MODULAR difference against. Real producers at integration:
    // `tensor_cmd_fe`, `copy_engine`, `lsu_cluster`, `smem_unit`.
    input  logic [$clog2(TENSOR_FIFO_DEPTH+1)-1:0] ten_size_q,
    input  logic [$clog2(TENSOR_FIFO_DEPTH+1):0]   ten_pushes_q,
    input  logic [$clog2(COPY_FIFO_DEPTH+1)-1:0]   cp_size_q,
    input  logic [$clog2(COPY_FIFO_DEPTH+1):0]     cp_pushes_q,
    input  logic                                   cp_full_q,
    input  logic [$clog2(LDST_FIFO_ENTRIES+1)-1:0] st_fifo_count_q,
    input  logic [$clog2(LDST_FIFO_ENTRIES+1):0]   st_fifo_pushes_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1)-1:0]   sm_fifo_size_q,
    input  logic [$clog2(SMEM_FIFO_DEPTH+1):0]     sm_completions_q,
    input  logic                                   sm_store_path_quiescent_q,
    // The tensor orchestrator's published two-ahead drain-read row parity
    // (§4.3's TMEMRD gate, §7.1). Producer: `tensor_drain`'s
    // `drain_parity_*` pair via `tensor_core_cluster`, folded to the two
    // slice bits by the composition; TB-driven in standalone builds.
    input  logic [1:0]                             par_conflict,

    // ---- scoreboard completion faces in (§4.6.1/§4.6.2/§5.2, §8) ----------
    // The three outstanding-counter families' decrement edges, each
    // pin-for-pin its producer's: `tensor_cmd_fe`'s COMBINATIONAL-backward
    // completion (row 22), `copy_engine`'s REGISTERED pulse (row 26), and the
    // LSU's three — the gather file's COMBINATIONAL writeback release (row 28),
    // its REGISTERED §5.2.1 `x0` drop (a live-lane load to `x0` is released
    // without ever presenting, so the release edge cannot see it), and the
    // coalescer's REGISTERED entry-retire (row 29).
    input  logic                                   tcomp_valid,
    input  logic [issue_pkg::WARP_W-1:0]           tcomp_warp,
    input  logic                                   ccomp_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           ccomp_warp_q,
    input  logic                                   gdec_valid,
    input  logic [issue_pkg::WARP_W-1:0]           gdec_warp,
    input  logic                                   gxd_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           gxd_warp_q,
    input  logic                                   eret_valid_q,
    input  logic [issue_pkg::WARP_W-1:0]           eret_warp_q,

    // ---- dispatch face out (REGISTERED forward, §4.4/§4.5) ----------------
    // A REAL cluster edge, not observability: the un-composed execution units
    // (MULTIPLY, SFU, LDST, SMEM, TENSOR, COPY) are exactly the consumers of
    // this broadcast face, and each self-selects on `dp_bundle_q.unit`. The
    // operand vectors are `gprf_file`'s read-data registers, valid the same
    // cycle as the sideband.
    output logic                                   dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_a_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_b_q,

    // ---- ALU-side provisional faces --------------------------------------
    // The JOIN outcome the reconvergence unit will answer with (§2.6, D3) and
    // the TMEMRD row the tensor orchestrator will return (§7.1), both
    // TB-driven; the branch redirect fetch will apply (§4.2) and the
    // divergence-stack push (§2.6), both TB-observed. Note the two `dv`
    // prefixes below have different producers: `dv_push*` is the ALU's
    // divergence push, `dv_valid_q`/`dv_due_q`/`dv_busy_q` the divide unit's
    // client and occupancy faces.
    input  logic                                   jn_valid,
    input  dispatch_pkg::alu_join_e                jn_outcome,
    input  logic [31:0]                            jn_next_pc,
    input  logic [dispatch_pkg::JOIN_N_W-1:0]      jn_drain_n,
    output logic                                   tm_req,
    output logic [11:0]                            tm_req_row,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     tm_row,
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,
    output logic                                   dv_push,
    output logic [dispatch_pkg::WARP_W-1:0]        dv_push_warp,
    output logic [31:0]                            dv_push_other_pc,
    output logic [dispatch_pkg::LANES-1:0]         dv_push_other_mask,
    output logic [dispatch_pkg::LANES-1:0]         dv_push_restore_mask,
    // The ALU's correct-resolve shadow clear (§4.3, row 5) — consumed
    // INTERNALLY by the scheduler; exported for observability.
    output logic [NUM_WARPS-1:0]                   bs_clear,

    // The §2.6 reconvergence arm face out (REGISTERED forward, the ACT rank):
    // one pulse per issued instruction, which `reconv_stack` consumes to arm
    // or clear the per-warp armed rpc. PROVISIONAL — TB-observed until that
    // unit composes here.
    output logic                                   ar_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        ar_warp,
    output logic                                   ar_setrpc,
    output logic                                   ar_hold,
    output logic [31:0]                            ar_pc,
    output logic [31:0]                            ar_imm,

    // ---- writeback client faces in (REGISTERED forward, §4.7) -------------
    // The gather file's load writeback and the SMEM unit's completion,
    // pin-for-pin `lsu_gather_file`'s `wbr_*` and `smem_unit`'s `wb_*`.
    input  logic                                   wbr_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        wbr_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        wbr_dest_q,
    input  logic [dispatch_pkg::LANES-1:0]         wbr_mask_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     wbr_data_q,
    input  logic                                   swb_valid_q,
    input  logic [dispatch_pkg::WARP_W-1:0]        swb_warp_q,
    input  logic [dispatch_pkg::DEST_W-1:0]        swb_dest_q,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     swb_data_q,
    // The two UNUSED fixed clients, each pin-for-pin its unit's SELECTED
    // `fx_*` face (`multiply_unit`, `sfu_unit`, COMBINATIONAL forward out of
    // the unit's own 2:1 rank select): normally idle, and bound by the §4.3
    // bitmap discipline whenever driven (header). Named for the unit rather
    // than by a one-letter tag so they cannot be confused with the arbiter's
    // packed `fx_*` vectors.
    input  logic                                   mul_fx_valid,
    input  logic [dispatch_pkg::WARP_W-1:0]        mul_fx_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        mul_fx_dest,
    input  logic [dispatch_pkg::LANES-1:0]         mul_fx_mask,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     mul_fx_data,
    input  logic                                   sfu_fx_valid,
    input  logic [dispatch_pkg::WARP_W-1:0]        sfu_fx_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        sfu_fx_dest,
    input  logic [dispatch_pkg::LANES-1:0]         sfu_fx_mask,
    input  logic [dispatch_pkg::OPERAND_W-1:0]     sfu_fx_data,

    // ---- writeback observability / grants out ----------------------------
    // The client grants (COMBINATIONAL backward, each ILLEGAL while its
    // face's valid is low) and the arbiter-side state the §4.7 ≤1-due
    // invariant is written over: the packed fixed-client valid vector (index
    // FIXED_ALU is the composed ALU's, the other two the pins above) and the
    // divide's completion slot. `fx_valid` is the units' SELECTED faces, and
    // the invariant is one-hot-or-zero over it (`wb_arbiter` header).
    output logic                                   wbr_accept,
    output logic                                   swb_take,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_take,
    output logic [dispatch_pkg::NUM_FIXED-1:0]     fx_valid,
    output logic                                   dv_valid_q,
    output logic                                   dv_due_q,
    output logic                                   dv_take,
    output logic                                   dv_busy_q,
    output logic                                   cmt_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        cmt_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        cmt_dest_q,
    output logic [dispatch_pkg::LANES-1:0]         cmt_mask_q,
    // REGISTERED backward, second rank: "the previous edge was frozen", the
    // once-per-presentation dedup key. Consumed INTERNALLY by `alu_unit`;
    // exported because `reconv_stack` — which must key on the SAME rank —
    // composes one level out.
    output logic                                   was_frozen_q,
    // The §4.7 writeback stall (REGISTERED backward), asserted = blocking
    // ("this cycle is frozen"): the replica bank. Five replicas are consumed
    // INTERNALLY; the rest leave whole for the members that compose further
    // out, one index each (header).
    output logic [STALL_REPL-1:0]                  wb_stall_q,

    // ---- issue-stage observability out ------------------------------------
    // The issue face (consumed internally by `opcol`), the per-warp
    // diagnostics plane, the §4.8.1 fault face, and the issue sidebands. Two
    // sidebands are RENAMED at this edge to keep the SMEM writeback client's
    // `swb_*` name unambiguous: the scheduler's reserved-SHLD deadline pair
    // `swb_valid_q`/`swb_deadline_q` appears here as
    // `shld_valid_q`/`shld_deadline_q` (§4.3/§4.7, row 30b — no consumer
    // exists: `smem_unit` ships without a deadline-hold face).
    output logic                                   is_valid_q,
    output dispatch_pkg::dispatch_bundle_t         is_bundle_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,
    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,
    output logic [11:0]                            tmrow_q,
    // The §2.7.1 CPSHAPE marker sideband (rides beside the issue face,
    // registered on the same edge as `is_bundle_q`; the copy dispatch shim
    // owes it ONE more rank — `pipe_delay #(.DEPTH(1))` — to arrive aligned
    // with the dispatch face, the same total two-edge travel the bundle
    // takes from the ACT cycle).
    output logic                                   cps_valid_q,
    output logic                                   shld_valid_q,
    output logic [LC_W-1:0]                        shld_deadline_q,
    output logic [LC_W-1:0]                        logical_cycle_q,
    // The §6.5 retirement pulse (consumed internally by the scheduler).
    output logic                                   deact_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        deact_warp_q,

    // ---- scoreboard state out (§8) -----------------------------------------
    // The set face the scheduler presents and the committed planes it scans.
    // The set face is per warp and one-hot-or-zero, the shape the scheduler
    // produces and the scoreboard consumes: `sb_set_oh[w]` is warp w's arming
    // bit and `sb_set_reg_w[w]` its destination register, meaningful only
    // where that bit is set. Exported for observation only — nothing outside
    // this node consumes it.
    output logic [NUM_WARPS-1:0]                   sb_set_oh,
    output logic [NUM_WARPS-1:0][dispatch_pkg::DEST_W-1:0] sb_set_reg_w,
    output logic                                   set_prev_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           set_prev_warp_q,
    output logic [dispatch_pkg::DEST_W-1:0]        set_prev_reg_q,
    output logic [NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0] pending_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q
);

    // ---- scheduler → scoreboard increment faces ----------------------------
    // Per warp and one-hot-or-zero, like the set face.
    logic [NUM_WARPS-1:0] tinc_oh;
    logic [NUM_WARPS-1:0] cinc_oh;
    logic [NUM_WARPS-1:0] linc_oh;

    // ---- opcol → gprf_file read drive --------------------------------------
    logic                              gr_en_a;
    logic [dispatch_pkg::WARP_W-1:0]   gr_warp_a;
    logic [dispatch_pkg::DEST_W-1:0]   gr_reg_a;
    logic                              gr_en_b;
    logic [dispatch_pkg::WARP_W-1:0]   gr_warp_b;
    logic [dispatch_pkg::DEST_W-1:0]   gr_reg_b;

    // ---- wb_arbiter → gprf_file write drive --------------------------------
    logic                               gw_en;
    logic [dispatch_pkg::WARP_W-1:0]    gw_warp;
    logic [dispatch_pkg::DEST_W-1:0]    gw_reg;
    logic [dispatch_pkg::LANES-1:0]     gw_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] gw_data;

    // ---- the §4.7 freeze replica indices this node consumes (header) -------
    // The map is global to the composition; these five are ours.
    localparam int unsigned WB_STALL_OPCOL = 0;
    localparam int unsigned WB_STALL_WS    = 1;
    localparam int unsigned WB_STALL_ALU   = 2;
    localparam int unsigned WB_STALL_DIV   = 3;
    localparam int unsigned WB_STALL_TMROW = 4;
    // The ALU's WB_SKID_REPL skid-select replicas, a contiguous slice past
    // the whole composition's scalar consumers (the map: 0..4 here, 5..7 and
    // 17..24 `sm_outer_cluster`'s, 8..12 `sm_top`'s scalars, 13..16 this
    // slice, 25 upward the tensor cluster's).
    localparam int unsigned WB_STALL_ALU_SKID = 13;

    // Index selector: the absolute map above, or replica 0 when the bank has
    // collapsed to a single flop (header).
    // The shared `stall_idx` spelling is deliberate across the cluster nodes
    // (header: the map stays written the one way); the VARHIDDEN waiver
    // covers the multi-SM elaboration, where this module-scope function
    // nests under the outer clusters' identically named ones.
    /* verilator lint_off VARHIDDEN */
    function automatic int unsigned stall_idx(input int unsigned idx);
    /* verilator lint_on VARHIDDEN */
        stall_idx = (STALL_REPL == 1) ? 0 : idx;
    endfunction

    // Either the bank covers every consumer in the whole composition — the
    // indices above are absolute, and `sm_outer_cluster` / `sm_top` slice
    // theirs out of the same vector — or it is the single collapsed flop.
    // The floor is this node's standalone width; every absolute index the
    // composition uses at or below this level is inside it.
    localparam int BAD_STALL_REPL = (STALL_REPL != 1 && STALL_REPL < 17) ? 1 : 0;
    generate
    if (BAD_STALL_REPL != 0) begin : g_stall_repl_guard
        issue_cluster_stall_bank_must_cover_every_freeze_consumer u_static_assert ();
    end
    endgenerate

    // ---- alu_unit → wb_arbiter, the FIXED_ALU client slice -----------------
    // The unit's selected face (§4.7).
    logic                               alu_fx_valid;
    logic [dispatch_pkg::WARP_W-1:0]    alu_fx_warp;
    logic [dispatch_pkg::DEST_W-1:0]    alu_fx_dest;
    logic [dispatch_pkg::LANES-1:0]     alu_fx_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] alu_fx_data;

    // ---- divide_unit → wb_arbiter, the dv_* completion slot ----------------
    logic [dispatch_pkg::WARP_W-1:0]    dv_warp_q;
    logic [dispatch_pkg::DEST_W-1:0]    dv_dest_q;
    logic [dispatch_pkg::LANES-1:0]     dv_mask_q;
    logic [dispatch_pkg::OPERAND_W-1:0] dv_data_q;

    // The arbiter's packed client-major fixed vectors (§4.7): client i lives
    // at [i*W +: W], so the concatenation runs SFU, MUL, ALU from the high
    // end — `dispatch_pkg::FIXED_ALU/FIXED_MUL/FIXED_SFU` = 0/1/2.
    logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::WARP_W-1:0]    fx_warp;
    logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::DEST_W-1:0]    fx_dest;
    logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::LANES-1:0]     fx_mask;
    logic [dispatch_pkg::NUM_FIXED*dispatch_pkg::OPERAND_W-1:0] fx_data;

    assign fx_valid = {sfu_fx_valid, mul_fx_valid, alu_fx_valid};
    assign fx_warp  = {sfu_fx_warp,  mul_fx_warp,  alu_fx_warp};
    assign fx_dest  = {sfu_fx_dest,  mul_fx_dest,  alu_fx_dest};
    assign fx_mask  = {sfu_fx_mask,  mul_fx_mask,  alu_fx_mask};
    assign fx_data  = {sfu_fx_data,  mul_fx_data,  alu_fx_data};

    // =========================================================================
    // The issue stage (§4.3) and its state block (§8)
    // =========================================================================

    warp_scheduler #(
        .NUM_WARPS         (NUM_WARPS),
        .GATHER_ENTRIES    (GATHER_ENTRIES),
        .LDST_FIFO_ENTRIES (LDST_FIFO_ENTRIES),
        .SMEM_FIFO_DEPTH   (SMEM_FIFO_DEPTH),
        .TENSOR_FIFO_DEPTH (TENSOR_FIFO_DEPTH),
        .COPY_FIFO_DEPTH   (COPY_FIFO_DEPTH),
        .LC_W              (LC_W)
    ) u_sched (
        .clk                       (clk),
        .rst_n                     (rst_n),
        .hd0_valid_q               (hd0_valid_q),
        .hd0_entry_q               (hd0_entry_q),
        .hd1_valid_q               (hd1_valid_q),
        .hd1_entry_q               (hd1_entry_q),
        .hd0_pend_q                (hd0_pend_q),
        .hd1_pend_q                (hd1_pend_q),
        .mask_q                    (mask_q),
        .hd_pop                    (hd_pop),
        .deact_valid_q             (deact_valid_q),
        .deact_warp_q              (deact_warp_q),
        .bs_clear                  (bs_clear),
        .rdz_clear                 (rdz_clear),
        .rc_hold                   (rc_hold),
        .rc_clear                  (rc_clear),
        .ar_valid                  (ar_valid),
        .ar_warp                   (ar_warp),
        .ar_setrpc                 (ar_setrpc),
        .ar_hold                   (ar_hold),
        .ar_pc                     (ar_pc),
        .ar_imm                    (ar_imm),
        .panic_issue_inhibit       (panic_issue_inhibit),
        .fl_flush                  (fl_flush),
        .dv_busy_q                 (dv_busy_q),
        .ten_size_q                (ten_size_q),
        .ten_pushes_q              (ten_pushes_q),
        .cp_size_q                 (cp_size_q),
        .cp_pushes_q               (cp_pushes_q),
        .cp_full_q                 (cp_full_q),
        .st_fifo_count_q           (st_fifo_count_q),
        .st_fifo_pushes_q          (st_fifo_pushes_q),
        .sm_fifo_size_q            (sm_fifo_size_q),
        .sm_completions_q          (sm_completions_q),
        .sm_store_path_quiescent_q (sm_store_path_quiescent_q),
        .par_conflict              (par_conflict),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q),
        .sb_set_oh                 (sb_set_oh),
        .sb_set_reg_w              (sb_set_reg_w),
        .tinc_oh                   (tinc_oh),
        .cinc_oh                   (cinc_oh),
        .linc_oh                   (linc_oh),
        .set_prev_valid_q          (set_prev_valid_q),
        .set_prev_warp_q           (set_prev_warp_q),
        .set_prev_reg_q            (set_prev_reg_q),
        .lch_valid                 (lch_valid),
        .lch_warps                 (lch_warps),
        .gbar_all_arrived_q        (gbar_all_arrived_q),
        .gbar_release              (gbar_release),
        .is_valid_q                (is_valid_q),
        .is_bundle_q               (is_bundle_q),
        .tmrow_q                   (tmrow_q),
        .cps_valid_q               (cps_valid_q),
        .swb_valid_q               (shld_valid_q),
        .swb_deadline_q            (shld_deadline_q),
        .logical_cycle_q           (logical_cycle_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .diag_q                    (diag_q),
        .wb_stall_q                (wb_stall_q[stall_idx(WB_STALL_WS)])
    );

    scoreboard #(
        .NUM_WARPS (NUM_WARPS)
    ) u_sb (
        .clk                  (clk),
        .rst_n                (rst_n),
        .sb_set_oh            (sb_set_oh),
        .sb_set_reg_w         (sb_set_reg_w),
        .cmt_valid_q          (cmt_valid_q),
        .cmt_warp_q           (cmt_warp_q),
        .cmt_dest_q           (cmt_dest_q),
        .tinc_oh              (tinc_oh),
        .tcomp_valid          (tcomp_valid),
        .tcomp_warp           (tcomp_warp),
        .cinc_oh              (cinc_oh),
        .ccomp_valid_q        (ccomp_valid_q),
        .ccomp_warp_q         (ccomp_warp_q),
        .linc_oh              (linc_oh),
        .gdec_valid           (gdec_valid),
        .gdec_warp            (gdec_warp),
        .gxd_valid_q          (gxd_valid_q),
        .gxd_warp_q           (gxd_warp_q),
        .eret_valid_q         (eret_valid_q),
        .eret_warp_q          (eret_warp_q),
        .pending_q            (pending_q),
        .outstanding_tensor_q (outstanding_tensor_q),
        .outstanding_copy_q   (outstanding_copy_q),
        .outstanding_lsu_q    (outstanding_lsu_q)
    );

    // =========================================================================
    // The spine (§4.4/§4.7/§7)
    // =========================================================================

    opcol u_opcol (
        .clk           (clk),
        .rst_n         (rst_n),
        .is_valid_q    (is_valid_q),
        .is_bundle_q   (is_bundle_q),
        .gr_en_a       (gr_en_a),
        .gr_warp_a     (gr_warp_a),
        .gr_reg_a      (gr_reg_a),
        .gr_en_b       (gr_en_b),
        .gr_warp_b     (gr_warp_b),
        .gr_reg_b      (gr_reg_b),
        .dp_valid_q    (dp_valid_q),
        .dp_bundle_q   (dp_bundle_q),
        .deact_valid_q (deact_valid_q),
        .deact_warp_q  (deact_warp_q),
        .wb_stall_q    (wb_stall_q[stall_idx(WB_STALL_OPCOL)])
    );

    // ---- host preload → gprf_file write mux --------------------------------
    // Preload wins; the §6.2 sequencing contract keeps the two drives
    // temporally disjoint (preload only from machine-idle, when the arbiter
    // has nothing to commit), so the mux never arbitrates live traffic.
    logic                               gpw_en;
    logic [dispatch_pkg::WARP_W-1:0]    gpw_warp;
    logic [dispatch_pkg::DEST_W-1:0]    gpw_reg;
    logic [dispatch_pkg::LANES-1:0]     gpw_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] gpw_data;
    assign gpw_en   = gw_en | pl_we;
    assign gpw_warp = pl_we ? pl_warp : gw_warp;
    assign gpw_reg  = pl_we ? pl_reg  : gw_reg;
    assign gpw_mask = pl_we ? {dispatch_pkg::LANES{1'b1}} : gw_mask;
    assign gpw_data = pl_we ? {dispatch_pkg::LANES{pl_data}} : gw_data;

    gprf_file #(
        .NUM_WARPS (dispatch_pkg::NUM_WARPS),
        .LANES     (dispatch_pkg::LANES),
        .WORD_W    (dispatch_pkg::WORD_W)
    ) u_gprf (
        .clk         (clk),
        .rd_en_a     (gr_en_a),
        .rd_warp_a   (gr_warp_a),
        .rd_reg_a    (gr_reg_a),
        .rd_data_a_q (dp_op_a_q),
        .rd_en_b     (gr_en_b),
        .rd_warp_b   (gr_warp_b),
        .rd_reg_b    (gr_reg_b),
        .rd_data_b_q (dp_op_b_q),
        .wr_en       (gpw_en),
        .wr_warp     (gpw_warp),
        .wr_reg      (gpw_reg),
        .wr_mask     (gpw_mask),
        .wr_data     (gpw_data)
    );

    wb_arbiter #(
        .STALL_REPL (STALL_REPL)
    ) u_wb_arbiter (
        .clk           (clk),
        .rst_n         (rst_n),
        .wbr_valid_q   (wbr_valid_q),
        .wbr_warp_q    (wbr_warp_q),
        .wbr_dest_q    (wbr_dest_q),
        .wbr_mask_q    (wbr_mask_q),
        .wbr_data_q    (wbr_data_q),
        .swb_valid_q   (swb_valid_q),
        .swb_warp_q    (swb_warp_q),
        .swb_dest_q    (swb_dest_q),
        .swb_data_q    (swb_data_q),
        .fx_valid      (fx_valid),
        .fx_warp       (fx_warp),
        .fx_dest       (fx_dest),
        .fx_mask       (fx_mask),
        .fx_data       (fx_data),
        .dv_valid_q    (dv_valid_q),
        .dv_due_q      (dv_due_q),
        .dv_warp_q     (dv_warp_q),
        .dv_dest_q     (dv_dest_q),
        .dv_mask_q     (dv_mask_q),
        .dv_data_q     (dv_data_q),
        .gw_en         (gw_en),
        .gw_warp       (gw_warp),
        .gw_reg        (gw_reg),
        .gw_mask       (gw_mask),
        .gw_data       (gw_data),
        .cmt_valid_q   (cmt_valid_q),
        .cmt_warp_q    (cmt_warp_q),
        .cmt_dest_q    (cmt_dest_q),
        .cmt_mask_q    (cmt_mask_q),
        .was_frozen_q  (was_frozen_q),
        .wb_stall_q    (wb_stall_q),
        .wbr_accept    (wbr_accept),
        .swb_take      (swb_take),
        .fx_take       (fx_take),
        .dv_take       (dv_take)
    );

    // =========================================================================
    // The two composed execution units (§4.5/§4.6/§4.7)
    // =========================================================================

    // ---- the §6.4 launched-warp count --------------------------------------
    // `num_warps` (CSR 0xC02) is the count of warps the §6.2 launch pulse made
    // resident, not the elaborated NUM_WARPS geometry, so it is a launch-time
    // fact and this node is where the launch face and its ALU consumer meet.
    // The count is popcount(lch_warps) latched on the pulse — the same edge
    // and the same word `warp_scheduler`'s residency plane loads, so the CSR
    // and §4.3 eligibility can never disagree about who is resident.
    //
    // Kernel-constant once latched: the launch pulse is legal only from
    // machine idle (§6.2), so no in-flight CSR read can straddle a change and
    // the value needs no alignment with any pipeline rank.
    //
    // The reset value is the full geometry, mirroring `active_q`'s
    // reset-all-active convention — it is what a standalone TB or probe that
    // never pulses launch reads.
    localparam int                    WCNT_W     = dispatch_pkg::WARP_W + 1;
    localparam logic [WCNT_W-1:0]     WCNT_ONE   = WCNT_W'(1);
    localparam logic [WCNT_W-1:0]     NWARPS_RST = WCNT_W'(NUM_WARPS);

    logic [WCNT_W-1:0] lch_count;
    logic [WCNT_W-1:0] nwarps_q;

    always_comb begin
        lch_count = '0;
        for (int unsigned w = 0; w < NUM_WARPS; w++) begin
            if (lch_warps[w]) lch_count = lch_count + WCNT_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            nwarps_q <= NWARPS_RST;
        end else if (lch_valid) begin
            nwarps_q <= lch_count;
        end
    end

    // ---- the TMEM row sideband's operand-collect rank ----------------------
    // `warp_scheduler` publishes the §2.2 issue-resolved effective row BESIDE
    // its issue face, one rank ahead of the dispatch face, and states that the
    // rank closing that gap belongs to the composition. This node is that
    // composition for `TMEMRD`: it holds both the scheduler and the ALU, and
    // the ALU's `tm_req_row` is a combinational read off the dispatch face, so
    // the sideband owes exactly the one rank `opcol` puts between them.
    //
    // The enable is `!wb_stall_q` off this rank's own replica — the same
    // registered stall that freezes `opcol`'s sideband rank and the GPRF read
    // enables one index over — so the row holds with the
    // dispatch presentation it shadows and a held `TMEMRD` re-queries the same
    // row on every cycle of the hold. The tensor dispatch shim owns the
    // identical rank on its own path (`tensor_dispatch`'s `tmrow_delay`); the
    // two consumers sit at the same face and neither can read the other's.
    logic [11:0] tmrow_dp_q;

    pipe_delay #(
        .WIDTH (12),
        .DEPTH (1)
    ) u_tmrow_delay (
        .clk (clk),
        .en  (!wb_stall_q[stall_idx(WB_STALL_TMROW)]),
        .d   (tmrow_q),
        .q   (tmrow_dp_q)
    );
    // The ALU's skid-select slice of the bank, or the collapsed flop
    // replicated when the bank is one bit.
    logic [dispatch_pkg::WB_SKID_REPL-1:0] alu_stall_skid;
    generate
    if (STALL_REPL == 1) begin : g_alu_skid_one
        assign alu_stall_skid = {dispatch_pkg::WB_SKID_REPL{wb_stall_q[0]}};
    end else begin : g_alu_skid_bank
        assign alu_stall_skid = wb_stall_q[WB_STALL_ALU_SKID +: dispatch_pkg::WB_SKID_REPL];
    end
    endgenerate


    alu_unit u_alu (
        .clk                  (clk),
        .rst_n                (rst_n),
        .dp_valid_q           (dp_valid_q),
        .dp_bundle_q          (dp_bundle_q),
        .dp_rs1_q             (dp_op_a_q),
        .dp_rs2_q             (dp_op_b_q),
        .jn_valid             (jn_valid),
        .jn_outcome           (jn_outcome),
        .jn_next_pc           (jn_next_pc),
        .jn_drain_n           (jn_drain_n),
        .tmrow_dp_q           (tmrow_dp_q),
        .nwarps_q             (nwarps_q),
        .sm_id                (sm_id),
        .num_sms              (num_sms),
        .tm_req               (tm_req),
        .tm_req_row           (tm_req_row),
        .tm_row               (tm_row),
        .rdr_valid            (rdr_valid),
        .rdr_warp             (rdr_warp),
        .rdr_target           (rdr_target),
        .bs_clear             (bs_clear),
        .dv_push              (dv_push),
        .dv_push_warp         (dv_push_warp),
        .dv_push_other_pc     (dv_push_other_pc),
        .dv_push_other_mask   (dv_push_other_mask),
        .dv_push_restore_mask (dv_push_restore_mask),
        .fx_valid             (alu_fx_valid),
        .fx_warp              (alu_fx_warp),
        .fx_dest              (alu_fx_dest),
        .fx_mask              (alu_fx_mask),
        .fx_data              (alu_fx_data),
        .wb_stall_q           (wb_stall_q[stall_idx(WB_STALL_ALU)]),
        .wb_stall_skid_q      (alu_stall_skid),
        .was_frozen_q         (was_frozen_q)
    );

    divide_unit u_div (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_valid_q),
        .dp_bundle_q (dp_bundle_q),
        .dp_rs1_q    (dp_op_a_q),
        .dp_rs2_q    (dp_op_b_q),
        .dv_valid_q  (dv_valid_q),
        .dv_due_q    (dv_due_q),
        .dv_warp_q   (dv_warp_q),
        .dv_dest_q   (dv_dest_q),
        .dv_mask_q   (dv_mask_q),
        .dv_data_q   (dv_data_q),
        .busy_q      (dv_busy_q),
        .dv_take     (dv_take),
        .wb_stall_q  (wb_stall_q[stall_idx(WB_STALL_DIV)])
    );

endmodule
