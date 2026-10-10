// sm_outer_cluster — the SM's OUTER LOOP composed as one node:
// `frontend_cluster` + `issue_cluster` + `reconv_stack` + `multiply_unit` +
// `sfu_unit`. Given a preloaded instruction image and a launch pulse, a real
// RV32 program runs fetch → decode → issue → operand collect → execute →
// writeback → redirect/retire → fetch with NO model anywhere in the path: the
// PC file, the instruction buffers, the scheduler, the scoreboard, the
// register file, the arbiter, the divergence stack and four execution units
// are all the real ones.
//
// Sim mirror: `FetchStage` + `DecodeStage` + `InstructionBuffer` +
// `IssueStage` + `Scoreboard` + `OperandCollector` + `RegisterFile` +
// `WritebackArbiter` + `AluUnit` / `MultiplyUnit` / `DivideUnit` / `SfuUnit`,
// with `FunctionalModel`'s §2.6 divergence state beside them.
//
// WHAT CLOSING THE OUTER LOOP BUYS. Three things that were TB obligations in
// `issue_cluster` and `frontend_cluster` alike become MECHANICAL here:
//   - THE HEAD FACE HAS A REAL PRODUCER. §4.2's two-deep advance contract
//     ("hd1 of a popping cycle is hd0 of the next") was a rule each TB had to
//     honour by construction; it is now `instr_buffer`'s shift structure.
//   - THE REDIRECT CLOSES. `alu_unit`'s EX3 redirect reaches
//     `frontend_cluster`'s boundary register in its own cycle and the PC
//     file, the buffer flush and the pending-entry drop the cycle after, and
//     `fetch_unit`'s `rdz_clear` answer reaches the scheduler's shadow
//     tracker on that same apply cycle. Neither end is TB-driven any more.
//   - THE DIVERGENCE STATE IS REAL. `reconv_stack` answers every `JOIN` and
//     takes every divergent branch's push, so the per-warp active mask the
//     scheduler stamps on each issued bundle is §2.6's mask and not a
//     constant.
//
// COMPOSITION SCOPE (what is still absent). LDST, SMEM, TENSOR and COPY are
// NOT composed: their dispatch-side consumption is the broadcast dispatch face
// exported below (§4.5's pull model — a unit that is not here simply does not
// self-select), and their backward faces stay at this node's edge, pin-for-pin
// their real producers' so integration is wiring:
//   - the four FIFO-occupancy pin pairs (§4.3's gates) and the TMEM row-parity
//     verdict;
//   - the four scoreboard completion faces (§4.6.1, §4.6.2, §5.2/§5.2.1);
//   - the writeback arbiter's gather and SMEM client faces;
//   - the TMEMRD row face (`tm_req` / `tm_req_row` out, `tm_row` in).
// The panic controller (D5) does not exist; `panic_issue_inhibit` / `fl_flush`
// and the two panic REPORT faces (`pf_*` from issue, `pn_*` from the stack)
// are real ports here, tagged PROVISIONAL. The host control plane (§6.2/§6.3/
// §6.7) is likewise absent, so its three load/launch faces — the image port,
// the argument preload and the SFU table image — are driven by the harness.
//
// THE FIXED CLIENT ARRAY IS NOW FULL. `issue_cluster`'s two UNUSED fixed
// writeback clients were the ones `multiply_unit` and `sfu_unit` own, and they
// are wired to those units here — one `fx_*` face each, the unit's own select
// over its result and skid ranks. Nothing drives them from outside:
// the §4.3 binding bitmap's discipline — present only at the slot the issue
// that produced the result reserved — is enforced by the real units against
// the real bitmap, which is the second mechanical contract this node buys.
//
// ---------------------------------------------------------------------
// THE FREEZE REPLICA BANK (§4.7)
//
// `wb_arbiter`, inside `issue_cluster`, emits `wb_stall_q` as a bank of
// identical one-rank replicas of the stall equation — one flop per consumer,
// so no replica's clock-enable fan-out leaves the size class the fabric routes
// from a single driver. The bank passes through this node whole; each consumer
// takes exactly ONE index, never a re-registered copy. The index map is global
// to the composition and `issue_cluster`'s header carries it in full; the
// three consumers that live here take:
//
//   5  `u_reconv`   the shadow pipe and the walk advance
//   6  `u_mul`      the multiply unit's ranks
//   7  `u_sfu`      the SFU's ranks
//
// STALL_REPL == 1 collapses the bank to one flop for the whole domain, the
// shape a dedicated high-fan-out distribution network wants; every index then
// resolves to 0 through `stall_idx()`.
//
// `was_frozen_q` — the arbiter's second rank, "the previous edge was frozen" —
// is the dedup key `alu_unit` (inside `issue_cluster`) and `reconv_stack` MUST
// share: it is what makes a once-per-presentation side effect fire on the
// FIRST cycle of a hold, and the two units resolve the same JOIN.
//
// ---------------------------------------------------------------------
// THE ONE PIECE OF GLUE: THE REDIRECT MERGE (§4.2)
//
// Everything else in this node is a wire. §4.2 carries ONE redirect per cycle
// end to end — one PC write, one buffer flush, one pending-entry drop — and
// this composition is the first place TWO producers of it meet:
//
//   - `issue_cluster`'s `rdr_*`, which is `alu_unit`'s EX3 transient: a
//     mispredicted branch, a jump, or a `JOIN_SWITCH`.
//   - `reconv_stack`'s `rdr_*`, the deep-drain redirect a walk
//     owes from the final pop of a >= 2-entry merge that ends at a live
//     parked group, presented from the stack's registered slot the cycle
//     after that pop.
//
// They merge as a PLAIN OR because they are DISJOINT BY CONSTRUCTION, and the
// construction is the stack's own registered redirect slot: `rdr_busy` below
// is wired to the ALU's `rdr_valid`, and a slot holding a walk's redirect
// simply does not present while that stands, with `rc_hold` spanning every
// cycle it is pending. The slots also present one warp at a time (lowest
// index first), so the stack side is single-warp too. The merge is
// therefore a priority select whose priority arm can never actually arbitrate:
// the ALU is named first because it is the side with no deferral mechanism,
// and the two valids being simultaneously high would be a defect in the grant,
// not a case this select resolves. Both claimants' valids leave the node so a
// testbench can assert that.
//
// ---------------------------------------------------------------------
// THE TWO RESIDENCY COPIES LOAD TOGETHER (§6.2 step 4, §6.5)
//
// `fetch_unit` and `warp_scheduler` each keep a per-warp residency vector, and
// `fetch_unit`'s header records why the copy is duplicated. The launch pulse
// therefore fans to BOTH from one set of pins, so the two load the same warp
// set on the same edge, and `opcol`'s §6.5 retirement pulse fans back to both
// from one source. `reconv_stack` takes the same pulse for the third piece of
// §6.2 state — every launched warp's mask reset to all-ones, its arm cleared
// and its stack emptied. A partial-warp launch is the case that makes the
// fan-out load-bearing: an unlaunched warp must be absent from the §4.9
// barrier-release target AND from the fetch scan, and one pulse to three
// consumers is what makes those answers agree.
//
// ---------------------------------------------------------------------
// THE EXECUTION-UNIT SHAPES ARE NOT PARAMETERS HERE
//
// `multiply_unit`'s `NUM_LANES` and `sfu_unit`'s `NUM_LANES` are left at their
// own defaults rather than forwarded. Each sets its unit's §4.7
// issue→writeback offset (the group-drain count is `LANES / NUM_LANES`), and
// those offsets are PINNED CONSTANTS in `issue_pkg` — `WB_OFF_MULTIPLY` = 15
// and `WB_OFF_SFU` = 28 — which `warp_scheduler`'s binding bitmap reserves
// against. A parameter here could move a unit's real completion cycle off the
// slot the scheduler reserved for it, which is a silent writeback collision
// rather than an elaboration error. The narrow-datapath geometry moves in
// `dispatch_pkg` / `issue_pkg` together or not at all.
//
// NO LOGIC LIVES HERE beyond the three redirect-merge assignments and the
// unused-output sinks. Storage is the members': 64 M10K (`gprf_file`'s bank
// replicas) + `instr_mem`'s image (32 M10K at the default 8192 words, a
// geometry estimate) + the
// SFU's table/descriptor image, plus `reconv_stack`'s 56 MLABs and the SFU's
// own MLAB/DSP cost — no block of it this node's.
module sm_outer_cluster #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,

    // §4.2's per-warp instruction-buffer depth and §4.1's image size, both
    // forwarded to `frontend_cluster` (whose header states why the buffer
    // depth is structurally shared inside it).
    parameter int unsigned IB_DEPTH   = 3,
    parameter int unsigned IMEM_WORDS = 8192,

    // §2.6's `divergence_stack_depth` (a power of two >= 2, `prim_ram_mlab`'s
    // rule); 32 is the SimConfig default.
    parameter int unsigned RECONV_DEPTH = 32,

    // The scheduler's §4.3 gate geometry, forwarded verbatim through
    // `issue_cluster` (each occupancy cap must track its producer's own depth
    // at integration — see `warp_scheduler`'s parameter comments).
    parameter int unsigned GATHER_ENTRIES    = 4,
    parameter int unsigned LDST_FIFO_ENTRIES = 4,
    parameter int unsigned SMEM_FIFO_DEPTH   = 4,
    parameter int unsigned TENSOR_FIFO_DEPTH = 128,
    parameter int unsigned COPY_FIFO_DEPTH   = 16,
    parameter int unsigned LC_W              = 16,

    // §4.7's stall-flop replica count, forwarded to `issue_cluster`. The index
    // map is absolute (header), so this is not a knob a node may narrow on its
    // own: the guard admits the collapsed single flop or a bank at least as
    // wide as this node's standalone default.
    parameter int unsigned STALL_REPL        = 25
) (
    input  logic                                   clk,
    input  logic                                   rst_n,

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    // One pulse, three consumers (header): the fetch PC file and residency,
    // the scheduler's residency plane, and the §2.6 divergence state.
    input  logic                                   lch_valid,
    input  logic [31:0]                            lch_pc,
    input  logic [NUM_WARPS-1:0]                   lch_warps,

    // ---- §4.9.1 grid-barrier plane (wires to `issue_cluster`) -------------
    // The scheduler's SM-local all-arrived predicate out and the sync node's
    // release grant in, both REGISTERED forward and both pure wires here.
    output logic                                   gbar_all_arrived_q,
    input  logic                                   gbar_release,

    // ---- §6.4 SM identity straps in (constant per instance) ---------------
    input  logic [7:0]                             sm_id,
    input  logic [7:0]                             num_sms,

    // ---- program load in (REGISTERED forward, §4.1) -----------------------
    // `instr_mem`'s second port, "idle during execution" — the §6.7 DMA
    // engine's eventual face. Accepted unconditionally; no backpressure.
    input  logic                                   im_we,
    input  logic [$clog2(IMEM_WORDS)-1:0]          im_waddr,
    input  logic [31:0]                            im_wdata,

    // ---- argument preload in (REGISTERED forward, §6.3) -------------------
    // One whole-warp GPRF register per pulse, the 32-bit value replicated to
    // every lane. INPUT CONTRACT: machine-idle only (§6.2 orders argument
    // staging before the launch pulse), never with `pl_reg == 0`.
    input  logic                                   pl_we,
    input  logic [dispatch_pkg::WARP_W-1:0]        pl_warp,
    input  logic [dispatch_pkg::DEST_W-1:0]        pl_reg,
    input  logic [dispatch_pkg::WORD_W-1:0]        pl_data,

    // ---- SFU table/descriptor load in (PROVISIONAL, §2.3.3/§6.2) ----------
    // The future CSR/DMA host loader's face. INPUT CONTRACT: before launch.
    input  logic                                   tl_wen,
    input  logic [dispatch_pkg::SFU_LD_ADDR_W-1:0] tl_addr,
    input  logic [dispatch_pkg::WORD_W-1:0]        tl_data,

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
    // `drain_parity_*` pair via `tensor_core_cluster`.
    input  logic [1:0]                             par_conflict,

    // ---- scoreboard completion faces in (§4.6.1/§4.6.2/§5.2, §8) ----------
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

    // ---- TMEMRD row in (§4.6/§7.1; stands during the op's EX3) ------------
    input  logic [dispatch_pkg::OPERAND_W-1:0]     tm_row,

    // ---- panic control in (§4.8.1; PROVISIONAL — no controller yet) -------
    // CONTRACT: an inhibit without the same-cycle flush lets the held issue
    // present once more (`warp_scheduler` header).
    input  logic                                   panic_issue_inhibit,
    input  logic                                   fl_flush,

    // ---- dispatch broadcast face out (REGISTERED forward, §4.4/§4.5) ------
    // A REAL cluster edge: LDST, SMEM, TENSOR and COPY are exactly the
    // consumers still missing, and each self-selects on `dp_bundle_q.unit`.
    // The operand vectors are `gprf_file`'s read-data registers.
    output logic                                   dp_valid_q,
    output dispatch_pkg::dispatch_bundle_t         dp_bundle_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_a_q,
    output logic [dispatch_pkg::OPERAND_W-1:0]     dp_op_b_q,

    // ---- TMEMRD request out (COMBINATIONAL forward, the op's EX0) ---------
    output logic                                   tm_req,
    output logic [11:0]                            tm_req_row,

    // ---- writeback grants / arbiter state out (§4.7) ----------------------
    // The client grants (COMBINATIONAL backward, each ILLEGAL while its
    // face's valid is low) and the arbiter-side state the §4.7 <=1-due
    // invariant is written over. `fx_valid` is the FULL three-wide
    // vector of composed clients (ALU / MULTIPLY / SFU).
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
    // once-per-presentation dedup key (header). Consumed INTERNALLY by
    // `alu_unit` and `reconv_stack`; exported for observability.
    output logic                                   was_frozen_q,
    // The §4.7 writeback stall (REGISTERED backward), asserted = blocking
    // ("this cycle is frozen"): the replica bank, passed through whole.
    // Indices 0..7 are consumed INTERNALLY; the rest leave for the members
    // that compose in `sm_top`, one index each (header).
    output logic [STALL_REPL-1:0]                  wb_stall_q,

    // ---- issue-stage observability out ------------------------------------
    output logic                                   is_valid_q,
    output dispatch_pkg::dispatch_bundle_t         is_bundle_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTCOME_W-1:0] diag_q,
    output logic                                   pf_valid_q,
    output logic [issue_pkg::WARP_W-1:0]           pf_warp_q,
    output logic [3:0]                             pf_cause_q,
    output logic [11:0]                            tmrow_q,
    // The §2.7.1 CPSHAPE marker sideband (rides beside the issue face).
    output logic                                   cps_valid_q,
    // The scheduler's reserved-SHLD deadline pair (§4.3/§4.7, row 30b — no
    // consumer exists: `smem_unit` ships without a deadline-hold face).
    output logic                                   shld_valid_q,
    output logic [LC_W-1:0]                        shld_deadline_q,
    output logic [LC_W-1:0]                        logical_cycle_q,
    // The §6.5 retirement pulse (consumed internally by BOTH residency
    // copies — the scheduler's and the fetch stage's).
    output logic                                   deact_valid_q,
    output logic [dispatch_pkg::WARP_W-1:0]        deact_warp_q,
    // The ALU's correct-resolve shadow clear (§4.3, row 5).
    output logic [NUM_WARPS-1:0]                   bs_clear,

    // ---- scoreboard state out (§8) -----------------------------------------
    output logic [NUM_WARPS-1:0]                   sb_set_oh,
    output logic [NUM_WARPS-1:0][dispatch_pkg::DEST_W-1:0] sb_set_reg_w,
    output logic [NUM_WARPS-1:0][dispatch_pkg::NUM_REGS-1:0] pending_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_tensor_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_copy_q,
    output logic [NUM_WARPS-1:0][issue_pkg::OUTSTANDING_W-1:0] outstanding_lsu_q,

    // ---- front-end observability out ---------------------------------------
    // The head face's valid vectors and the pop that advances them are
    // INTERNAL edges here; they leave the node so a testbench can watch the
    // join the composition exists to make. The entry payloads do not — a
    // reader of the face reads `is_bundle_q` one rank later instead.
    output logic [NUM_WARPS-1:0]                   hd0_valid_q,
    output logic [NUM_WARPS-1:0]                   hd1_valid_q,
    output logic [NUM_WARPS-1:0]                   hd_pop,
    output logic [NUM_WARPS-1:0]                   ib_full_q,
    output logic [NUM_WARPS-1:0]                   rdz_clear,
    output logic                                   fd_valid_q,
    output logic [WARP_W-1:0]                      fd_warp_q,
    output logic [31:0]                            fd_pc_q,
    output logic [31:0]                            fd_instr_q,
    output logic                                   busy_q,
    output logic                                   arr_taken,
    output logic [31:0]                            arr_next_pc,
    output logic                                   skip_backpressure,
    output logic                                   skip_all_full,

    // ---- residency out (§6.2/§6.5/§6.6) -----------------------------------
    output logic [NUM_WARPS-1:0]                   active_q,
    output logic                                   all_inactive,

    // ---- the merged redirect channel out (§4.2) ---------------------------
    // The node's one piece of glue (header). `rdr_*` is what `frontend_cluster`
    // consumes; the two claimants' valids leave the node beside it so the
    // one-redirect-per-cycle invariant is assertable from outside.
    output logic                                   rdr_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        rdr_warp,
    output logic [31:0]                            rdr_target,
    output logic                                   rdr_alu_valid,
    output logic                                   rdr_walk_valid,

    // ---- §2.6 divergence-state observability out --------------------------
    output logic [NUM_WARPS-1:0][dispatch_pkg::LANES-1:0] mask_q,
    output logic [NUM_WARPS-1:0]                   rc_hold,
    output logic [NUM_WARPS-1:0]                   rc_clear,
    output logic                                   jn_valid,
    output logic                                   dv_push,

    // ---- divergence-stack panic face out (§4.8.1; PROVISIONAL) ------------
    output logic                                   pn_valid,
    output logic [dispatch_pkg::WARP_W-1:0]        pn_warp,
    output logic [31:0]                            pn_pc,
    output logic [3:0]                             pn_cause
);

    // ---- the two-deep head face's payload (frontend -> issue, INTERNAL) ----
    // Warp w occupies bits [w*issue_pkg::IB_ENTRY_W +: issue_pkg::IB_ENTRY_W].
    logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q;
    logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q;
    // The §8 pending bits riding beside each head entry (frontend -> issue),
    // and the three ports the buffers maintain them from (issue -> frontend):
    // the committed pending plane, the arbiter's clear, and the issue stage's
    // set face delayed one cycle. This node is where the §4.3 RAW/WAW read
    // closes — the loop crosses the same boundary in both directions, and
    // every wire of it is a flop output (`instr_buffer`'s header).
    logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd0_pend_q;
    logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd1_pend_q;
    logic                                       set_prev_valid_q;
    logic [dispatch_pkg::WARP_W-1:0]            set_prev_warp_q;
    logic [dispatch_pkg::DEST_W-1:0]            set_prev_reg_q;

    // ---- the §2.6 arm face (issue -> stack, INTERNAL) ----------------------
    logic                            ar_valid;
    logic [dispatch_pkg::WARP_W-1:0] ar_warp;
    logic                            ar_setrpc;
    logic                            ar_hold;
    logic [31:0]                     ar_pc;
    logic [31:0]                     ar_imm;

    // ---- the divergence push's payload (ALU -> stack, INTERNAL) ------------
    logic [dispatch_pkg::WARP_W-1:0] dv_push_warp;
    logic [31:0]                     dv_push_other_pc;
    logic [dispatch_pkg::LANES-1:0]  dv_push_other_mask;
    logic [dispatch_pkg::LANES-1:0]  dv_push_restore_mask;

    // ---- the JOIN answer's payload (stack -> ALU, INTERNAL) ----------------
    dispatch_pkg::alu_join_e             jn_outcome;
    logic [31:0]                         jn_next_pc;
    logic [dispatch_pkg::JOIN_N_W-1:0]   jn_drain_n;

    // ---- the two redirect claimants' payloads (INTERNAL) -------------------
    logic [dispatch_pkg::WARP_W-1:0] alu_rdr_warp;
    logic [31:0]                     alu_rdr_target;
    logic [dispatch_pkg::WARP_W-1:0] wk_rdr_warp;
    logic [31:0]                     wk_rdr_target;

    // ---- the §4.7 freeze replica indices this node consumes (header) -------
    // The map is global to the composition; these three are ours.
    localparam int unsigned WB_STALL_RECONV = 5;
    localparam int unsigned WB_STALL_MUL    = 6;
    localparam int unsigned WB_STALL_SFU    = 7;
    // The two wide units' WB_SKID_REPL skid-select slices, past the ALU's
    // (13..16) in the composition's absolute map.
    localparam int unsigned WB_STALL_MUL_SKID = 17;
    localparam int unsigned WB_STALL_SFU_SKID = 21;

    // Index selector: the absolute map above, or replica 0 when the bank has
    // collapsed to a single flop (header).
    // The shared `stall_idx` spelling is deliberate across the cluster nodes
    // (header: the map stays written the one way); the VARHIDDEN waiver
    // covers the multi-SM elaboration, where this module-scope function
    // nests under sm_top's identically named one.
    /* verilator lint_off VARHIDDEN */
    function automatic int unsigned stall_idx(input int unsigned idx);
    /* verilator lint_on VARHIDDEN */
        stall_idx = (STALL_REPL == 1) ? 0 : idx;
    endfunction

    // Either the bank covers every consumer in the whole composition — `sm_top`
    // slices its own indices and the tensor cluster's out of the same vector —
    // or it is the single collapsed flop. The floor is this node's standalone
    // width; every absolute index used at or below this level is inside it.
    localparam int BAD_STALL_REPL = (STALL_REPL != 1 && STALL_REPL < 25) ? 1 : 0;
    generate
    if (BAD_STALL_REPL != 0) begin : g_stall_repl_guard
        sm_outer_cluster_stall_bank_must_cover_every_freeze_consumer u_static_assert ();
    end
    endgenerate

    // ---- the two composed fixed writeback clients (INTERNAL) ---------------
    // Each unit's SELECTED face — its own 2:1 over the result and skid ranks
    // behind it (§4.7).
    logic                               mul_fx_valid;
    logic [dispatch_pkg::WARP_W-1:0]    mul_fx_warp;
    logic [dispatch_pkg::DEST_W-1:0]    mul_fx_dest;
    logic [dispatch_pkg::LANES-1:0]     mul_fx_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] mul_fx_data;
    logic                               sfu_fx_valid;
    logic [dispatch_pkg::WARP_W-1:0]    sfu_fx_warp;
    logic [dispatch_pkg::DEST_W-1:0]    sfu_fx_dest;
    logic [dispatch_pkg::LANES-1:0]     sfu_fx_mask;
    logic [dispatch_pkg::OPERAND_W-1:0] sfu_fx_data;

    // =========================================================================
    // THE GLUE: §4.2's single redirect channel (header)
    // =========================================================================
    // A priority select whose priority arm can never arbitrate — the stack's
    // own grant makes the two valids disjoint, with the ALU named first
    // because it is the side that cannot defer.
    assign rdr_valid  = rdr_alu_valid | rdr_walk_valid;
    assign rdr_warp   = rdr_alu_valid ? alu_rdr_warp   : wk_rdr_warp;
    assign rdr_target = rdr_alu_valid ? alu_rdr_target : wk_rdr_target;

    // THE SHADOW CLEAR FOLLOWS THE REGISTERED REDIRECT. `frontend_cluster`
    // registers the redirect once at its boundary, so the buffer flush and
    // `rdz_clear` land one cycle after the resolve. Every other clear of the
    // branch shadow that can accompany a redirect — the stack's `rc_clear`
    // on the cycle its slot presents a switch-ending walk's redirect, and
    // the ALU's own drain-pop clear when its counter finishes on a resolve's
    // redirect cycle — must therefore be deferred to that registered clear too, or the
    // scheduler would see the shadow fall a cycle before the buffer is
    // flushed and issue one wrong-path instruction from the stale head. The
    // redirected warp's one-hot vetoes the ALU-side clears through `rc_hold`
    // and masks `rc_clear` in the redirect's own cycle; `rdz_clear`, which
    // stands the next cycle when the veto is gone, is the clear that lands.
    // A non-redirecting resolve is untouched: its clear lands in its own
    // cycle.
    logic [NUM_WARPS-1:0] rdr_now_oh;
    logic [NUM_WARPS-1:0] rc_hold_eff;
    logic [NUM_WARPS-1:0] rc_clear_eff;

    assign rdr_now_oh   = rdr_valid ? ({{(NUM_WARPS-1){1'b0}}, 1'b1} << rdr_warp)
                                    : {NUM_WARPS{1'b0}};
    assign rc_hold_eff  = rc_hold | rdr_now_oh;
    assign rc_clear_eff = rc_clear & ~rdr_now_oh;

    // =========================================================================
    // The front end (§4.1/§4.2)
    // =========================================================================

    frontend_cluster #(
        .NUM_WARPS         (NUM_WARPS),
        .WARP_W            (WARP_W),
        .IB_DEPTH          (IB_DEPTH),
        .IMEM_WORDS        (IMEM_WORDS)
    ) u_frontend (
        .clk               (clk),
        .rst_n             (rst_n),
        .lch_valid         (lch_valid),
        .lch_pc            (lch_pc),
        .lch_warps         (lch_warps),
        .im_we             (im_we),
        .im_waddr          (im_waddr),
        .im_wdata          (im_wdata),
        .hd0_valid_q       (hd0_valid_q),
        .hd0_entry_q       (hd0_entry_q),
        .hd1_valid_q       (hd1_valid_q),
        .hd1_entry_q       (hd1_entry_q),
        .hd0_pend_q        (hd0_pend_q),
        .hd1_pend_q        (hd1_pend_q),
        .pending_q         (pending_q),
        .cmt_valid_q       (cmt_valid_q),
        .cmt_warp_q        (cmt_warp_q),
        .cmt_dest_q        (cmt_dest_q),
        .set_prev_valid_q  (set_prev_valid_q),
        .set_prev_warp_q   (set_prev_warp_q),
        .set_prev_reg_q    (set_prev_reg_q),
        .ib_full_q         (ib_full_q),
        .hd_pop            (hd_pop),
        .rdr_valid         (rdr_valid),
        .rdr_warp          (rdr_warp),
        .rdr_target        (rdr_target),
        .rdz_clear         (rdz_clear),
        .deact_valid_q     (deact_valid_q),
        .deact_warp_q      (deact_warp_q),
        .active_q          (active_q),
        .all_inactive      (all_inactive),
        .fd_valid_q        (fd_valid_q),
        .fd_warp_q         (fd_warp_q),
        .fd_pc_q           (fd_pc_q),
        .fd_instr_q        (fd_instr_q),
        .busy_q            (busy_q),
        .arr_taken         (arr_taken),
        .arr_next_pc       (arr_next_pc),
        .skip_backpressure (skip_backpressure),
        .skip_all_full     (skip_all_full)
    );

    // =========================================================================
    // The issue->execute->writeback loop (§4.3-§4.7, §8)
    // =========================================================================

    issue_cluster #(
        .NUM_WARPS                 (NUM_WARPS),
        .GATHER_ENTRIES            (GATHER_ENTRIES),
        .LDST_FIFO_ENTRIES         (LDST_FIFO_ENTRIES),
        .SMEM_FIFO_DEPTH           (SMEM_FIFO_DEPTH),
        .TENSOR_FIFO_DEPTH         (TENSOR_FIFO_DEPTH),
        .COPY_FIFO_DEPTH           (COPY_FIFO_DEPTH),
        .LC_W                      (LC_W),
        .STALL_REPL                (STALL_REPL)
    ) u_issue (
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
        .rdz_clear                 (rdz_clear),
        .rc_hold                   (rc_hold_eff),
        .rc_clear                  (rc_clear_eff),
        .panic_issue_inhibit       (panic_issue_inhibit),
        .fl_flush                  (fl_flush),
        .lch_valid                 (lch_valid),
        .lch_warps                 (lch_warps),
        .gbar_all_arrived_q        (gbar_all_arrived_q),
        .gbar_release              (gbar_release),
        .sm_id                     (sm_id),
        .num_sms                   (num_sms),
        .pl_we                     (pl_we),
        .pl_warp                   (pl_warp),
        .pl_reg                    (pl_reg),
        .pl_data                   (pl_data),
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
        .tcomp_valid               (tcomp_valid),
        .tcomp_warp                (tcomp_warp),
        .ccomp_valid_q             (ccomp_valid_q),
        .ccomp_warp_q              (ccomp_warp_q),
        .gdec_valid                (gdec_valid),
        .gdec_warp                 (gdec_warp),
        .gxd_valid_q               (gxd_valid_q),
        .gxd_warp_q                (gxd_warp_q),
        .eret_valid_q              (eret_valid_q),
        .eret_warp_q               (eret_warp_q),
        .dp_valid_q                (dp_valid_q),
        .dp_bundle_q               (dp_bundle_q),
        .dp_op_a_q                 (dp_op_a_q),
        .dp_op_b_q                 (dp_op_b_q),
        .jn_valid                  (jn_valid),
        .jn_outcome                (jn_outcome),
        .jn_next_pc                (jn_next_pc),
        .jn_drain_n                (jn_drain_n),
        .tm_req                    (tm_req),
        .tm_req_row                (tm_req_row),
        .tm_row                    (tm_row),
        .rdr_valid                 (rdr_alu_valid),
        .rdr_warp                  (alu_rdr_warp),
        .rdr_target                (alu_rdr_target),
        .dv_push                   (dv_push),
        .dv_push_warp              (dv_push_warp),
        .dv_push_other_pc          (dv_push_other_pc),
        .dv_push_other_mask        (dv_push_other_mask),
        .dv_push_restore_mask      (dv_push_restore_mask),
        .bs_clear                  (bs_clear),
        .ar_valid                  (ar_valid),
        .ar_warp                   (ar_warp),
        .ar_setrpc                 (ar_setrpc),
        .ar_hold                   (ar_hold),
        .ar_pc                     (ar_pc),
        .ar_imm                    (ar_imm),
        .wbr_valid_q               (wbr_valid_q),
        .wbr_warp_q                (wbr_warp_q),
        .wbr_dest_q                (wbr_dest_q),
        .wbr_mask_q                (wbr_mask_q),
        .wbr_data_q                (wbr_data_q),
        .swb_valid_q               (swb_valid_q),
        .swb_warp_q                (swb_warp_q),
        .swb_dest_q                (swb_dest_q),
        .swb_data_q                (swb_data_q),
        .mul_fx_valid              (mul_fx_valid),
        .mul_fx_warp               (mul_fx_warp),
        .mul_fx_dest               (mul_fx_dest),
        .mul_fx_mask               (mul_fx_mask),
        .mul_fx_data               (mul_fx_data),
        .sfu_fx_valid              (sfu_fx_valid),
        .sfu_fx_warp               (sfu_fx_warp),
        .sfu_fx_dest               (sfu_fx_dest),
        .sfu_fx_mask               (sfu_fx_mask),
        .sfu_fx_data               (sfu_fx_data),
        .wbr_accept                (wbr_accept),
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
        .was_frozen_q              (was_frozen_q),
        .wb_stall_q                (wb_stall_q),
        .is_valid_q                (is_valid_q),
        .is_bundle_q               (is_bundle_q),
        .diag_q                    (diag_q),
        .pf_valid_q                (pf_valid_q),
        .pf_warp_q                 (pf_warp_q),
        .pf_cause_q                (pf_cause_q),
        .tmrow_q                   (tmrow_q),
        .cps_valid_q               (cps_valid_q),
        .shld_valid_q              (shld_valid_q),
        .shld_deadline_q           (shld_deadline_q),
        .logical_cycle_q           (logical_cycle_q),
        .deact_valid_q             (deact_valid_q),
        .deact_warp_q              (deact_warp_q),
        .sb_set_oh                 (sb_set_oh),
        .sb_set_reg_w              (sb_set_reg_w),
        .set_prev_valid_q          (set_prev_valid_q),
        .set_prev_warp_q           (set_prev_warp_q),
        .set_prev_reg_q            (set_prev_reg_q),
        .pending_q                 (pending_q),
        .outstanding_tensor_q      (outstanding_tensor_q),
        .outstanding_copy_q        (outstanding_copy_q),
        .outstanding_lsu_q         (outstanding_lsu_q)
    );

    // =========================================================================
    // The §2.6 divergence state block
    // =========================================================================
    // `rdr_busy` is the ALU's own redirect (header): the grant that makes the
    // two `rdr_*` faces disjoint lives inside this unit.

    reconv_stack #(
        .NUM_WARPS            (NUM_WARPS),
        .DEPTH                (RECONV_DEPTH)
    ) u_reconv (
        .clk                  (clk),
        .rst_n                (rst_n),
        .lch_valid            (lch_valid),
        .lch_warps            (lch_warps),
        .ar_valid             (ar_valid),
        .ar_warp              (ar_warp),
        .ar_setrpc            (ar_setrpc),
        .ar_hold              (ar_hold),
        .ar_pc                (ar_pc),
        .ar_imm               (ar_imm),
        .dp_valid_q           (dp_valid_q),
        .dp_bundle_q          (dp_bundle_q),
        .wb_stall_q           (wb_stall_q[stall_idx(WB_STALL_RECONV)]),
        .was_frozen_q         (was_frozen_q),
        .dv_push              (dv_push),
        .dv_push_warp         (dv_push_warp),
        .dv_push_other_pc     (dv_push_other_pc),
        .dv_push_other_mask   (dv_push_other_mask),
        .dv_push_restore_mask (dv_push_restore_mask),
        .jn_valid             (jn_valid),
        .jn_outcome           (jn_outcome),
        .jn_next_pc           (jn_next_pc),
        .jn_drain_n           (jn_drain_n),
        .rdr_busy             (rdr_alu_valid),
        .mask_q               (mask_q),
        .rc_hold              (rc_hold),
        .rc_clear             (rc_clear),
        .rdr_valid            (rdr_walk_valid),
        .rdr_warp             (wk_rdr_warp),
        .rdr_target           (wk_rdr_target),
        .pn_valid             (pn_valid),
        .pn_warp              (pn_warp),
        .pn_pc                (pn_pc),
        .pn_cause             (pn_cause)
    );

    // =========================================================================
    // The two remaining GPRF-writing execution units (§4.5/§4.6/§4.7)
    // =========================================================================
    // Both pull off the same broadcast dispatch face the ALU and the divide
    // unit read inside `issue_cluster` (§4.5's self-select), and both freeze on
    // the registered stall, each off its own replica — which is also what each
    // unit's face select is keyed on. Their `fx_*` faces fill the arbiter's two
    // remaining fixed-client slices.
    // The wide units' skid-select slices of the bank, or the collapsed flop
    // replicated when the bank is one bit.
    logic [dispatch_pkg::WB_SKID_REPL-1:0] mul_stall_skid;
    logic [dispatch_pkg::WB_SKID_REPL-1:0] sfu_stall_skid;
    generate
    if (STALL_REPL == 1) begin : g_skid_one
        assign mul_stall_skid = {dispatch_pkg::WB_SKID_REPL{wb_stall_q[0]}};
        assign sfu_stall_skid = {dispatch_pkg::WB_SKID_REPL{wb_stall_q[0]}};
    end else begin : g_skid_bank
        assign mul_stall_skid = wb_stall_q[WB_STALL_MUL_SKID +: dispatch_pkg::WB_SKID_REPL];
        assign sfu_stall_skid = wb_stall_q[WB_STALL_SFU_SKID +: dispatch_pkg::WB_SKID_REPL];
    end
    endgenerate


    multiply_unit u_mul (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_valid_q),
        .dp_bundle_q (dp_bundle_q),
        .dp_rs1_q    (dp_op_a_q),
        .dp_rs2_q    (dp_op_b_q),
        .fx_valid    (mul_fx_valid),
        .fx_warp     (mul_fx_warp),
        .fx_dest     (mul_fx_dest),
        .fx_mask     (mul_fx_mask),
        .fx_data     (mul_fx_data),
        .wb_stall_q      (wb_stall_q[stall_idx(WB_STALL_MUL)]),
        .wb_stall_skid_q (mul_stall_skid)
    );

    sfu_unit u_sfu (
        .clk         (clk),
        .rst_n       (rst_n),
        .dp_valid_q  (dp_valid_q),
        .dp_bundle_q (dp_bundle_q),
        .dp_rs1_q    (dp_op_a_q),
        .dp_rs2_q    (dp_op_b_q),
        .tl_wen      (tl_wen),
        .tl_addr     (tl_addr),
        .tl_data     (tl_data),
        .fx_valid    (sfu_fx_valid),
        .fx_warp     (sfu_fx_warp),
        .fx_dest     (sfu_fx_dest),
        .fx_mask     (sfu_fx_mask),
        .fx_data     (sfu_fx_data),
        .wb_stall_q      (wb_stall_q[stall_idx(WB_STALL_SFU)]),
        .wb_stall_skid_q (sfu_stall_skid)
    );

endmodule
