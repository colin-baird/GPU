// frontend_cluster — the SM's whole front end composed as one node:
// `fetch_unit` + `instr_mem` + `decode_cluster`, plus ONE registered stage of
// its own at the boundary. Given a preloaded image and a launch pulse it turns
// §4.1's instruction BRAM into the two-deep decoded head face §4.3's scheduler
// consumes, with nothing upstream of it.
//
// Sim mirror: `FetchStage` + `DecodeStage` + the per-warp `InstructionBuffer`s,
// with `InstructionMemory` behind them.
//
// THE FACES, and why the node exists:
//
//   LAUNCH IN (REGISTERED forward, §6.2 step 4). `lch_valid` / `lch_pc` /
//   `lch_warps` — the one piece of the host interface the front end
//   implements, because `fetch_unit` owns the PC file and cannot be exercised
//   without it. `all_inactive` goes back out for the §6.5 `STATUS.DONE` the
//   control plane will publish.
//
//   IMAGE LOAD IN (REGISTERED forward, §4.1). `im_we` / `im_waddr` /
//   `im_wdata` is `instr_mem`'s second port, "idle during execution" — the
//   §6.7 DMA engine's eventual face, sequential word writes from address 0,
//   driven by the harness today. Accepted unconditionally; there is no
//   backpressure and nothing to refuse.
//
//   HEAD FACE OUT (REGISTERED forward, §4.2/§4.3) + `hd_pop` back
//   (COMBINATIONAL backward). `decode_cluster`'s outputs unchanged, pin-for-pin
//   `issue_cluster`'s head inputs including the warp-major flattening, so the
//   two clusters compose by name with no adaptation. This is the join the
//   whole node exists to make available. `hd*_pend_q` rides with the entries.
//
//   SCOREBOARD SOURCE IN (REGISTERED forward, §8). `pending_q`, the `cmt_*`
//   clear and the once-delayed `set_prev_*_q` set — `issue_cluster` exports,
//   consumed by the instruction buffers alone, and the reason the head face
//   can carry a §8 answer instead of the issue stage indexing a plane.
//
//   REDIRECT IN (COMBINATIONAL backward, §4.2) / SHADOW CLEAR OUT
//   (REGISTERED, §4.3) — see THE TRANSIENT BOUNDARY REGISTER below.
//
//   RETIREMENT IN (REGISTERED forward, §6.5). `deact_*` is `opcol`'s pulse; it
//   crosses the same boundary register as the redirect.
//
// ---------------------------------------------------------------------
// THE TRANSIENT BOUNDARY REGISTER
//
// The redirect (`rdr_*`, the ALU's EX3 transient) and the retirement pulse
// (`deact_*`) are registered ONCE here, as one-hots, before anything in the
// front end reads them:
//
//     rdr_valid_q / rdr_oh_q / rdr_tgt_q   the redirect, one cycle late
//     deact_oh_q                           the retirement, one cycle late
//
// Every consumer downstream — the PC write, the doomed word, the buffer
// flush, the pending drop, the residency clear — reads a flop. The price is
// stated plainly: the front end applies a redirect ONE CYCLE AFTER the ALU
// asserts it, and the fetch stage's pick is committed a further cycle ahead of
// that, so the redirected (or retiring) warp may be fetched once more from its
// stale PC while the registered transient stands. Every such word is doomed at
// its arrival (fetch_unit's header), so none is ever enrolled; the cost is one
// fetch slot, and only when that warp wins the pick in that cycle.
// `rdz_clear` acquires the same registered timing — the scheduler sees the
// branch shadow clear one cycle later than the resolve, which is
// conservative: it keeps the warp out of issue for one extra cycle and
// nothing else. The timing model registers the redirect and the retirement
// at the same boundary (`FetchStage`'s `redirect_q_` / `deact_q_`) and applies
// them a cycle after the resolve, with the same two-cycle doom window; the
// register is here so that no combinational redirect cone reaches the
// instruction image's address.
//
// The register is the ONLY one this node adds, and it is the only registered
// slot on the ALU's redirect path: a producer that registered its own
// redirect before this node would put two cycles on every mispredict. The
// ONE deliberate exception is `reconv_stack`'s deep-drain redirect (the
// walk's), which leaves that unit from a registered slot of its own —
// two cycles on a path already priced per popped entry, taken so the walk
// never reads the ALU's same-cycle transient.
//
// THE INTERNAL FETCH→DECODE FACE IS EXPORTED, AND IT IS NOT A CLUSTER EDGE.
// `fd_valid_q` / `fd_warp_q` / `fd_pc_q` / `fd_instr_q` and the `busy_q`
// stall going back are wired member-to-member inside this node; they leave it
// only so a testbench can watch the boundary the whole unit ladder is built
// around. `fd_instr_q` is `instr_mem`'s `rdata_q` — the RAM's read register IS
// the fetch→decode register for the word, so the instruction is never stored
// twice. The `arr_*` verdict (the arrival rank's taken bit and next PC, one
// cycle behind the word) and the two skip pulses are exported on the same
// footing: observability, no consumer.
//
// THE WIRES BETWEEN THE HALVES. The fetch scan's eligibility is a registered
// precompute of spec §4.2's gate (fetch_unit's header) maintained from the
// decode side's COMMITTED state — the buffer's `occ_q`, and decode's
// `dq_oh_q` / `pend_oh_q` (the warps its rank and its pending slot hold, each
// all-zero when empty) — plus the scheduler's `hd_pop`, which reaches fetch
// as the same bare wire the buffers take. Going the other way, `fd_live` (the
// fetch register's valid with the doomed and squashed words masked) is what
// gates decode's rank load, so a dead word never enters decode.
//
// THE BUFFER DEPTH IS SHARED STRUCTURALLY. `IB_DEPTH` is forwarded to BOTH
// `fetch_unit` and `decode_cluster` from one parameter, and the `occ_q` wire
// between them is declared from that same parameter. The §4.2 eligibility gate
// indexes a bit of the buffer's own occupancy vector, so the two depths
// agreeing is a correctness requirement, not a convention — this is what makes
// it impossible to override one without the other.
module frontend_cluster #(
    parameter int unsigned NUM_WARPS  = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W     = issue_pkg::WARP_W,
    // §4.2's parameterizable per-warp buffer depth (default 3).
    parameter int unsigned IB_DEPTH   = 3,
    // §4.1's instruction-image size in RV32 words (default 8192 = 32 KB).
    parameter int unsigned IMEM_WORDS = 8192
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // ---- kernel launch in (REGISTERED forward, §6.2 step 4) ---------------
    input  logic                                       lch_valid,
    input  logic [31:0]                                lch_pc,
    input  logic [NUM_WARPS-1:0]                       lch_warps,

    // ---- program load in (REGISTERED forward, §4.1) -----------------------
    input  logic                                       im_we,
    input  logic [$clog2(IMEM_WORDS)-1:0]              im_waddr,
    input  logic [31:0]                                im_wdata,

    // ---- scoreboard pending source in (REGISTERED forward, §8) ------------
    // `decode_cluster`'s pass-through to `instr_buffer`: the committed
    // pending plane, the arbiter's committed-writeback clear, and the issue
    // stage's set face delayed one cycle — the three ports the buffer
    // maintains its per-entry pending bits from (`instr_buffer`'s header).
    // All three are `issue_cluster` exports, so this group and the head face
    // cross the same cluster boundary in opposite directions.
    input  logic [NUM_WARPS-1:0][issue_pkg::NUM_REGS-1:0] pending_q,
    input  logic                                       cmt_valid_q,
    input  logic [WARP_W-1:0]                          cmt_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               cmt_dest_q,
    input  logic                                       set_prev_valid_q,
    input  logic [WARP_W-1:0]                          set_prev_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               set_prev_reg_q,

    // ---- two-deep head face out (REGISTERED forward, §4.2/§4.3) -----------
    // `issue_cluster`'s head inputs, flattened warp-major: warp w occupies
    // bits [w*issue_pkg::IB_ENTRY_W +: issue_pkg::IB_ENTRY_W].
    output logic [NUM_WARPS-1:0]                       hd0_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    output logic [NUM_WARPS-1:0]                       hd1_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 pending bits riding beside each head entry, pin-for-pin
    // `issue_cluster`'s inputs.
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd0_pend_q,
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd1_pend_q,
    // Committed per-warp buffer fullness (REGISTERED forward): consumed
    // INTERNALLY by decode's backpressure; exported for observability.
    output logic [NUM_WARPS-1:0]                       ib_full_q,

    // ---- backward control in (COMBINATIONAL backward) ---------------------
    // `hd_pop` reaches the buffers as a bare wire. `rdr_*` is registered at
    // this boundary (header) before anything reads it.
    input  logic [NUM_WARPS-1:0]                       hd_pop,
    input  logic                                       rdr_valid,
    input  logic [WARP_W-1:0]                          rdr_warp,
    input  logic [31:0]                                rdr_target,

    // ---- branch-shadow clear out (REGISTERED, §4.3) -----------------------
    // The redirected warp's one-hot, standing the cycle after the redirect
    // was asserted: the registered form of the fetch stage's redirect apply.
    output logic [NUM_WARPS-1:0]                       rdz_clear,

    // ---- ECALL retirement in (REGISTERED forward, §6.5) -------------------
    // Registered once more at this boundary (header).
    input  logic                                       deact_valid_q,
    input  logic [WARP_W-1:0]                          deact_warp_q,

    // ---- residency out (§6.2/§6.5/§6.6) -----------------------------------
    output logic [NUM_WARPS-1:0]                       active_q,
    output logic                                       all_inactive,

    // ---- internal fetch->decode face out (observability, header) ----------
    output logic                                       fd_valid_q,
    output logic [WARP_W-1:0]                          fd_warp_q,
    output logic [31:0]                                fd_pc_q,
    output logic [31:0]                                fd_instr_q,
    output logic                                       busy_q,
    output logic                                       arr_taken,
    output logic [31:0]                                arr_next_pc,
    output logic                                       skip_backpressure,
    output logic                                       skip_all_full
);

    localparam logic [NUM_WARPS-1:0] WARP_BIT = {{(NUM_WARPS-1){1'b0}}, 1'b1};

    // =========================================================================
    // The transient boundary register (header)
    // =========================================================================

    logic [NUM_WARPS-1:0] rdr_oh_d;
    logic [NUM_WARPS-1:0] deact_oh_d;

    assign rdr_oh_d   = rdr_valid     ? (WARP_BIT << rdr_warp)     : {NUM_WARPS{1'b0}};
    assign deact_oh_d = deact_valid_q ? (WARP_BIT << deact_warp_q) : {NUM_WARPS{1'b0}};

    logic                 rdr_valid_q;
    logic [NUM_WARPS-1:0] rdr_oh_q;
    logic [31:0]          rdr_tgt_q;
    logic [NUM_WARPS-1:0] deact_oh_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rdr_valid_q <= 1'b0;
            rdr_oh_q    <= '0;
            deact_oh_q  <= '0;
        end else begin
            rdr_valid_q <= rdr_valid;
            rdr_oh_q    <= rdr_oh_d;
            deact_oh_q  <= deact_oh_d;
        end
    end

    // no-reset: rdr_tgt_q is consumed only while rdr_valid_q / rdr_oh_q
    // (reset) stand — the PC write is qualified by them.
    always_ff @(posedge clk) begin
        rdr_tgt_q <= rdr_target;
    end

    // =========================================================================
    // The members
    // =========================================================================

    // ---- fetch -> instruction memory read port (internal) -----------------
    logic                          im_ren;
    logic [$clog2(IMEM_WORDS)-1:0] im_raddr;

    // ---- the wires between the halves (header) ----------------------------
    // Declared from the SAME IB_DEPTH both members are given.
    logic [NUM_WARPS-1:0][IB_DEPTH-1:0] ib_occ_q;
    logic [NUM_WARPS-1:0]               dq_oh_q;
    logic [NUM_WARPS-1:0]               pend_oh_q;
    logic [NUM_WARPS-1:0]               fd_oh_q;
    logic                               fd_live;

    fetch_unit #(
        .NUM_WARPS         (NUM_WARPS),
        .WARP_W            (WARP_W),
        .IB_DEPTH          (IB_DEPTH),
        .IMEM_WORDS        (IMEM_WORDS)
    ) u_fetch (
        .clk               (clk),
        .rst_n             (rst_n),
        .lch_valid         (lch_valid),
        .lch_pc            (lch_pc),
        .lch_warps         (lch_warps),
        .deact_oh_q        (deact_oh_q),
        .rdr_valid_q       (rdr_valid_q),
        .rdr_oh_q          (rdr_oh_q),
        .rdr_tgt_q         (rdr_tgt_q),
        .rdz_clear         (rdz_clear),        // = rdr_oh_q
        .busy_q            (busy_q),
        .dq_oh_q           (dq_oh_q),
        .pend_oh_q         (pend_oh_q),
        .occ_q             (ib_occ_q),
        .hd_pop            (hd_pop),
        .fd_valid_q        (fd_valid_q),
        .fd_oh_q           (fd_oh_q),
        .fd_warp_q         (fd_warp_q),
        .fd_pc_q           (fd_pc_q),
        .fd_live           (fd_live),
        .im_ren            (im_ren),
        .im_raddr          (im_raddr),
        .im_rdata_q        (fd_instr_q),
        .active_q          (active_q),
        .all_inactive      (all_inactive),
        .skip_backpressure (skip_backpressure),
        .skip_all_full     (skip_all_full),
        .arr_taken         (arr_taken),
        .arr_next_pc       (arr_next_pc)
    );

    // The image. Its read register is the fetch→decode register for the
    // instruction word, which is why `rdata_q` lands directly on the cluster's
    // `fd_instr_q` and on decode's input with nothing between them.
    instr_mem #(
        .WORDS   (IMEM_WORDS)
    ) u_imem (
        .clk     (clk),
        .we      (im_we),
        .waddr   (im_waddr),
        .wdata   (im_wdata),
        .ren     (im_ren),
        .raddr   (im_raddr),
        .rdata_q (fd_instr_q)
    );

    decode_cluster #(
        .NUM_WARPS   (NUM_WARPS),
        .WARP_W      (WARP_W),
        .IB_DEPTH    (IB_DEPTH)
    ) u_decode (
        .clk         (clk),
        .rst_n       (rst_n),
        .fd_valid_q  (fd_valid_q),
        .fd_live     (fd_live),
        .fd_oh_q     (fd_oh_q),
        .fd_warp_q   (fd_warp_q),
        .fd_pc_q     (fd_pc_q),
        .fd_instr_q  (fd_instr_q),
        .pending_q   (pending_q),
        .cmt_valid_q (cmt_valid_q),
        .cmt_warp_q  (cmt_warp_q),
        .cmt_dest_q  (cmt_dest_q),
        .set_prev_valid_q (set_prev_valid_q),
        .set_prev_warp_q  (set_prev_warp_q),
        .set_prev_reg_q   (set_prev_reg_q),
        .busy_q      (busy_q),
        .hd0_valid_q (hd0_valid_q),
        .hd0_entry_q (hd0_entry_q),
        .hd1_valid_q (hd1_valid_q),
        .hd1_entry_q (hd1_entry_q),
        .hd0_pend_q  (hd0_pend_q),
        .hd1_pend_q  (hd1_pend_q),
        .ib_full_q   (ib_full_q),
        .ib_occ_q    (ib_occ_q),
        .dq_oh_q     (dq_oh_q),
        .pend_oh_q   (pend_oh_q),
        .hd_pop      (hd_pop),
        .rdr_oh_q    (rdr_oh_q)
    );

endmodule
