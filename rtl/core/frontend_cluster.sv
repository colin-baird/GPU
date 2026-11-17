// frontend_cluster — the SM's front end as one node: `fetch_unit` + `instr_mem` +
// `decode_cluster`, plus one registered boundary stage for the redirect and retirement.
//
// Spec: §4.1, §4.2, §4.3, §6.2, §6.5, §8.
// Sim mirror: `FetchStage` + `DecodeStage` + the per-warp `InstructionBuffer`s, with
// `InstructionMemory` behind them.
//
// Ports:
//   lch_*            REGISTERED forward in (§6.2 step 4): launch, to fetch_unit's PC file.
//   im_we/waddr/wdata REGISTERED forward in (§4.1): image load, accepted unconditionally.
//   pending_q, cmt_*, set_prev_*
//                    REGISTERED forward in (§8): issue_cluster's scoreboard exports, consumed
//                    only by the instruction buffers.
//   hd*_q            REGISTERED forward out (§4.2/§4.3): pin-for-pin issue_cluster's head
//                    inputs, warp-major, so the two clusters compose by name.
//   hd_pop           COMBINATIONAL backward in: reaches the buffers and fetch as a bare wire.
//   rdr_*            COMBINATIONAL backward in (§4.2): registered here before any use.
//   deact_*          REGISTERED forward in (§6.5): opcol's retirement, registered here too.
//   rdz_clear        REGISTERED out (§4.3): branch-shadow clear, one cycle after the redirect.
//   active_q, all_inactive, fd_*, busy_q, arr_*, skip_*, ib_full_q
//                    observability out; the fetch→decode face is internal to this node.
//
// The boundary register applies a redirect or retirement one cycle after its producer asserts
// it, so no combinational redirect cone reaches the image address. The sim registers both at
// the same boundary (`FetchStage`'s `redirect_q_` / `deact_q_`). It is the only registered
// slot on the ALU's redirect path; `reconv_stack`'s walk redirect leaves its own registered
// slot (sm_outer_cluster's redirect merge).
//
// Invariants:
//   1. fetch_unit and decode_cluster take the same IB_DEPTH, and `ib_occ_q` is declared from
//      it: fetch's eligibility gate indexes the buffer's occupancy bits.
//   2. `fd_instr_q` is `instr_mem`'s `rdata_q`; the word is stored once.
//   3. Decode loads its rank only on `fd_live`, so a doomed word never enters decode.
module frontend_cluster #(
    parameter int unsigned NUM_WARPS  = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W     = issue_pkg::WARP_W,
    // §4.2's per-warp buffer depth, shared by fetch_unit and decode_cluster (invariant 1).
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
    // Passed through `decode_cluster` to `instr_buffer`: the committed pending plane, the
    // committed-writeback clear and the issue stage's set face delayed one cycle.
    input  logic [NUM_WARPS-1:0][issue_pkg::NUM_REGS-1:0] pending_q,
    input  logic                                       cmt_valid_q,
    input  logic [WARP_W-1:0]                          cmt_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               cmt_dest_q,
    input  logic                                       set_prev_valid_q,
    input  logic [WARP_W-1:0]                          set_prev_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               set_prev_reg_q,

    // ---- two-deep head face out (REGISTERED forward, §4.2/§4.3) -----------
    // Flattened warp-major: warp w occupies bits [w*issue_pkg::IB_ENTRY_W +: IB_ENTRY_W].
    output logic [NUM_WARPS-1:0]                       hd0_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    output logic [NUM_WARPS-1:0]                       hd1_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 pending bits of each head entry's register fields.
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd0_pend_q,
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd1_pend_q,
    // Committed per-warp buffer fullness; consumed by decode's backpressure, exported for
    // observability.
    output logic [NUM_WARPS-1:0]                       ib_full_q,

    // ---- backward control in (COMBINATIONAL backward) ---------------------
    // `rdr_*` is the merged redirect channel, registered here before anything reads it.
    input  logic [NUM_WARPS-1:0]                       hd_pop,
    input  logic                                       rdr_valid,
    input  logic [WARP_W-1:0]                          rdr_warp,
    input  logic [31:0]                                rdr_target,

    // ---- branch-shadow clear out (REGISTERED, §4.3) -----------------------
    // The redirected warp's one-hot, standing the cycle after the redirect was asserted.
    output logic [NUM_WARPS-1:0]                       rdz_clear,

    // ---- ECALL retirement in (REGISTERED forward, §6.5) -------------------
    // `opcol`'s retirement pulse, registered once more here.
    input  logic                                       deact_valid_q,
    input  logic [WARP_W-1:0]                          deact_warp_q,

    // ---- residency out (§6.2/§6.5/§6.6) -----------------------------------
    output logic [NUM_WARPS-1:0]                       active_q,
    output logic                                       all_inactive,

    // ---- internal fetch->decode face out (observability only) --------------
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
    // Transient boundary register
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

    // ---- fetch <-> decode wires ---------------------------------------------
    // `ib_occ_q` is declared from the IB_DEPTH both members take (invariant 1).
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

    // The image; its read register is the fetch→decode register for the word (invariant 2).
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
