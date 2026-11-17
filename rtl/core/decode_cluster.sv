// decode_cluster: the §4.2 decode stage composed with the per-warp instruction buffers it feeds,
// `decode_unit` + `instr_buffer`, wires only; every flop belongs to one of the two members.
// Spec: §4.2 (frontend, decode backpressure, redirect), §4.3 (head face), §8 (pending bits).
// Sim mirror: `DecodeStage` with the `InstructionBuffer` each `WarpState` owns.
//
// Port groups:
//   fd_* in         REGISTERED forward: the fetch register, the SM's instruction-stream entry.
//                   `fd_live` is COMBINATIONAL, the producer's doom mask. The producer holds the
//                   word on `fd_instr_q` while `busy_q` stands.
//   busy_q out      REGISTERED backward: decode backpressure.
//   ib_full_q out   REGISTERED backward: committed per-warp buffer fullness.
//   ib_occ_q, dq_oh_q, pend_oh_q out  REGISTERED, bare flops: what the §4.2 fetch scan counts
//                   (buffer valids, and the warp each decode staging slot holds or zero).
//   hd0_* / hd1_* out  REGISTERED forward: `instr_buffer`'s head face, pin-for-pin
//                   `issue_cluster`'s head inputs, flattened warp-major, with the §8 bits.
//   pending_q, cmt_*, set_prev_* in  REGISTERED forward from `issue_cluster` (§8): `pending_q`
//                   reaches only `instr_buffer`'s pre-read; the two narrow ports reach both.
//   hd_pop in       COMBINATIONAL: the §4.3 pop, applied at the edge it is presented.
//   rdr_oh_q in     REGISTERED: the §4.2 redirect, one-hot-or-zero.
//
// IB_DEPTH >= 2 (§4.2: the head face is two deep).
//
// Invariants:
//   1. No combinational loop between the members; the push and pre-read faces end at flops.
//   2. `rdr_oh_q` reaches the buffer flush and both staging slots as one wire, all in one cycle.
module decode_cluster #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,
    // Spec §4.2's parameterizable per-warp buffer depth (default 3).
    parameter int unsigned IB_DEPTH  = 3
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // ---- fetch->decode register in (REGISTERED forward, §4.2) -------------
    // `fd_live` (COMBINATIONAL) is the doom mask; a word it clears never enters the decode rank.
    input  logic                                       fd_valid_q,
    input  logic                                       fd_live,
    input  logic [NUM_WARPS-1:0]                       fd_oh_q,
    input  logic [WARP_W-1:0]                          fd_warp_q,
    input  logic [31:0]                                fd_pc_q,
    input  logic [31:0]                                fd_instr_q,

    // ---- scoreboard pending source in (REGISTERED forward, §8) ------------
    // The committed pending plane (read only by the §8 pre-read rank), the committed-writeback
    // clear, and the issue set face delayed one cycle.
    input  logic [NUM_WARPS-1:0][issue_pkg::NUM_REGS-1:0] pending_q,
    input  logic                                       cmt_valid_q,
    input  logic [WARP_W-1:0]                          cmt_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               cmt_dest_q,
    input  logic                                       set_prev_valid_q,
    input  logic [WARP_W-1:0]                          set_prev_warp_q,
    input  logic [issue_pkg::DEST_W-1:0]               set_prev_reg_q,

    // ---- decode backpressure out (REGISTERED backward, §4.2) --------------
    output logic                                       busy_q,

    // ---- two-deep head face out (REGISTERED forward, §4.2/§4.3) -----------
    // `issue_cluster`'s head inputs, flattened warp-major: warp w occupies
    // bits [w*issue_pkg::IB_ENTRY_W +: issue_pkg::IB_ENTRY_W].
    output logic [NUM_WARPS-1:0]                       hd0_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    output logic [NUM_WARPS-1:0]                       hd1_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,
    // The §8 pending bits riding beside each head entry, flattened warp-major
    // like the entry vectors and pin-for-pin `issue_cluster`'s inputs.
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd0_pend_q,
    output logic [NUM_WARPS*issue_pkg::IB_PEND_W-1:0]  hd1_pend_q,

    // ---- buffer occupancy out (REGISTERED backward, §4.2) -----------------
    // Committed per-warp fullness, decode's own backpressure test.
    output logic [NUM_WARPS-1:0]                       ib_full_q,

    // ---- fetch-scan state out (REGISTERED forward, §4.2) ------------------
    // `ib_occ_q`: the buffer's committed per-warp valids, slot 0 = head; `ib_full_q` is slot
    // IB_DEPTH-1. `dq_oh_q` / `pend_oh_q`: the warp decode's rank and pending slot hold,
    // all-zero when the slot is empty.
    output logic [NUM_WARPS-1:0][IB_DEPTH-1:0]         ib_occ_q,
    output logic [NUM_WARPS-1:0]                       dq_oh_q,
    output logic [NUM_WARPS-1:0]                       pend_oh_q,

    // ---- backward control in ----------------------------------------------
    input  logic [NUM_WARPS-1:0]                       hd_pop,
    input  logic [NUM_WARPS-1:0]                       rdr_oh_q
);

    // ---- decode <-> buffer: the push face and the §8 pre-read --------------
    logic [NUM_WARPS-1:0]                  push_oh;
    issue_pkg::ib_entry_t                  push_entry;
    logic [issue_pkg::IB_PEND_W-1:0]       push_pend_bits;

    logic                                  fd_take;
    logic [1:0]                            pre_rs1_h_q;
    logic [1:0]                            pre_rs2_h_q;
    logic [1:0]                            pre_rd_h_q;

    decode_unit #(
        .NUM_WARPS        (NUM_WARPS),
        .WARP_W           (WARP_W)
    ) u_decode (
        .clk              (clk),
        .rst_n            (rst_n),
        .fd_valid_q       (fd_valid_q),
        .fd_live          (fd_live),
        .fd_oh_q          (fd_oh_q),
        .fd_warp_q        (fd_warp_q),
        .fd_pc_q          (fd_pc_q),
        .fd_instr_q       (fd_instr_q),
        .fd_take          (fd_take),
        .pre_rs1_h_q      (pre_rs1_h_q),
        .pre_rs2_h_q      (pre_rs2_h_q),
        .pre_rd_h_q       (pre_rd_h_q),
        .cmt_valid_q      (cmt_valid_q),
        .cmt_warp_q       (cmt_warp_q),
        .cmt_dest_q       (cmt_dest_q),
        .set_prev_valid_q (set_prev_valid_q),
        .set_prev_warp_q  (set_prev_warp_q),
        .set_prev_reg_q   (set_prev_reg_q),
        .push_oh          (push_oh),
        .push_entry       (push_entry),
        .push_pend_bits   (push_pend_bits),
        .busy_q           (busy_q),
        .dq_oh_q          (dq_oh_q),
        .pend_oh_q        (pend_oh_q),
        .full_q           (ib_full_q),
        .rdr_oh_q         (rdr_oh_q)
    );

    instr_buffer #(
        .NUM_WARPS        (NUM_WARPS),
        .WARP_W           (WARP_W),
        .DEPTH            (IB_DEPTH)
    ) u_instr_buffer (
        .clk              (clk),
        .rst_n            (rst_n),
        .push_oh          (push_oh),
        .push_entry       (push_entry),
        .push_pend_bits   (push_pend_bits),
        .pending_q        (pending_q),
        .cmt_valid_q      (cmt_valid_q),
        .cmt_warp_q       (cmt_warp_q),
        .cmt_dest_q       (cmt_dest_q),
        .set_prev_valid_q (set_prev_valid_q),
        .set_prev_warp_q  (set_prev_warp_q),
        .set_prev_reg_q   (set_prev_reg_q),
        // The raw register fields of the word on the fetch register, low four bits only; decode
        // applies the top bit against the two halves the rank returns.
        .pre_take         (fd_take),
        .pre_warp         (fd_warp_q),
        .pre_rs1_ix       (fd_instr_q[18:15]),
        .pre_rs2_ix       (fd_instr_q[23:20]),
        .pre_rd_ix        (fd_instr_q[10:7]),
        .pre_rs1_h_q      (pre_rs1_h_q),
        .pre_rs2_h_q      (pre_rs2_h_q),
        .pre_rd_h_q       (pre_rd_h_q),
        .hd0_valid_q      (hd0_valid_q),
        .hd0_entry_q      (hd0_entry_q),
        .hd1_valid_q      (hd1_valid_q),
        .hd1_entry_q      (hd1_entry_q),
        .hd0_pend_q       (hd0_pend_q),
        .hd1_pend_q       (hd1_pend_q),
        .full_q           (ib_full_q),
        .occ_q            (ib_occ_q),
        .hd_pop           (hd_pop),
        .flush_oh         (rdr_oh_q)
    );

endmodule
