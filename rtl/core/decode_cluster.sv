// decode_cluster — the §4.2 decode stage composed with the per-warp
// instruction buffers it feeds: `decode_unit` + `instr_buffer`, wires only.
// Sim mirror: `DecodeStage` together with the `InstructionBuffer` each
// `WarpState` owns. Wholly combinational as a node — every flop in it belongs
// to one of the two members.
//
// THE FACES, and why the node exists:
//
//   FETCH REGISTER IN (REGISTERED forward, §4.2). `fd_valid_q` / `fd_warp_q` /
//   `fd_oh_q` / `fd_pc_q` / `fd_instr_q`, with `fd_live` — the producer's own
//   doom mask, one combinational level off `fd_valid_q` — riding beside them,
//   and `busy_q` going back. This is the SM's instruction-stream entry point:
//   everything downstream of it consumes decoded entries, so any producer
//   that can present one 32-bit word per cycle with a warp tag and a PC — the
//   fetch stage and the instruction BRAM, or a bring-up stimulus generator
//   standing in for them — drives the machine from here with nothing else
//   wired. `busy_q` is the only obligation on that producer: while it is set,
//   the word on `fd_instr_q` must be HELD, since decode does not consume one
//   that cycle.
//
//   Facing that producer the other way are the three NEXT-STATE exports its
//   own eligibility scan reads — `dq_oh_d` and `pend_oh_d`, the warps
//   decode's two staging slots will hold on the following cycle, and
//   `ib_occ_d`, the per-warp buffer valids the following cycle will present.
//   All three describe cycle N+1 because a scan that computes eligibility at
//   N for N+1 has to count the words already on their way to a warp against
//   the room that warp's buffer will have left. `ib_full_q` beside them is
//   COMMITTED state, because it answers a different question: decode's own
//   §4.2 backpressure test, which reads start-of-cycle fullness.
//
//   HEAD FACE OUT (REGISTERED forward, §4.2/§4.3). `hd0_*` / `hd1_*` are
//   `instr_buffer`'s outputs unchanged, pin-for-pin `issue_cluster`'s head
//   inputs including the warp-major flattening, so the two clusters compose by
//   name with no adaptation. `hd*_pend_q` rides with them: the §8 pending bit
//   of each entry's three register fields, which the buffer maintains from the
//   scoreboard ports arriving on this node's other issue-facing group.
//
//   SCOREBOARD SOURCE IN (REGISTERED forward, §8). `pending_q`, the `cmt_*`
//   clear and the once-delayed `set_prev_*_q` set, all `issue_cluster`
//   exports. `pending_q` reaches `instr_buffer` alone, where the §8 pre-read
//   rank performs the machine's one indexed read of the plane; the two narrow
//   ports reach BOTH members, because the buffer maintains the bits of the
//   entries it holds and decode maintains the bits of the entries still in
//   its own two staging slots.
//
//   BACKWARD CONTROL IN. `hd_pop` is the §4.3 scheduler's pop pulse, applied
//   at the same edge it is presented (COMBINATIONAL). `rdr_oh_q` is the §4.2
//   branch redirect as a REGISTERED one-hot-or-zero.
//
// THE TWO INTERNAL LOOPS BETWEEN THE MEMBERS, neither of them combinational
// through both units:
//
//   THE PUSH FACE, decode -> buffer: `push_valid` / `push_warp` /
//   `push_entry` and `push_pend_bits`, the last being the §8 triple of the
//   entry being pushed. Decode forms it because only decode knows which of
//   its staging slots is pushing and what the form made of the word's
//   register fields; the buffer supplies the raw plane read a cycle earlier.
//
//   THE §8 PRE-READ, buffer -> decode: `fd_take` enables the buffer's
//   pre-read rank on the cycle a word enters decode's rank, and the rank
//   hands back six registered bits — two halves of the register file per raw
//   field. Both directions cross a registered boundary, so the pair is a
//   pipeline, not a loop.
//
// THE REDIRECT PATH IS ONE REGISTERED VECTOR, and that is a contract, not an
// implementation detail: `rdr_oh_q` reaches `instr_buffer`'s flush port and
// `decode_unit`'s two staging slots as the same bare wire, so the buffer
// flush and both staged drops land in the cycle the vector stands. A second
// registered slot anywhere on this path would enroll one more wrong-path
// instruction than the front end's own boundary register already does.
module decode_cluster #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,
    // Spec §4.2's parameterizable per-warp buffer depth (default 3).
    parameter int unsigned IB_DEPTH  = 3
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // ---- fetch->decode register in (REGISTERED forward, §4.2) -------------
    // The instruction-stream entry point (header). `fd_live` is the doom
    // mask: a word it clears never enters the decode rank.
    input  logic                                       fd_valid_q,
    input  logic                                       fd_live,
    input  logic [NUM_WARPS-1:0]                       fd_oh_q,
    input  logic [WARP_W-1:0]                          fd_warp_q,
    input  logic [31:0]                                fd_pc_q,
    input  logic [31:0]                                fd_instr_q,

    // ---- scoreboard pending source in (REGISTERED forward, §8) ------------
    // The buffer's maintenance ports: the committed pending plane (read only
    // by the §8 pre-read rank), the arbiter's committed-writeback clear, and
    // the issue stage's set face delayed one cycle. Their producers all sit
    // on the issue side, so this cluster's head face and this group flow in
    // opposite directions across the same boundary — that is the point: the
    // §4.3 RAW/WAW read moves to where the entry lives.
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

    // ---- buffer occupancy out (REGISTERED forward, §4.2) ------------------
    // Committed per-warp fullness — decode's own backpressure test, read
    // start-of-cycle.
    output logic [NUM_WARPS-1:0]                       ib_full_q,

    // ---- fetch-scan state out (COMBINATIONAL next-state, §4.2) ------------
    // What the §4.2 eligibility scan reads, all of it describing the NEXT
    // cycle (header). `ib_occ_d` is the buffer's next-state per-warp valid
    // array, slot 0 = head — the scan indexes a lower slot for each
    // instruction already in flight toward that warp (`instr_buffer`'s
    // header). `dq_oh_d` and `pend_oh_d` name those in-flight instructions:
    // the warps decode's rank and pending slot will hold next cycle, as
    // one-hots so the scan reads a bit per warp, all-zero when the slot will
    // be empty and therefore needing no valid companion.
    output logic [NUM_WARPS-1:0][IB_DEPTH-1:0]         ib_occ_d,
    output logic [NUM_WARPS-1:0]                       dq_oh_d,
    output logic [NUM_WARPS-1:0]                       pend_oh_d,

    // ---- backward control in ----------------------------------------------
    input  logic [NUM_WARPS-1:0]                       hd_pop,
    input  logic [NUM_WARPS-1:0]                       rdr_oh_q
);

    // ---- decode <-> buffer, the two internal faces (header) ---------------
    logic                                  push_valid;
    logic [WARP_W-1:0]                     push_warp;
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
        .push_valid       (push_valid),
        .push_warp        (push_warp),
        .push_entry       (push_entry),
        .push_pend_bits   (push_pend_bits),
        .busy_q           (busy_q),
        .dq_oh_d          (dq_oh_d),
        .pend_oh_d        (pend_oh_d),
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
        .push_valid       (push_valid),
        .push_warp        (push_warp),
        .push_entry       (push_entry),
        .push_pend_bits   (push_pend_bits),
        .pending_q        (pending_q),
        .cmt_valid_q      (cmt_valid_q),
        .cmt_warp_q       (cmt_warp_q),
        .cmt_dest_q       (cmt_dest_q),
        .set_prev_valid_q (set_prev_valid_q),
        .set_prev_warp_q  (set_prev_warp_q),
        .set_prev_reg_q   (set_prev_reg_q),
        // The pre-read rank reads the RAW register fields of the word
        // standing on the fetch register — instruction bits with no decode
        // applied, because the form is a cycle away (`decode_unit`'s header)
        // — and only their low four bits, the top bit of each being decode's
        // to apply against the two halves this rank returns.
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
        .occ_d            (ib_occ_d),
        .hd_pop           (hd_pop),
        .flush_oh         (rdr_oh_q)
    );

endmodule
