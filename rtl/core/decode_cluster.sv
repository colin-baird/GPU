// decode_cluster — the §4.2 decode stage composed with the per-warp
// instruction buffers it feeds: `decode_unit` + `instr_buffer`, wires only.
// Sim mirror: `DecodeStage` together with the `InstructionBuffer` each
// `WarpState` owns. Wholly combinational as a node — every flop in it belongs
// to one of the two members.
//
// THE THREE FACES, and why the node exists:
//
//   FETCH REGISTER IN (REGISTERED forward, §4.2). `fd_valid_q` / `fd_warp_q` /
//   `fd_pc_q` / `fd_instr_q` plus the `busy_q` stall going back. This is the
//   SM's instruction-stream entry point: everything downstream of it consumes
//   decoded entries, so any producer that can present one 32-bit word per
//   cycle with a warp tag and a PC — the fetch stage and the instruction BRAM,
//   or a bring-up stimulus generator standing in for them — drives the machine
//   from here with nothing else wired. `busy_q` is the only obligation on that
//   producer: while it is set, the word on `fd_instr_q` must be HELD, since
//   decode does not consume one that cycle. Facing that producer the other
//   way are the two committed-state exports its own eligibility scan reads —
//   `pend_oh_q`, the warp decode's held entry is owed to (one-hot), and
//   `ib_occ_q`, the per-warp buffer valids — because a producer choosing
//   which warp to fetch next has to count the words already on their way to
//   a warp against the room that warp's buffer has left.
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
//   exports, all consumed by `instr_buffer` alone. `ib_full_q` is the same buffer's committed
//   per-warp fullness and `ib_occ_q` the whole valid array it is the top bit
//   of, both exported because the §4.2 fetch scan reads buffer occupancy to
//   pick its next warp.
//
//   BACKWARD CONTROL IN (COMBINATIONAL backward). `hd_pop` is the §4.3
//   scheduler's pop pulse, applied at the same edge it is presented.
//   `rdr_valid` / `rdr_warp` is the branch redirect the ALU resolves at EX3.
//
// THE REDIRECT PATH IS PURELY COMBINATIONAL, and that is a contract, not an
// implementation detail: `rdr_*` reaches `instr_buffer`'s flush port and
// `decode_unit`'s pending-drop compare as bare wires, so the buffer flush and
// the pending drop both land in the cycle the redirect is asserted (§4.2
// "Branch handling" point 3). A registered slot anywhere on this path would
// enroll one more wrong-path instruction than the timing model does.
module decode_cluster #(
    parameter int unsigned NUM_WARPS = issue_pkg::NUM_WARPS,
    parameter int unsigned WARP_W    = issue_pkg::WARP_W,
    // Spec §4.2's parameterizable per-warp buffer depth (default 3).
    parameter int unsigned IB_DEPTH  = 3
) (
    input  logic                                       clk,
    input  logic                                       rst_n,

    // ---- fetch->decode register in (REGISTERED forward, §4.2) -------------
    // The instruction-stream entry point (header).
    input  logic                                       fd_valid_q,
    input  logic [WARP_W-1:0]                          fd_warp_q,
    input  logic [31:0]                                fd_pc_q,
    input  logic [31:0]                                fd_instr_q,

    // ---- scoreboard pending source in (REGISTERED forward, §8) ------------
    // `instr_buffer`'s three maintenance ports, passed straight through: the
    // committed pending plane, the arbiter's committed-writeback clear, and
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

    // ---- decode backpressure out (REGISTERED forward, §4.2) ---------------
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
    // Committed per-warp fullness, for the fetch stage's eligibility scan.
    output logic [NUM_WARPS-1:0]                       ib_full_q,

    // ---- fetch-scan state out (REGISTERED forward, §4.2) ------------------
    // The rest of what the §4.2 eligibility scan reads. `ib_occ_q` is the
    // buffer's committed per-warp valid array, slot 0 = head, of which
    // `ib_full_q` is bit IB_DEPTH-1 — the scan indexes a lower slot for each
    // instruction already in flight toward that warp (`instr_buffer`'s
    // header). `pend_oh_q` names one of those in-flight instructions: the
    // warp decode's held entry is owed to, as a one-hot so the scan reads a
    // bit per warp, qualified by `busy_q` above.
    output logic [NUM_WARPS-1:0][IB_DEPTH-1:0]         ib_occ_q,
    output logic [NUM_WARPS-1:0]                       pend_oh_q,

    // ---- backward control in (COMBINATIONAL backward) ---------------------
    input  logic [NUM_WARPS-1:0]                       hd_pop,
    input  logic                                       rdr_valid,
    input  logic [WARP_W-1:0]                          rdr_warp
);

    // ---- decode -> buffer push face (internal) ----------------------------
    logic                 push_valid;
    logic [WARP_W-1:0]    push_warp;
    issue_pkg::ib_entry_t push_entry;

    decode_unit #(
        .NUM_WARPS   (NUM_WARPS),
        .WARP_W      (WARP_W)
    ) u_decode (
        .clk         (clk),
        .rst_n       (rst_n),
        .fd_valid_q  (fd_valid_q),
        .fd_warp_q   (fd_warp_q),
        .fd_pc_q     (fd_pc_q),
        .fd_instr_q  (fd_instr_q),
        .push_valid  (push_valid),
        .push_warp   (push_warp),
        .push_entry  (push_entry),
        .busy_q      (busy_q),
        .pend_oh_q   (pend_oh_q),
        .full_q      (ib_full_q),
        .rdr_valid   (rdr_valid),
        .rdr_warp    (rdr_warp)
    );

    instr_buffer #(
        .NUM_WARPS   (NUM_WARPS),
        .WARP_W      (WARP_W),
        .DEPTH       (IB_DEPTH)
    ) u_instr_buffer (
        .clk         (clk),
        .rst_n       (rst_n),
        .push_valid  (push_valid),
        .push_warp   (push_warp),
        .push_entry  (push_entry),
        .pending_q   (pending_q),
        .cmt_valid_q (cmt_valid_q),
        .cmt_warp_q  (cmt_warp_q),
        .cmt_dest_q  (cmt_dest_q),
        .set_prev_valid_q (set_prev_valid_q),
        .set_prev_warp_q  (set_prev_warp_q),
        .set_prev_reg_q   (set_prev_reg_q),
        .hd0_valid_q (hd0_valid_q),
        .hd0_entry_q (hd0_entry_q),
        .hd1_valid_q (hd1_valid_q),
        .hd1_entry_q (hd1_entry_q),
        .hd0_pend_q  (hd0_pend_q),
        .hd1_pend_q  (hd1_pend_q),
        .full_q      (ib_full_q),
        .occ_q       (ib_occ_q),
        .hd_pop      (hd_pop),
        .flush_valid (rdr_valid),
        .flush_warp  (rdr_warp)
    );

endmodule
