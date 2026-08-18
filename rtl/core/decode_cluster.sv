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
//   decode does not consume one that cycle.
//
//   HEAD FACE OUT (REGISTERED forward, §4.2/§4.3). `hd0_*` / `hd1_*` are
//   `instr_buffer`'s outputs unchanged, pin-for-pin `issue_cluster`'s head
//   inputs including the warp-major flattening, so the two clusters compose by
//   name with no adaptation. `ib_full_q` is the same buffer's committed
//   per-warp fullness, exported because the §4.2 fetch scan reads buffer
//   occupancy to pick its next warp.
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

    // ---- decode backpressure out (REGISTERED forward, §4.2) ---------------
    output logic                                       busy_q,

    // ---- two-deep head face out (REGISTERED forward, §4.2/§4.3) -----------
    // `issue_cluster`'s head inputs, flattened warp-major: warp w occupies
    // bits [w*issue_pkg::IB_ENTRY_W +: issue_pkg::IB_ENTRY_W].
    output logic [NUM_WARPS-1:0]                       hd0_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd0_entry_q,
    output logic [NUM_WARPS-1:0]                       hd1_valid_q,
    output logic [NUM_WARPS*issue_pkg::IB_ENTRY_W-1:0] hd1_entry_q,

    // ---- buffer occupancy out (REGISTERED forward, §4.2) ------------------
    // Committed per-warp fullness, for the fetch stage's eligibility scan.
    output logic [NUM_WARPS-1:0]                       ib_full_q,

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
        .NUM_WARPS  (NUM_WARPS),
        .WARP_W     (WARP_W)
    ) u_decode (
        .clk        (clk),
        .rst_n      (rst_n),
        .fd_valid_q (fd_valid_q),
        .fd_warp_q  (fd_warp_q),
        .fd_pc_q    (fd_pc_q),
        .fd_instr_q (fd_instr_q),
        .push_valid (push_valid),
        .push_warp  (push_warp),
        .push_entry (push_entry),
        .busy_q     (busy_q),
        .full_q     (ib_full_q),
        .rdr_valid  (rdr_valid),
        .rdr_warp   (rdr_warp)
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
        .hd0_valid_q (hd0_valid_q),
        .hd0_entry_q (hd0_entry_q),
        .hd1_valid_q (hd1_valid_q),
        .hd1_entry_q (hd1_entry_q),
        .full_q      (ib_full_q),
        .hd_pop      (hd_pop),
        .flush_valid (rdr_valid),
        .flush_warp  (rdr_warp)
    );

endmodule
