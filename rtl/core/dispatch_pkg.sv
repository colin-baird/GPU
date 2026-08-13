// dispatch_pkg — the issue→dispatch spine's shared constants (spec §4.3–§4.5,
// §4.7, §7). The peer of smem_pkg/tensor_pkg for the GPRF / operand-collect /
// writeback units: the decoded dispatch bundle every execution unit's accept
// face speaks, the GPRF geometry, and the writeback arbiter's client widths.
//
// GEOMETRY RESTATEMENT RULE. WARP_W / DEST_W / LANES / WORD_W also exist in
// smem_pkg and tensor_pkg. They are restated rather than referenced because
// the package layer must be a forest, not a graph (rtl_coding_standard.md
// § Packages: the yosys default frontend rejects package→package references).
// All copies are the spec values; the merge point is the future tree-wide
// root package.
//
// ---------------------------------------------------------------------
// The decoded dispatch bundle (spec §4.4/§4.5)
//
// One dispatch_bundle_t is the SIDEBAND of one issued instruction — everything
// the operand collector forwards unchanged to the target unit's accept face.
// The two 1,024-bit operand vectors travel BESIDE it (they are the GPRF's
// read-data ports, spec §7), never inside it. Correspondence with the sim's
// DispatchInput (timing/operand_collector.h) and the IssueOutput it latches:
//     warp        <- IssueOutput::warp_id
//     pc          <- IssueOutput::pc
//     unit        <- decoded.target_unit
//     op          <- the unit-local operation select (see below)
//     has_rd      <- decoded.has_rd
//     rd          <- decoded.rd
//     rs1 / rs2   <- decoded.rs1 / decoded.rs2 — the two resolved GPRF read
//                    addresses. TMMA's rd-field-as-source is a DECODE-side
//                    field mux (spec §4.4): rs2 already carries the rd-field
//                    register for TMMA, so the operand collector has no TMMA
//                    special case and no third read port exists.
//     imm         <- decoded.imm (sign-extended; TMEM row immediates ride the
//                    low 12 bits zero-extended per §2.2)
//     active_mask <- trace.active_mask (§2.6; non-zero at issue)
//
// THE `op` FIELD is the unit-local operation select: the target unit is named
// by `unit`, and `op` carries that unit's own sub-operation encoding (ALU
// function + branch condition/prediction, MUL/DIV variant, memory op + size,
// SFU function id, tensor op form). Its per-unit encodings are fixed at each
// unit's bring-up — the field exists now, at a width sized to hold the
// largest per-unit need enumerable from the ISA (§2.1–§2.7), so the bundle's
// physical shape is what the spine's fits price and later unit bring-ups are
// field audits, not reshapes.
//
// ---------------------------------------------------------------------
// GPRF geometry (spec §7)
//
// 32 banks, one per thread lane; bank address = {warp, register_index}, so
// warp selection is RAM ADDRESSING, never a mux. Each bank is one
// prim_ram_sdp 256×32 (NUM_WARPS × NUM_REGS deep) per read-port replica —
// 2R+1W via replication, 2 M10K per lane, 64 total. Lane N of every warp
// maps to bank N in both directions (read and writeback), so the spine is
// crossbar-free: the P11 32-lane×32-bank permutation hazard structurally
// cannot arise.
//
// UNUSEDPARAM waiver: this package serves several tops, each using a subset
// of its constants (smem_pkg precedent).
/* verilator lint_off UNUSEDPARAM */
package dispatch_pkg;

    // ---- warp/lane geometry (spec §3; == smem_pkg's copies) ----------------
    localparam int LANES     = 32;              // WARP_SIZE
    localparam int WORD_W    = 32;
    localparam int NUM_WARPS = 8;               // MAX_WARPS (spec §3)
    localparam int WARP_W    = 3;               // $clog2(NUM_WARPS)
    localparam int DEST_W    = 5;               // RV32 architectural reg id
    localparam int NUM_REGS  = 32;              // per-thread registers (§7)

    // ---- GPRF geometry (spec §7) -------------------------------------------
    // Bank address = {warp, reg}: warp in the high bits, register index low.
    localparam int GPRF_DEPTH  = NUM_WARPS * NUM_REGS;   // 256
    localparam int GPRF_ADDR_W = WARP_W + DEST_W;        // 8
    // One warp-wide operand vector: lane i at [i*WORD_W +: WORD_W].
    localparam int OPERAND_W   = LANES * WORD_W;         // 1024

    // ---- execution units (spec §4.5/§4.6) ----------------------------------
    // Mirrors the sim's ExecUnit enum order (gpu_sim/types.h) so trace-record
    // unit tokens, sim lockstep references, and this encoding agree by value.
    typedef enum logic [2:0] {
        UNIT_ALU      = 3'd0,
        UNIT_MULTIPLY = 3'd1,
        UNIT_DIVIDE   = 3'd2,
        UNIT_LDST     = 3'd3,
        UNIT_SFU      = 3'd4,
        UNIT_SYSTEM   = 3'd5,
        UNIT_TENSOR   = 3'd6,
        UNIT_COPY     = 3'd7
    } exec_unit_e;

    // Unit-local operation select (header note). Sized for the largest
    // per-unit need enumerable from the ISA today: ALU function (4) + branch
    // condition (3) + prediction (1) + control-op class (2) = 10.
    localparam int OP_W = 10;

    // ---- the decoded dispatch bundle (spec §4.4/§4.5) ----------------------
    typedef struct packed {
        logic [WARP_W-1:0] warp;
        logic [31:0]       pc;
        exec_unit_e        unit;
        logic [OP_W-1:0]   op;
        logic              has_rd;
        logic [DEST_W-1:0] rd;
        logic [DEST_W-1:0] rs1;
        logic [DEST_W-1:0] rs2;
        logic [31:0]       imm;
        logic [LANES-1:0]  active_mask;
    } dispatch_bundle_t;

    // Width of dispatch_bundle_t, written as the field sum so it is usable in
    // a parameter position on every frontend (smem_pkg precedent).
    localparam int BUNDLE_W = WARP_W + 32 + 3 + OP_W + 1 + DEST_W + DEST_W
                            + DEST_W + 32 + LANES;   // 128

    // ---- writeback arbiter client faces (spec §4.7) ------------------------
    // Fixed-latency single-entry-buffer clients (§4.7): ALU, MULTIPLY, SFU.
    // The divide completion FIFO and the two LDST-typed sources (gather file,
    // SMEM unit) have their own dedicated faces on the arbiter.
    localparam int NUM_FIXED = 3;
    localparam int FIXED_ALU = 0;
    localparam int FIXED_MUL = 1;
    localparam int FIXED_SFU = 2;

endpackage
/* verilator lint_on UNUSEDPARAM */
