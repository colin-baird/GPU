// rv_pkg: the instruction-word encoding fetch_unit and decode_unit share: opcodes, B- and
// J-format immediates, BRANCH funct3 legality.
//
// Spec: §2.1 (RV32IM), §2.2-§2.7 (custom-0 to custom-3).
// Sim: sim/include/gpu_sim/isa.h.
//
// UNUSEDPARAM waiver: fetch_unit reads two opcodes.
/* verilator lint_off UNUSEDPARAM */
package rv_pkg;

    localparam logic [6:0] OPC_LUI     = 7'b0110111;
    localparam logic [6:0] OPC_AUIPC   = 7'b0010111;
    localparam logic [6:0] OPC_JAL     = 7'b1101111;
    localparam logic [6:0] OPC_JALR    = 7'b1100111;
    localparam logic [6:0] OPC_BRANCH  = 7'b1100011;
    localparam logic [6:0] OPC_LOAD    = 7'b0000011;
    localparam logic [6:0] OPC_STORE   = 7'b0100011;
    localparam logic [6:0] OPC_OP_IMM  = 7'b0010011;
    localparam logic [6:0] OPC_OP      = 7'b0110011;
    localparam logic [6:0] OPC_FENCE   = 7'b0001111;
    localparam logic [6:0] OPC_SYSTEM  = 7'b1110011;
    localparam logic [6:0] OPC_TENSOR  = 7'b0001011;   // custom-0 (§2.2, §2.6)
    localparam logic [6:0] OPC_SFU     = 7'b0101011;   // custom-1 (§2.3)
    localparam logic [6:0] OPC_SHLD    = 7'b1011011;   // custom-2 (§2.4-§2.7)
    localparam logic [6:0] OPC_SHST    = 7'b1111011;   // custom-3 (§2.4)

    // Sign-extended, byte-scaled, from bits [31:7].
    // UNUSEDSIGNAL waiver: each reads part of `word`.
    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic [31:0] imm_b(input logic [31:7] word);
        imm_b = {{19{word[31]}}, word[31], word[7], word[30:25], word[11:8], 1'b0};
    endfunction
    function automatic logic [31:0] imm_j(input logic [31:7] word);
        imm_j = {{11{word[31]}}, word[31], word[19:12], word[20], word[30:21], 1'b0};
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    // BRANCH reserves funct3 0x2 and 0x3.
    function automatic logic br_f3_ok(input logic [2:0] f3);
        br_f3_ok = (f3 != 3'h2) && (f3 != 3'h3);
    endfunction

endpackage
/* verilator lint_on UNUSEDPARAM */
