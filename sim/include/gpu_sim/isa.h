#pragma once

#include <cstdint>

namespace gpu_sim {
namespace isa {

// RV32I base opcodes
static constexpr uint32_t OP_LUI      = 0b0110111;
static constexpr uint32_t OP_AUIPC    = 0b0010111;
static constexpr uint32_t OP_JAL      = 0b1101111;
static constexpr uint32_t OP_JALR     = 0b1100111;
static constexpr uint32_t OP_BRANCH   = 0b1100011;
static constexpr uint32_t OP_LOAD     = 0b0000011;
static constexpr uint32_t OP_STORE    = 0b0100011;
static constexpr uint32_t OP_ALU_I    = 0b0010011;
static constexpr uint32_t OP_ALU_R    = 0b0110011;
static constexpr uint32_t OP_FENCE    = 0b0001111;
static constexpr uint32_t OP_SYSTEM   = 0b1110011;

// Custom opcodes
static constexpr uint32_t OP_TENSOR   = 0b0001011;  // custom-0 (weight-stationary tensor core)
static constexpr uint32_t OP_TLOOKUP  = 0b0101011;  // custom-1
static constexpr uint32_t OP_SHLD     = 0b1011011;  // custom-2 (SHLD: shared-memory load)
static constexpr uint32_t OP_SHST     = 0b1111011;  // custom-3 (SHST: shared-memory store)

// custom-0 (OP_TENSOR) funct3 (spec sec 2.2, 2.2.1, 2.6). Every form is I-type except
// SETRPC (B-type); funct3 0x7 decodes as INVALID.
// TMMA.LO/HI: rs1 = activation SMEM byte base; the rd field is read as the weight SMEM byte
// base, not written (spec sec 4.4); imm12 = TMEM row. LO writes output columns 0-15, HI 16-31.
static constexpr uint32_t FUNCT3_TMMA_LO = 0x0;
static constexpr uint32_t FUNCT3_TMMA_HI = 0x1;
// TMEMRD rd, imm12: rd of lane c <- tmem[imm12][c]; executes on the ALU.
static constexpr uint32_t FUNCT3_TMEMRD  = 0x2;
// TMEMZ imm12: zero TMEM row imm12; rides the tensor orchestrator FIFO.
static constexpr uint32_t FUNCT3_TMEMZ   = 0x3;
// TWAIT imm12: hold the warp while its outstanding-tensor count exceeds the unsigned
// imm12 (0 = full drain). Consumed at issue, never dispatched.
static constexpr uint32_t FUNCT3_TWAIT   = 0x4;
// SETRPC (B-type, rs1 = rs2 = x0): arm the reconvergence PC at pc + B-imm (spec sec 2.6).
// JOIN (rd = rs1 = x0, imm = 0): pop the divergence stack (spec sec 2.6).
static constexpr uint32_t FUNCT3_SETRPC  = 0x5;
static constexpr uint32_t FUNCT3_JOIN    = 0x6;

// custom-1 (OP_TLOOKUP) funct3 (spec sec 2.3). Both forms route to ExecUnit::SFU; funct3
// 0x2-0x7 decode as INVALID. TLOOKUP_RAW: rd <- table[rs1 + imm12], counted as SFU
// function 0. SFU: rd <- f(rs1) for function ID imm12[3:0], one of 16 host-loaded
// descriptors; nonzero imm12[11:4] decodes as INVALID.
static constexpr uint32_t FUNCT3_TLOOKUP_RAW = 0x0;
static constexpr uint32_t FUNCT3_SFU         = 0x1;

// custom-2 (OP_SHLD) / custom-3 (OP_SHST) 32-bit shared-memory word access (spec sec 2.4):
// SHLD is I-type (rd <- smem[rs1 + imm_i]), SHST S-type (smem[rs1 + imm_s] <- rs2), on a
// byte address whose low two bits are masked. SHW is the only custom-3 form: every other
// custom-3 funct3 decodes as INVALID. All eight custom-2 funct3 values are allocated.
static constexpr uint32_t FUNCT3_SHW = 0x2;

// TMEMLD rs1, imm12 (custom-2, spec sec 2.2.1): tmem[imm12][c] <- smem_word(rs1 + 4*c), one
// 32-word burst. imm12 is the TMEM row only, never added to the address. Routes to
// ExecUnit::TENSOR and rides the tensor orchestrator FIFO.
static constexpr uint32_t FUNCT3_TMEMLD = 0x3;

// BARRIER (custom-2, spec sec 2.5): all-warp synchronization. No operands and no
// architectural effect; an issue-stage gate only.
static constexpr uint32_t FUNCT3_BARRIER = 0x0;

// TMEMBASE imm12 (custom-2, spec sec 2.2): set the warp's TMEM base; later TMEM rows
// resolve to (base + row_imm) & 0xFFF. Consumed at issue with no scan-time gate and no park.
static constexpr uint32_t FUNCT3_TMEMBASE = 0x1;

// Copy-engine ops (custom-2, spec sec 2.7); warp-uniform, operands from lane 0.
//   CPASYNC rs1, rs2 (S-type, imm12 = 0): enqueue a copy from global base rs1 to SMEM base
//     rs2 with the warp's current shape. Routes to ExecUnit::COPY.
//   CPSHAPE rs1, rs2 (S-type, imm12 = 0): set the warp's shape: row stride S = rs1 bytes,
//     rs2 = the COPY_SHAPE_* packed word. Runs on the ALU with no writeback.
//   CPWAIT imm12: hold the warp while its outstanding-copy count exceeds the unsigned imm12.
static constexpr uint32_t FUNCT3_CPASYNC = 0x4;
static constexpr uint32_t FUNCT3_CPSHAPE = 0x5;
static constexpr uint32_t FUNCT3_CPWAIT  = 0x6;

// GBARRIER (custom-2, rd = rs1 = x0, imm = 0): barrier across every SM of a launch (spec
// sec 4.9.1). Warp-uniform, no architectural effect, issue-consumed on ExecUnit::SYSTEM.
static constexpr uint32_t FUNCT3_GBARRIER = 0x7;

// CPSHAPE packed-shape word layout (the rs2 operand): bits [15:0] row_bytes L,
// bits [27:16] rows R, bits [31:28] mode. Mirrored kernel-side by
// GPU_CP_SHAPE_PACK in kernel_cc/include/gpu.h.
static constexpr uint32_t COPY_SHAPE_ROW_BYTES_SHIFT = 0;
static constexpr uint32_t COPY_SHAPE_ROW_BYTES_MASK  = 0xFFFFu;
static constexpr uint32_t COPY_SHAPE_ROWS_SHIFT      = 16;
static constexpr uint32_t COPY_SHAPE_ROWS_MASK       = 0xFFFu;
static constexpr uint32_t COPY_SHAPE_MODE_SHIFT      = 28;
static constexpr uint32_t COPY_SHAPE_MODE_MASK       = 0xFu;

// The {R, L, mode} triple a CPSHAPE rs2 word carries. The stride S is CPSHAPE's rs1
// operand, not part of this word.
struct CopyShapeFields {
    uint32_t rows = 0;
    uint32_t row_bytes = 0;
    uint32_t mode = 0;
};

// Pack / unpack the CPSHAPE rs2 word: the simulator's one statement of the layout, used by
// the functional model, CopyEngine and the tests. GPU_CP_SHAPE_PACK (kernel_cc/include/gpu.h)
// restates it for the device and must agree by hand; the packed literals in
// tests/synthetic/copy_engine_smoke/copy_engine_smoke_kernel.S and the descriptor tests in
// test_copy_functional.cpp catch a divergence.
inline uint32_t pack_copy_shape(uint32_t rows, uint32_t row_bytes,
                                uint32_t mode) {
    return ((mode & COPY_SHAPE_MODE_MASK) << COPY_SHAPE_MODE_SHIFT) |
           ((rows & COPY_SHAPE_ROWS_MASK) << COPY_SHAPE_ROWS_SHIFT) |
           ((row_bytes & COPY_SHAPE_ROW_BYTES_MASK) << COPY_SHAPE_ROW_BYTES_SHIFT);
}

inline CopyShapeFields unpack_copy_shape(uint32_t packed) {
    CopyShapeFields fields;
    fields.rows = (packed >> COPY_SHAPE_ROWS_SHIFT) & COPY_SHAPE_ROWS_MASK;
    fields.row_bytes =
        (packed >> COPY_SHAPE_ROW_BYTES_SHIFT) & COPY_SHAPE_ROW_BYTES_MASK;
    fields.mode = (packed >> COPY_SHAPE_MODE_SHIFT) & COPY_SHAPE_MODE_MASK;
    return fields;
}

// Copy destination modes (spec sec 2.7.2). LINEAR packs the rows contiguously; TILE
// scatters them into the swizzled grouped tile layout of copy_tile_dest_addr(). Every other
// mode is reserved and panics PANIC_COPY_DESC at the consuming CPASYNC.
static constexpr uint32_t COPY_MODE_LINEAR = 0x0;
static constexpr uint32_t COPY_MODE_TILE   = 0x1;

// funct7 values
static constexpr uint32_t FUNCT7_BASE  = 0x00;
static constexpr uint32_t FUNCT7_ALT   = 0x20;  // SUB, SRA
static constexpr uint32_t FUNCT7_MULDIV = 0x01; // M-extension

// funct3 values for ALU
static constexpr uint32_t FUNCT3_ADD_SUB = 0x0;
static constexpr uint32_t FUNCT3_SLL     = 0x1;
static constexpr uint32_t FUNCT3_SLT     = 0x2;
static constexpr uint32_t FUNCT3_SLTU    = 0x3;
static constexpr uint32_t FUNCT3_XOR     = 0x4;
static constexpr uint32_t FUNCT3_SRL_SRA = 0x5;
static constexpr uint32_t FUNCT3_OR      = 0x6;
static constexpr uint32_t FUNCT3_AND     = 0x7;

// funct3 values for M-extension
static constexpr uint32_t FUNCT3_MUL    = 0x0;
static constexpr uint32_t FUNCT3_MULH   = 0x1;
static constexpr uint32_t FUNCT3_MULHSU = 0x2;
static constexpr uint32_t FUNCT3_MULHU  = 0x3;
static constexpr uint32_t FUNCT3_DIV    = 0x4;
static constexpr uint32_t FUNCT3_DIVU   = 0x5;
static constexpr uint32_t FUNCT3_REM    = 0x6;
static constexpr uint32_t FUNCT3_REMU   = 0x7;

// funct3 values for loads
static constexpr uint32_t FUNCT3_LB  = 0x0;
static constexpr uint32_t FUNCT3_LH  = 0x1;
static constexpr uint32_t FUNCT3_LW  = 0x2;
static constexpr uint32_t FUNCT3_LBU = 0x4;
static constexpr uint32_t FUNCT3_LHU = 0x5;

// funct3 values for stores
static constexpr uint32_t FUNCT3_SB = 0x0;
static constexpr uint32_t FUNCT3_SH = 0x1;
static constexpr uint32_t FUNCT3_SW = 0x2;

// funct3 values for branches
static constexpr uint32_t FUNCT3_BEQ  = 0x0;
static constexpr uint32_t FUNCT3_BNE  = 0x1;
static constexpr uint32_t FUNCT3_BLT  = 0x4;
static constexpr uint32_t FUNCT3_BGE  = 0x5;
static constexpr uint32_t FUNCT3_BLTU = 0x6;
static constexpr uint32_t FUNCT3_BGEU = 0x7;

// System funct3
static constexpr uint32_t FUNCT3_ECALL_EBREAK = 0x0;
static constexpr uint32_t FUNCT3_CSRRW  = 0x1;
static constexpr uint32_t FUNCT3_CSRRS  = 0x2;
static constexpr uint32_t FUNCT3_CSRRC  = 0x3;

// Hardware-defined panic cause codes (spec sec 4.8.3) latched by the functional model via
// latch_panic(); 0x3-0x6 are the divergence asserts (spec sec 2.6). EBREAK instead carries a
// software cause from r31.
static constexpr uint32_t PANIC_ILLEGAL_INSTR      = 0x2;
static constexpr uint32_t PANIC_PARTIAL_MASK_OP    = 0x3;  // uniform-only op under partial mask
static constexpr uint32_t PANIC_NONUNIFORM_JUMP    = 0x4;  // JALR targets differ by active lane
static constexpr uint32_t PANIC_DIV_STACK_OVERFLOW = 0x5;  // divergent branch past depth
static constexpr uint32_t PANIC_DIVERGENT_NO_RPC   = 0x6;  // divergent branch with no armed SETRPC
static constexpr uint32_t PANIC_MEM_OOB            = 0x7;  // data load/store address out of bounds
static constexpr uint32_t PANIC_FETCH_OOB          = 0x8;  // runaway PC: fetch out of bounds
static constexpr uint32_t PANIC_MISALIGNED         = 0x9;  // misaligned data or control-flow target
// TMMA/TMEMLD SMEM operand base not aligned to a bank row of shared_mem_banks*4 bytes
// (spec sec 4.6.1).
static constexpr uint32_t PANIC_TENSOR_OPERAND_ALIGN = 0xA;
// CPASYNC descriptor the copy engine cannot express (spec sec 2.7.2), checked at issue before
// any byte moves: R < 1; L < 4 or L % 4 != 0; S, G or LINEAR D not 4-byte aligned; TILE
// L % 16 != 0 or D % 256 != 0; a reserved mode; a row spanning more than
// copy_engine_max_inflight lines.
static constexpr uint32_t PANIC_COPY_DESC = 0xB;

// Intra-tile XOR row swizzle for TMMA operand tiles (spec sec 2.2): logical row r of the
// 16x16 INT8 tile at `base` lives at 16-byte chunk (r & 8) | ((r & 7) ^ T), T = (base >> 8) & 7.
// The tile stays a contiguous 256 B; the 8 tiles of one staging pass (T = 0..7) spread one
// matrix row across all 8 bank quads. For a 256-B-aligned base this equals
// addr ^= (addr >> 4) & 0x70 (gpu_tile_swz in kernel_cc/include/gpu.h).
inline uint32_t tensor_tile_row_addr(uint32_t base, uint32_t row) {
    const uint32_t t = (base >> 8) & 7u;
    return base + (((row & 8u) | ((row & 7u) ^ t)) << 4);
}

// Destination byte address of source element (row, col) of a TILE-mode copy (spec sec 2.7.2):
// the row-major grouped address (each band of 16 rows fills row_bytes/16 tile slots of 256 B)
// under the intra-tile swizzle, which is tensor_tile_row_addr() for the 256-B-aligned base
// PANIC_COPY_DESC enforces. Shared by the functional model and the tests;
// copy_engine_smoke_bench checks it against its own restatement of the spec closed form.
inline uint32_t copy_tile_dest_addr(uint32_t dest_base, uint32_t row_bytes,
                                    uint32_t row, uint32_t col) {
    const uint32_t d = dest_base + (row >> 4) * (row_bytes / 16u) * 256u +
                       (col >> 4) * 256u + ((row & 15u) << 4) + (col & 15u);
    return d ^ ((d >> 4) & 0x70u);
}

// Aligned cache lines one copy-descriptor row spans (spec sec 4.6.2):
// ceil((row_src mod line_size + row_bytes) / line_size), and 0 for zero-length inputs.
// CopyEngine's row walker and the functional model's CPASYNC legality check (spec sec 2.7.2)
// both use it, so they cost a row identically.
inline uint32_t copy_row_lines(uint32_t row_src, uint32_t row_bytes,
                               uint32_t line_size_bytes) {
    if (line_size_bytes == 0 || row_bytes == 0) return 0;
    const uint32_t offset = row_src % line_size_bytes;
    return (offset + row_bytes + line_size_bytes - 1u) / line_size_bytes;
}

// CSR addresses for GPU thread identity
static constexpr uint16_t CSR_WARP_ID   = 0xC00;
static constexpr uint16_t CSR_LANE_ID   = 0xC01;
static constexpr uint16_t CSR_NUM_WARPS = 0xC02;
static constexpr uint16_t CSR_SM_ID     = 0xC03;
static constexpr uint16_t CSR_NUM_SMS   = 0xC04;

// Instruction field extraction helpers
inline uint32_t opcode(uint32_t instr)  { return instr & 0x7F; }
inline uint32_t rd(uint32_t instr)      { return (instr >> 7) & 0x1F; }
inline uint32_t funct3(uint32_t instr)  { return (instr >> 12) & 0x7; }
inline uint32_t rs1(uint32_t instr)     { return (instr >> 15) & 0x1F; }
inline uint32_t rs2(uint32_t instr)     { return (instr >> 20) & 0x1F; }
inline uint32_t funct7(uint32_t instr)  { return (instr >> 25) & 0x7F; }

// Immediate extraction (sign-extended)
inline int32_t imm_i(uint32_t instr) {
    return static_cast<int32_t>(instr) >> 20;
}

inline int32_t imm_s(uint32_t instr) {
    int32_t imm = ((instr >> 25) << 5) | ((instr >> 7) & 0x1F);
    // Sign extend from bit 11
    if (imm & 0x800) imm |= 0xFFFFF000;
    return imm;
}

inline int32_t imm_b(uint32_t instr) {
    int32_t imm = 0;
    imm |= ((instr >> 31) & 1) << 12;
    imm |= ((instr >> 7) & 1) << 11;
    imm |= ((instr >> 25) & 0x3F) << 5;
    imm |= ((instr >> 8) & 0xF) << 1;
    // Sign extend from bit 12
    if (imm & 0x1000) imm |= 0xFFFFE000;
    return imm;
}

inline int32_t imm_u(uint32_t instr) {
    return static_cast<int32_t>(instr & 0xFFFFF000);
}

inline int32_t imm_j(uint32_t instr) {
    int32_t imm = 0;
    imm |= ((instr >> 31) & 1) << 20;
    imm |= ((instr >> 12) & 0xFF) << 12;
    imm |= ((instr >> 20) & 1) << 11;
    imm |= ((instr >> 21) & 0x3FF) << 1;
    // Sign extend from bit 20
    if (imm & 0x100000) imm |= 0xFFE00000;
    return imm;
}

} // namespace isa
} // namespace gpu_sim
