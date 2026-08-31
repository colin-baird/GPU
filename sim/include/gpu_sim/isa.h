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

// custom-0 (OP_TENSOR) funct3 variants (spec sec 2.2 / 2.2.1). All five are
// I-type. funct3 values 0x5-0x7 are reserved and decode as INVALID.
// TMMA.LO/HI: rs1 = activation SMEM byte base (a_base); the rd FIELD (not a
// GPRF write) is read as the weight SMEM byte base (b_base) via decode's
// rd-field-source mux (spec sec 4.4); imm12 is the TMEM base row. LO writes
// output columns 0-15, HI writes columns 16-31.
static constexpr uint32_t FUNCT3_TMMA_LO = 0x0;
static constexpr uint32_t FUNCT3_TMMA_HI = 0x1;
// TMEMRD rd, imm12: gpr_lane_c[rd] <- tmem[imm12][c] for c in 0..31 (real GPRF
// write, executes on ALU).
static constexpr uint32_t FUNCT3_TMEMRD  = 0x2;
// TMEMZ imm12: tmem[imm12][c] <- 0 for c in 0..31 (full-row overwrite, rides
// the tensor orchestrator FIFO).
static constexpr uint32_t FUNCT3_TMEMZ   = 0x3;
// TWAIT imm12: issuing warp stalls while its outstanding-tensor counter is >
// imm12, and issues once it is <= imm12. imm12 is an unsigned 12-bit wait
// threshold (wait_group(N)); imm12 == 0 is the full-drain case. Consumed at
// issue like BARRIER, never dispatched.
static constexpr uint32_t FUNCT3_TWAIT   = 0x4;
// SETRPC/JOIN: warp-divergence reconvergence control (spec sec 2.6). These are
// control-flow, not tensor ops, but occupy the free custom-0 funct3 slots
// (0x5/0x6) because the decoder pattern and B-immediate extraction already
// exist here. SETRPC is B-type (rs1=rs2=x0, B-imm = signed byte offset to the
// reconvergence PC); JOIN is I-type (rd=rs1=x0, imm=0, no operands). funct3 0x7
// remains reserved/illegal.
static constexpr uint32_t FUNCT3_SETRPC  = 0x5;
static constexpr uint32_t FUNCT3_JOIN    = 0x6;

// custom-1 (OP_TLOOKUP) funct3 variants (spec sec 2.3). funct3 = 0x0 is the raw
// table read (legacy TLOOKUP: rd <- table[rs1 + imm12], function ID 0 for the
// SFU per-function stats).
// funct3 = 0x1 is the unified PWL SFU: SFU rd, rs1, imm12 with imm12[3:0] the
// function ID selecting one of 16 host-loaded descriptors; imm12[11:4] must be
// zero (nonzero decodes as INVALID). Both route to ExecUnit::SFU. funct3
// 0x2-0x7 are reserved and decode as INVALID.
static constexpr uint32_t FUNCT3_TLOOKUP_RAW = 0x0;
static constexpr uint32_t FUNCT3_SFU         = 0x1;

// custom-2 (OP_SHLD) / custom-3 (OP_SHST) funct3. The 32-bit word width
// (FUNCT3_SHW = 0x2) is the shared-memory access; other funct3 values decode as
// INVALID and are reserved for future sub-word access widths. SHLD is an I-type
// encoding (imm_i, rs1 -> rd); SHST is an S-type encoding (imm_s, rs1, rs2).
// Effective address is a byte address (rs1 + imm), required to be 4-byte aligned.
static constexpr uint32_t FUNCT3_SHW = 0x2;

// custom-2 (OP_SHLD) funct3 = 0x3: TMEMLD rs1, imm12.
// tmem[imm12][c] <- smem_word(gpr[rs1] + 4*c) for c in 0..31 — a
// single full-bandwidth 32-word SMEM burst, overwriting TMEM row imm12.
// Unlike SHLD, the immediate is NOT added to the address: rs1 alone is the
// SMEM byte base, and imm12 is entirely consumed by the TMEM row index.
// Routes to ExecUnit::TENSOR (never touches the AGU/LDST path) and rides the
// tensor orchestrator FIFO. The corresponding custom-3 funct3 = 0x3 slot
// has no replacement — there is no TMEM->SMEM store path — and decodes as
// reserved/illegal.
static constexpr uint32_t FUNCT3_TMEMLD = 0x3;

// custom-2 (OP_SHLD) funct3 = 0x0: BARRIER, the all-warp synchronization
// primitive that pairs with the shared-memory scratchpad. No operands, no GPRF
// or memory effect (functionally a no-op like FENCE); it is purely an issue-stage
// gate in the warp scheduler. Sharing the SHLD opcode keeps "sync" in the
// scratchpad opcode space.
static constexpr uint32_t FUNCT3_BARRIER = 0x0;

// custom-2 (OP_SHLD) funct3 = 0x1: TMEMBASE imm12, the per-warp TMEM base
// register write (spec sec 2.2). Immediate-only (rs1/rd ignored), no GPRF or
// memory effect: it latches imm12 (12-bit) as the issuing warp's TMEM base, and
// every subsequent TMEM row reference resolves to (base + row_imm) & 0xFFF.
// Consumed at issue like BARRIER/TWAIT (never dispatched to an execution unit),
// but unlike TWAIT it has no scan-time gate and unlike BARRIER it does not park
// the warp.
static constexpr uint32_t FUNCT3_TMEMBASE = 0x1;

// custom-2 (OP_SHLD) funct3 = 0x4/0x5/0x6: the asynchronous copy-engine ops
// (global -> SMEM 2D-strided operand staging). All three are warp-uniform
// (full active mask required; operands taken from lane 0).
//   CPASYNC rs1, rs2 (S-type, imm12 reserved 0): enqueue one 2D copy
//     descriptor. rs1 = global source base G, rs2 = SMEM destination base D;
//     the shape {S, R, L, mode} is snapshotted from the issuing warp's CPSHAPE
//     state. Routes to ExecUnit::COPY.
//   CPSHAPE rs1, rs2 (S-type, imm12 reserved 0): set the per-warp copy shape.
//     rs1 = global row stride S in bytes, rs2 = the packed shape word (see
//     COPY_SHAPE_* below). Set-once-per-configuration state in the TMEMBASE
//     mould, but register-operand; runs on the ALU with no writeback.
//   CPWAIT imm12 (I-type): wait_group on the issuing warp's outstanding-copy
//     counter — the warp is held while the counter is > imm12 (zero-extended);
//     imm12 == 0 is the full drain. Issue-consumed exactly like TWAIT.
static constexpr uint32_t FUNCT3_CPASYNC = 0x4;
static constexpr uint32_t FUNCT3_CPSHAPE = 0x5;
static constexpr uint32_t FUNCT3_CPWAIT  = 0x6;

// custom-2 (OP_SHLD) funct3 = 0x7: GBARRIER, the grid-wide synchronization
// primitive that joins every SM of a multi-SM launch. Canonical form
// `rd = x0, rs1 = x0, imm = 0`: no operands, no result, no architectural
// register effect — like BARRIER it is a functional no-op whose whole meaning
// is the issue-stage park and the machine-level release. Warp-uniform (a
// partial active mask panics) and issue-consumed on ExecUnit::SYSTEM. This is
// the last free custom-2 slot; the opcode group is now fully allocated.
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

// The {R, L, mode} triple a CPSHAPE rs2 word carries. The stride S is the
// separate rs1 operand and is deliberately NOT part of the packed word.
struct CopyShapeFields {
    uint32_t rows = 0;
    uint32_t row_bytes = 0;
    uint32_t mode = 0;
};

// Pack / unpack the CPSHAPE rs2 word, in terms of the COPY_SHAPE_* constants
// above. The SINGLE simulator-side statement of the field layout -- the
// functional model's CPSHAPE unpack and CPASYNC descriptor publish, the timing
// engine's accept(), and the tests all route through these, so those four
// cannot drift apart.
//
// The kernel-side GPU_CP_SHAPE_PACK macro (kernel_cc/include/gpu.h) is a
// SECOND, independent statement of the same layout and must stay that way:
// kernel_cc sources are compiled by riscv-gcc for the device and cannot
// include simulator headers. The two must agree by hand. What catches a
// divergence is the test suite driving REAL encodings end to end -- the
// hand-written packed literals in
// tests/synthetic/copy_engine_smoke/copy_engine_smoke_kernel.S (0x00040040 =
// 4x64 LINEAR, 0x10100010 = 16x16 TILE), whose destination bytes the smoke
// bench checks, plus test_copy_functional.cpp's descriptor decode tests, which
// run CPSHAPE/CPASYNC through the functional model and pin the resolved
// {G, D, S, packed shape} the timing engine consumes.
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

// Copy destination modes. LINEAR packs the descriptor's rows contiguously at
// the destination; TILE scatters them into the spec sec 2.7 (sec 2.2-swizzled) grouped
// tile layout (see copy_tile_dest_addr below). Every other mode value is
// reserved and panics PANIC_COPY_DESC at the consuming CPASYNC.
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

// Hardware-defined panic cause codes (spec sec 4.8.3) latched by the functional
// model via latch_panic(). 0x2 is the pre-existing illegal-instruction cause;
// 0x3-0x6 are the warp-divergence runtime asserts (spec sec 2.6). EBREAK carries
// an arbitrary software cause from r31 and does not use these.
static constexpr uint32_t PANIC_ILLEGAL_INSTR      = 0x2;
static constexpr uint32_t PANIC_PARTIAL_MASK_OP    = 0x3;  // uniform-only op under partial mask
static constexpr uint32_t PANIC_NONUNIFORM_JUMP    = 0x4;  // JALR targets differ across active lanes
static constexpr uint32_t PANIC_DIV_STACK_OVERFLOW = 0x5;  // divergent branch past depth
static constexpr uint32_t PANIC_DIVERGENT_NO_RPC   = 0x6;  // divergent branch with no armed SETRPC
static constexpr uint32_t PANIC_MEM_OOB            = 0x7;  // data load/store address out of bounds
static constexpr uint32_t PANIC_FETCH_OOB          = 0x8;  // runaway PC: instruction fetch out of bounds
static constexpr uint32_t PANIC_MISALIGNED         = 0x9;  // misaligned data address or control-flow target
// TMMA/TMEMLD operand base not bank-row aligned (spec sec 4.6.1 operand
// contract). Distinct from PANIC_MISALIGNED, which is about word alignment on
// the ordinary data path: this is the tensor streamer's fill-length contract,
// and the required alignment is shared_mem_banks*4 bytes, not 4.
static constexpr uint32_t PANIC_TENSOR_OPERAND_ALIGN = 0xA;
// CPASYNC descriptor legality violation: a shape/base combination the copy
// engine's fixed-function address generator cannot express (R < 1; L < 4 or
// L % 4 != 0; S % 4 != 0; G % 4 != 0; LINEAR D % 4 != 0; TILE L % 16 != 0 or
// D % 256 != 0; a reserved mode value). Distinct from PANIC_MISALIGNED, which
// is the ordinary data path's natural-alignment rule: this is the engine's
// descriptor contract, checked at issue before any byte is copied.
static constexpr uint32_t PANIC_COPY_DESC = 0xB;

// Intra-tile XOR row swizzle for TMMA operand tiles (spec sec 2.2). Logical
// tile row r (0..15) of the 16x16 INT8 operand tile at `base` is stored at
// 16-byte chunk
//     chunk(r, T) = (r & 8) | ((r & 7) ^ T),   T = (base >> 8) & 7
// (equivalently r ^ T, since T has no bit 3). The permutation is a bijection
// on 0..15 for every T and keeps the tile CONTIGUOUS (its 256 B span and the
// streamer's fixed two-bank-row fill are unchanged); it only reorders rows
// within the two 128-B halves. Purpose: the 8 tiles of one cooperative
// staging pass sit at consecutive 256-B slots (T = 0..7), so XOR-ing the row
// by T spreads one matrix row's 8 within-tile destinations across all 8 bank
// quads -- staging writes go from 8-way bank conflict to conflict-free. For a
// 256-B-aligned base this reduces to addr ^= (addr >> 4) & 0x70 on the
// unswizzled byte address (the kernel-side gpu_tile_swz identity in
// kernel_cc/include/gpu.h).
inline uint32_t tensor_tile_row_addr(uint32_t base, uint32_t row) {
    const uint32_t t = (base >> 8) & 7u;
    return base + (((row & 8u) | ((row & 7u) ^ t)) << 4);
}

// Destination byte address of source element (row, col) of a TILE-mode copy
// descriptor (the async copy engine, spec sec 2.7; swizzle per sec 2.2). Closed form, and
// the SINGLE definition shared by the functional model, the engine's RTL
// address generator, and the tests -- they cannot drift. That claim is
// ENFORCED, not merely asserted: copy_engine_smoke_bench
// (tests/synthetic/copy_engine_smoke/) walks the full descriptor extent and
// requires this function and its own independent restatement of the spec
// sec 2.7.2 closed form to agree on every (row, col).
//
// Step 1 is the plain row-major GROUPED address: 16-byte chunk c = col >> 4 of
// row r lands in within-tile row (r & 15) of the c-th 256-B tile slot of group
// (r >> 4), where a group is the (row_bytes/16) tile slots covering one band of
// 16 source rows:
//     d = dest_base + (r >> 4)*(L/16)*256 + (c)*256 + ((r & 15) << 4) + (col & 15)
// Step 2 applies the self-keyed intra-tile XOR row swizzle
//     d ^= (d >> 4) & 0x70
// which is exactly tensor_tile_row_addr() expressed on the unswizzled byte
// address (valid because a TILE descriptor's destination base is required to
// be 256-B tile-slot aligned -- PANIC_COPY_DESC otherwise). The XOR is a
// per-tile bijection, so the copy writes each tile's 256 bytes exactly once
// and every 16-B chunk of one source row lands on a distinct bank quad.
inline uint32_t copy_tile_dest_addr(uint32_t dest_base, uint32_t row_bytes,
                                    uint32_t row, uint32_t col) {
    const uint32_t d = dest_base + (row >> 4) * (row_bytes / 16u) * 256u +
                       (col >> 4) * 256u + ((row & 15u) << 4) + (col & 15u);
    return d ^ ((d >> 4) & 0x70u);
}

// Aligned cache lines one copy-descriptor ROW spans (spec sec 4.6.2):
// ceil((offset_in_line + row_bytes) / line_size), where
// offset_in_line = row_src mod line_size. An unaligned row start is what makes
// an extent of one line's worth cost two reads.
//
// The SINGLE definition, for the same reason copy_tile_dest_addr() above is
// one: the timing model's row walker sizes a row's covering reads with it, and
// the issue-stage legality gate bounds a row against the line-buffer file with
// it (spec sec 2.7.2, "a row fits the line-buffer file"), so the two cannot
// disagree about what a row costs. Zero-length inputs span nothing -- an
// illegal descriptor the gate rejects before any walker sees it.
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
