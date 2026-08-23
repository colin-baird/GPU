    .option norvc

    # s8_tensor_small: one 16x16x16 tile matmul end to end -- SHST staging of
    # both operand tiles, TMEMZ, TMMA.LO + TMMA.HI, the mandatory TWAIT, and a
    # TMEMRD readback published as two coalesced 32-lane stores.
    #
    # ARG0 (x1) = output base (256 B: two TMEM rows x 32 lanes x 4 B)
    #
    # Operand tiles (INT8, 256 B each, contiguous in the scratchpad):
    #   A at SMEM 0     A[i][k] = i - 8      (varies down rows, flat along k)
    #   B at SMEM 2048  B[k][j] = j - 8      (varies across columns, flat along k)
    # Both bases are multiples of 2048, so the spec sec 2.2 swizzle key
    # T = (base >> 8) & 7 is 0 and the intra-tile row swizzle is the identity:
    # element (r, c) is simply byte base + r*16 + c. Both bases are also a
    # multiple of shared_mem_banks*4, satisfying the sec 4.6.1 operand rule
    # (violation is a fatal cause-0xA panic).
    #
    # Because both tiles are flat along k, the product is closed form:
    #   tmem[i][j] = sum over k of (i-8)*(j-8) = 16*(i-8)*(j-8)
    # TMMA.HI reuses the SAME weight tile, so TMEM columns 16..31 repeat
    # columns 0..15. TMEMRD row i therefore delivers
    #   lane c  ->  16 * (i - 8) * ((c & 15) - 8)
    # which is nonzero, sign-varying, and distinct across most of the row -- a
    # dropped LO or HI half, a transposed operand, or a stale accumulator is
    # visible in the dump.
    #
    # A word of a tile is four consecutive bytes of one 16-byte tile row, so
    # each tile word is a byte-replicated constant derived from its own byte
    # address a:
    #   A word = ((a >> 4) - 8) * 0x01010101
    #   B word = 0x03020100 + (((a & 12) - 8) * 0x01010101)
    # Two SHSTs per lane (at lane*4 and lane*4 + 128) cover all 64 words.
    #
    # TWAIT before TMEMRD is mandatory: reading a TMEM row that one of the
    # issuing warp's own queued tensor ops targets returns an UNPREDICTABLE
    # value (spec sec 2.2.1), and the simulator treats the omission as fatal.
    # The staged tiles need no barrier -- a warp's own TMMA reading its own
    # SHSTs is ordered by same-warp issue order (spec sec 5.7).

#include "tensor_isa_macros.inc"

    .section .text
    .globl _start

_start:
    csrr x10, 0xC01             # lane_id
    slli x11, x10, 2            # first word's byte offset in the tile
    addi x15, x11, 128          # second word's byte offset
    li   x12, 0x01010101        # byte replicator
    li   x13, 0x03020100        # column ramp for the B word

    # ---- A tile at SMEM 0 -------------------------------------------------
    srli x14, x11, 4
    addi x14, x14, -8
    mul  x14, x14, x12
    SHST x14, x11, 0

    srli x16, x15, 4
    addi x16, x16, -8
    mul  x16, x16, x12
    SHST x16, x15, 0

    # ---- B tile at SMEM 2048 ----------------------------------------------
    li   x17, 2048
    andi x18, x11, 12
    addi x18, x18, -8
    mul  x18, x18, x12
    add  x18, x18, x13
    add  x19, x17, x11
    SHST x18, x19, 0

    andi x20, x15, 12
    addi x20, x20, -8
    mul  x20, x20, x12
    add  x20, x20, x13
    add  x21, x17, x15
    SHST x20, x21, 0

    # ---- one tile matmul into TMEM rows 0..15, both column halves ----------
    TMEMZ 0
    TMEMZ 1
    mv   x22, x0                # a_base = 0
    li   x23, 2048              # b_base
    TMMA_LO x22, x23, 0
    TMMA_HI x22, x23, 0
    TWAIT

    TMEMRD x24, 0
    TMEMRD x25, 1

    add  x26, x1, x11
    sw   x24, 0(x26)
    sw   x25, 128(x26)

    ecall
