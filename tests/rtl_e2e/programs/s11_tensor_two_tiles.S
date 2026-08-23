    .option norvc

    # s11_tensor_two_tiles: ONE warp, TWO tile matmuls over DIFFERENT operand
    # tiles, back to back into two disjoint TMEM row ranges.
    #
    # s8_tensor_small already runs a warp's TMMA.LO/TMMA.HI pair, but both of
    # those name the SAME operand tiles, so a machine that streamed the second
    # command off the first command's staged tile pair would still produce the
    # right answer. This program makes the second command's operands DIFFERENT,
    # which is what turns that reuse into a visible wrong answer: each command's
    # output block is a function of its own tile pair alone, so a block that
    # carries the other pair's product names the defect directly.
    #
    # ARG0 (x1) = output base (4 KiB: 32 TMEM rows x 32 lanes x 4 B)
    #
    # Tile pair 0:  A0 at SMEM 0     A0 word = ((a >> 4) - 7) * 0x01010101
    #               B0 at SMEM 2048  B0 word = 0x03020100 + ((a & 12) - 7)*rep
    # Tile pair 1:  A1 at SMEM 4096  A1 word = ((a >> 4) - 3) * 0x01010101
    #               B1 at SMEM 6144  B1 word = 0x03020100 + ((a & 12) - 3)*rep
    # where `a` is the word's own byte offset within its tile and `rep` is
    # 0x01010101. Every base is a multiple of 2048, so the spec sec 2.2 swizzle
    # key T = (base >> 8) & 7 is 0 and element (r, c) of a tile is byte
    # base + r*16 + c; every base is also a multiple of shared_mem_banks*4, per
    # the sec 4.6.1 operand rule. Two SHSTs per lane per tile (at lane*4 and
    # lane*4 + 128) cover all 64 words of each.
    #
    # Pair 0 accumulates into TMEM rows 0..15, pair 1 into rows 16..31. Both
    # column halves are driven, LO and HI naming the same tile pair, so TMEM
    # columns 16..31 repeat columns 0..15 within each block.
    #
    # The two operand sets differ in BOTH tiles, so a block streamed off the
    # wrong staged pair is wrong in every element rather than in a subset:
    # rows 16..31 carrying pair 0's product is the exact signature of a second
    # command that ran on the first command's staging.
    #
    # The single TWAIT before the readback is the spec sec 2.2.1 requirement;
    # no barrier is needed anywhere, because one warp reading its own SHSTs is
    # ordered by same-warp issue order (spec sec 5.7).

#include "tensor_isa_macros.inc"

    .section .text
    .globl _start

_start:
    csrr x11, 0xC01             # lane_id
    li   x12, 0x01010101        # byte replicator
    li   x13, 0x03020100        # column ramp for the B word
    slli x4, x11, 2             # first word's byte offset in a tile
    addi x28, x4, 128           # second word's byte offset

    # ---- tile pair 0: A0 at 0, B0 at 2048 ---------------------------------
    li   x2, 0
    li   x3, 2048

    srli x6, x4, 4
    addi x6, x6, -7
    mul  x6, x6, x12
    add  x7, x2, x4
    SHST x6, x7, 0

    srli x8, x28, 4
    addi x8, x8, -7
    mul  x8, x8, x12
    add  x9, x2, x28
    SHST x8, x9, 0

    andi x14, x4, 12
    addi x14, x14, -7
    mul  x14, x14, x12
    add  x14, x14, x13
    add  x15, x3, x4
    SHST x14, x15, 0

    andi x16, x28, 12
    addi x16, x16, -7
    mul  x16, x16, x12
    add  x16, x16, x13
    add  x17, x3, x28
    SHST x16, x17, 0

    # ---- tile pair 1: A1 at 4096, B1 at 6144 ------------------------------
    li   x22, 4096
    li   x23, 6144

    srli x6, x4, 4
    addi x6, x6, -3
    mul  x6, x6, x12
    add  x7, x22, x4
    SHST x6, x7, 0

    srli x8, x28, 4
    addi x8, x8, -3
    mul  x8, x8, x12
    add  x9, x22, x28
    SHST x8, x9, 0

    andi x14, x4, 12
    addi x14, x14, -3
    mul  x14, x14, x12
    add  x14, x14, x13
    add  x15, x23, x4
    SHST x14, x15, 0

    andi x16, x28, 12
    addi x16, x16, -3
    mul  x16, x16, x12
    add  x16, x16, x13
    add  x17, x23, x28
    SHST x16, x17, 0

    # ---- zero both accumulator blocks -------------------------------------
    TMEMZ 0
    TMEMZ 1
    TMEMZ 2
    TMEMZ 3
    TMEMZ 4
    TMEMZ 5
    TMEMZ 6
    TMEMZ 7
    TMEMZ 8
    TMEMZ 9
    TMEMZ 10
    TMEMZ 11
    TMEMZ 12
    TMEMZ 13
    TMEMZ 14
    TMEMZ 15
    TMEMZ 16
    TMEMZ 17
    TMEMZ 18
    TMEMZ 19
    TMEMZ 20
    TMEMZ 21
    TMEMZ 22
    TMEMZ 23
    TMEMZ 24
    TMEMZ 25
    TMEMZ 26
    TMEMZ 27
    TMEMZ 28
    TMEMZ 29
    TMEMZ 30
    TMEMZ 31

    # ---- the two tile matmuls, back to back -------------------------------
    TMMA_LO x2,  x3,  0
    TMMA_HI x2,  x3,  0
    TMMA_LO x22, x23, 16
    TMMA_HI x22, x23, 16
    TWAIT

    # ---- readback: 32 rows x 32 lanes at ARG0 -----------------------------
    add  x18, x1, x4
    li   x19, 2048
    add  x19, x18, x19

    TMEMRD x20, 0
    sw   x20, 0(x18)
    TMEMRD x20, 1
    sw   x20, 128(x18)
    TMEMRD x20, 2
    sw   x20, 256(x18)
    TMEMRD x20, 3
    sw   x20, 384(x18)
    TMEMRD x20, 4
    sw   x20, 512(x18)
    TMEMRD x20, 5
    sw   x20, 640(x18)
    TMEMRD x20, 6
    sw   x20, 768(x18)
    TMEMRD x20, 7
    sw   x20, 896(x18)
    TMEMRD x20, 8
    sw   x20, 1024(x18)
    TMEMRD x20, 9
    sw   x20, 1152(x18)
    TMEMRD x20, 10
    sw   x20, 1280(x18)
    TMEMRD x20, 11
    sw   x20, 1408(x18)
    TMEMRD x20, 12
    sw   x20, 1536(x18)
    TMEMRD x20, 13
    sw   x20, 1664(x18)
    TMEMRD x20, 14
    sw   x20, 1792(x18)
    TMEMRD x20, 15
    sw   x20, 1920(x18)

    TMEMRD x20, 16
    sw   x20, 0(x19)
    TMEMRD x20, 17
    sw   x20, 128(x19)
    TMEMRD x20, 18
    sw   x20, 256(x19)
    TMEMRD x20, 19
    sw   x20, 384(x19)
    TMEMRD x20, 20
    sw   x20, 512(x19)
    TMEMRD x20, 21
    sw   x20, 640(x19)
    TMEMRD x20, 22
    sw   x20, 768(x19)
    TMEMRD x20, 23
    sw   x20, 896(x19)
    TMEMRD x20, 24
    sw   x20, 1024(x19)
    TMEMRD x20, 25
    sw   x20, 1152(x19)
    TMEMRD x20, 26
    sw   x20, 1280(x19)
    TMEMRD x20, 27
    sw   x20, 1408(x19)
    TMEMRD x20, 28
    sw   x20, 1536(x19)
    TMEMRD x20, 29
    sw   x20, 1664(x19)
    TMEMRD x20, 30
    sw   x20, 1792(x19)
    TMEMRD x20, 31
    sw   x20, 1920(x19)

    ecall
