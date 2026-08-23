    .option norvc

    # s12_tensor_stage_visibility: ONE warp stages both operand tiles with
    # SHST and issues its TMMA with NOTHING in between -- the tightest form of
    # the same-warp ordering every tensor kernel in the tree relies on ("a
    # warp's TMMAs reading its own just-staged tiles rely on same-warp issue
    # order").
    #
    # s8_tensor_small stages the same two tiles, but its TMEMZ pair and the two
    # base-register moves sit between the last SHST and the first TMMA, which
    # is enough slack to hide a scratchpad write that has not reached the banks
    # yet. Here the TMMA is the instruction immediately after the last SHST:
    # both operand base registers are materialized BEFORE the staging stores so
    # that nothing separates them, which is what makes the ordering the only
    # thing holding the result up.
    #
    # ARG0 (x1) = output base (2 KiB: 16 TMEM rows x 32 lanes x 4 B)
    #
    # Operand tiles (INT8, 256 B each):
    #   A at SMEM 0     A word = ((a >> 4) - 7) * 0x01010101
    #   B at SMEM 2048  B word = 0x03020100 + (((a & 12) - 7) * 0x01010101)
    # where `a` is the word's own byte offset within its tile. Both bases are
    # multiples of 2048, so the spec sec 2.2 swizzle key T = (base >> 8) & 7 is
    # 0 and element (r, c) of a tile is byte base + r*16 + c; both are also a
    # multiple of shared_mem_banks*4, per the sec 4.6.1 operand rule. Two SHSTs
    # per lane per tile (at lane*4 and lane*4 + 128) cover all 64 words.
    #
    # No TMEMZ: the accumulator rows start at zero from the spec sec 6.6
    # kernel-launch sweep, and this warp's TMMAs are the only writers of rows
    # 0..15, so the readback is the raw tile product. Leaving the zeroing out
    # is deliberate -- a TMEMZ ahead of the TMMA is exactly the slack this
    # program exists to remove.
    #
    # B is flat along k, so a tile row that has not reached the banks yet
    # contributes ZERO instead of its own term: an operand fetch that overtakes
    # the staging store shows up as an output scaled by the fraction of B rows
    # that did land, which is a whole-block wrong answer rather than a subtle
    # one.
    #
    # The TWAIT before the readback is the spec sec 2.2.1 requirement.

#include "tensor_isa_macros.inc"

    .section .text
    .globl _start

_start:
    csrr x11, 0xC01             # lane_id
    li   x12, 0x01010101        # byte replicator
    li   x13, 0x03020100        # column ramp for the B word
    slli x4, x11, 2             # first word's byte offset in a tile
    addi x28, x4, 128           # second word's byte offset

    # The TMMA's two operand base registers, materialized HERE so that the
    # last staging store is the instruction directly ahead of the TMMA.
    li   x2, 0                  # A tile base
    li   x3, 2048               # B tile base

    # ---- the four staging stores ------------------------------------------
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

    # ---- the tile matmul, immediately behind the last store ----------------
    TMMA_LO x2, x3, 0
    TMMA_HI x2, x3, 0
    TWAIT

    # ---- readback: 16 rows x 32 lanes at ARG0 ------------------------------
    add  x18, x1, x4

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

    ecall
