    .option norvc

    # s10_tensor_warps8: eight resident warps each drive an INDEPENDENT tile
    # matmul concurrently, into eight disjoint TMEM row ranges named through
    # the per-warp TMEM base register. s8_tensor_small proves one warp's tile
    # in isolation; this proves the orchestrator under contention -- eight
    # warps' commands interleaved in the command queue, eight per-warp
    # outstanding counters, eight TWAIT gates and eight TMEMRD readbacks.
    #
    # ARG0 (x1) = output base (16 KiB: 8 warps x 16 rows x 32 lanes x 4 B)
    #
    # Warp w owns TMEM rows 16w..16w+15, selected once by TMEMBASE 16*w
    # through an eight-arm jump table, after which the body names base-relative
    # literal rows 0..15 -- the spec sec 2.2 set-once idiom, and the same
    # addressing every tensor-core kernel in the tree uses. The jump is
    # warp-uniform (the target derives from warp_id alone), so no lane in a
    # warp disagrees on it.
    #
    # Operand tiles (INT8, 256 B each), warp w:
    #   A at SMEM w*4096          A[i][k] = i - 7        (varies down rows)
    #   B at SMEM w*4096 + 2048   B[k][j] = j - 7 + w    (varies across cols,
    #                                                     and across WARPS)
    # Every base is a multiple of 2048, so the spec sec 2.2 swizzle key
    # T = (base >> 8) & 7 is 0 and the intra-tile row swizzle is the identity:
    # element (r, c) is byte base + r*16 + c. Every base is also a multiple of
    # shared_mem_banks*4, satisfying the sec 4.6.1 operand rule.
    #
    # Both tiles are flat along k, so the product is closed form:
    #   tmem[16w + i][j] = sum over k of (i-7)*(j-7+w) = 16*(i-7)*(j-7+w)
    # TMMA.HI reuses the SAME weight tile, so TMEM columns 16..31 repeat
    # columns 0..15. Warp w's readback of base-relative row i therefore gives
    #   lane c  ->  16 * (i - 7) * ((c & 15) - 7 + w)
    # The +w term makes every warp's expected block DISTINCT, so a command
    # credited to the wrong warp's outstanding counter, a row sideband bound to
    # the wrong warp's base, or one warp's accumulation landing in another's
    # rows all show up as a wrong block rather than cancelling out. The (i-7)
    # and (j-7) offsets keep every element nonzero and sign-varying, so a
    # dropped LO or HI half or a stale accumulator is visible too.
    #
    # A word of a tile is four consecutive bytes of one 16-byte tile row, so
    # each tile word is derived from its own byte address a:
    #   A word = ((a >> 4) - 7) * 0x01010101
    #   B word = 0x03020100 + (((a & 12) - 7 + w) * 0x01010101)
    # Two SHSTs per lane per tile (at lane*4 and lane*4 + 128) cover all 64
    # words of each.
    #
    # No BARRIER anywhere: each warp's TMMAs read only the tiles that warp
    # staged itself, which same-warp issue order already orders (spec sec 5.7).
    # The only synchronization is each warp's own TWAIT before its readback,
    # which spec sec 2.2.1 makes mandatory.

#include "tensor_isa_macros.inc"

    .section .text
    .globl _start

_start:
    csrr x10, 0xC00             # warp_id
    csrr x11, 0xC01             # lane_id

    # ---- set-once per-warp TMEM base: rows 16w..16w+15 --------------------
    la   x5, tmbase_table
    slli x6, x10, 3             # 8 B per arm (TMEMBASE + j)
    add  x5, x5, x6
    jalr x0, 0(x5)
tmbase_table:
    TMEMBASE 0
    j    base_done
    TMEMBASE 16
    j    base_done
    TMEMBASE 32
    j    base_done
    TMEMBASE 48
    j    base_done
    TMEMBASE 64
    j    base_done
    TMEMBASE 80
    j    base_done
    TMEMBASE 96
    j    base_done
    TMEMBASE 112
    j    base_done
base_done:

    slli x2, x10, 12            # A tile base = w*4096
    li   x3, 2048
    add  x3, x2, x3             # B tile base

    li   x12, 0x01010101        # byte replicator
    li   x13, 0x03020100        # column ramp for the B word
    slli x4, x11, 2             # first word's byte offset in a tile
    addi x28, x4, 128           # second word's byte offset

    # ---- A tile: word = ((offset >> 4) - 7) * 0x01010101 ------------------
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

    # ---- B tile: word = ramp + (((offset & 12) - 7 + w) * 0x01010101) -----
    andi x14, x4, 12
    addi x14, x14, -7
    add  x14, x14, x10
    mul  x14, x14, x12
    add  x14, x14, x13
    add  x15, x3, x4
    SHST x14, x15, 0

    andi x16, x28, 12
    addi x16, x16, -7
    add  x16, x16, x10
    mul  x16, x16, x12
    add  x16, x16, x13
    add  x17, x3, x28
    SHST x16, x17, 0

    # ---- zero this warp's 16 accumulator rows -----------------------------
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

    # ---- one tile matmul, both column halves ------------------------------
    TMMA_LO x2, x3, 0
    TMMA_HI x2, x3, 0
    TWAIT

    # ---- readback: 16 rows x 32 lanes, warp w at ARG0 + w*2048 ------------
    slli x18, x10, 11
    add  x18, x1, x18
    add  x18, x18, x4           # + lane*4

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
