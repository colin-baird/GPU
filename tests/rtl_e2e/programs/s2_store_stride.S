    .option norvc

    # s2_store_stride: coalesced 32-lane global stores walking a fixed row
    # stride. The narrowest useful exercise of the LD/ST path -- address
    # generation from a per-lane cursor, full-warp coalescing, and the store
    # walk across eight cache lines with no loads and no dependent arithmetic.
    #
    # ARG0 (x1) = output base (1024 B: 8 rows x 128 B)
    #
    # Word at  out + row*128 + lane*4  ==  (row << 16) | (lane << 8) | 0x5A.
    # The 0x5A tail makes a byte-level dump self-identifying; the row and lane
    # fields make every one of the 256 words distinct, so a dropped, duplicated
    # or mis-addressed store is visible in the dump rather than aliasing onto a
    # neighbour's value.

    .section .text
    .globl _start

_start:
    csrr x10, 0xC01             # lane_id
    slli x11, x10, 2            # lane*4
    add  x12, x1, x11           # per-lane cursor

    slli x13, x10, 8            # lane << 8
    ori  x13, x13, 0x5A         # | 0x5A

    mv   x14, x0                # row = 0
    li   x15, 8                 # rows

row_loop:
    slli x16, x14, 16           # row << 16
    or   x16, x16, x13
    sw   x16, 0(x12)
    addi x12, x12, 128          # next row (uniform stride)
    addi x14, x14, 1
    bltu x14, x15, row_loop     # uniform branch: no divergence

    ecall
