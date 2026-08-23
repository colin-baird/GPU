    .option norvc

    # s7_barrier: eight resident warps exchange data through external memory
    # across one all-warp BARRIER. Every warp publishes its own slice, waits,
    # then reads the NEXT warp's slice at the same lane -- a rotation, so no
    # warp can satisfy its read from its own writes and the barrier is
    # load-bearing rather than decorative.
    #
    # ARG0 (x1) = staging base (1024 B: 8 warps x 32 lanes x 4 B)
    # ARG1 (x2) = output base  (1024 B, same layout)
    #
    #   stage[warp][lane] = 0x7A5A0000 | (warp << 8) | lane
    #   out[warp][lane]   = stage[warp][lane] + stage[(warp + 1) & 7][lane]
    #
    # Each warp's staging slice is exactly one 128 B cache line, so the rotated
    # read is a line the reading warp never touched before the barrier.
    #
    # Every warp executes exactly ONE barrier on a straight-line path: an
    # unequal barrier count across warps deadlocks the release counter
    # (spec sec 4.9), which is why there is no lane- or warp-conditional control
    # flow anywhere in this program.

#include "tensor_isa_macros.inc"

    .section .text
    .globl _start

_start:
    csrr x10, 0xC00             # warp_id
    csrr x11, 0xC01             # lane_id

    slli x12, x10, 7            # warp*128
    slli x13, x11, 2            # lane*4
    add  x12, x12, x13          # own slot offset

    lui  x14, 0x7A5A0
    slli x15, x10, 8
    or   x14, x14, x15
    or   x14, x14, x11          # 0x7A5A0000 | warp<<8 | lane

    add  x16, x1, x12
    sw   x14, 0(x16)            # publish

    BARRIER

    addi x17, x10, 1
    andi x17, x17, 7            # (warp + 1) & 7
    slli x17, x17, 7
    add  x17, x17, x13
    add  x17, x1, x17
    lw   x18, 0(x17)            # the neighbour warp's slice, same lane

    add  x19, x14, x18
    add  x20, x2, x12
    sw   x19, 0(x20)

    ecall
