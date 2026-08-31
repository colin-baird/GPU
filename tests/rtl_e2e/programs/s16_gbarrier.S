    .option norvc

    # s16_gbarrier: TWO grid barriers on a single SM (spec sec 2.5, 4.9.1).
    #
    # At num_sms == 1 the SM is the whole grid, so it releases its own barrier:
    # in the timing model TimingModel::run() grants the release itself, and on
    # the RTL backend the harness plays the platform's part -- it pulses
    # gbar_release one cycle after it sees gbar_ready. This program is what
    # exercises that path end to end, and the byte comparison against the
    # timing model is the verdict.
    #
    # Eight resident warps rotate their slices past each barrier, exactly as
    # s7_barrier does past the intra-SM BARRIER, so a released warp that read
    # its own writes instead of its neighbour's produces a different region.
    # The second barrier is the one that matters most here: a release
    # mechanism that fires twice for one epoch, or that loses the grant
    # because the arrival happened on a frozen cycle, hangs at it.
    #
    # ARG0 (x1) = stage A base (1024 B: 8 warps x 32 lanes x 4 B)
    # ARG1 (x2) = stage B base (1024 B, same layout)
    # ARG2 (x3) = output base  (1024 B, same layout)
    #
    #   A[warp][lane] = 0x6B10000 | (warp << 8) | lane
    #   ---- GBARRIER ----
    #   B[warp][lane] = A[(warp + 1) & 7][lane] * 3 + 1
    #   ---- GBARRIER ----
    #   out[warp][lane] = B[(warp + 3) & 7][lane] ^ A[warp][lane]
    #
    # Each warp's slice is exactly one 128 B cache line, so every post-barrier
    # read is a line the reading warp never wrote -- and, because GBARRIER
    # clears L1 validity on release (spec sec 4.9.1), a line whose stale copy
    # would be a wrong answer rather than a slow one.
    #
    # Both barriers sit on the one straight-line path every warp takes: an
    # unequal count across warps parks the SM forever (spec sec 4.9.1's
    # deadlock contract), which is why there is no conditional control flow
    # anywhere in this program.

#include "tensor_isa_macros.inc"

    # GBARRIER: custom-2 (0x5B) funct3 = 0x7, I-type, rd = rs1 = x0, imm = 0.
    .macro GBARRIER
    .insn i 0x5b, 0x7, x0, x0, 0
    .endm

    .section .text
    .globl _start

_start:
    csrr x10, 0xC00             # warp_id
    csrr x11, 0xC01             # lane_id

    slli x12, x10, 7            # warp*128
    slli x13, x11, 2            # lane*4
    add  x12, x12, x13          # own slot offset

    lui  x14, 0x6B10            # 0x6B10000
    slli x15, x10, 8
    or   x14, x14, x15
    or   x14, x14, x11          # 0x6B10000 | warp<<8 | lane

    add  x16, x1, x12
    sw   x14, 0(x16)            # epoch 1: publish into A

    GBARRIER

    addi x17, x10, 1
    andi x17, x17, 7            # (warp + 1) & 7
    slli x17, x17, 7
    add  x17, x17, x13
    add  x17, x1, x17
    lw   x18, 0(x17)            # epoch 2: the next warp's A slice

    slli x19, x18, 1
    add  x19, x19, x18
    addi x19, x19, 1            # A_next * 3 + 1
    add  x20, x2, x12
    sw   x19, 0(x20)            # publish into B

    GBARRIER

    addi x21, x10, 3
    andi x21, x21, 7            # (warp + 3) & 7 -- a different rotation
    slli x21, x21, 7
    add  x21, x21, x13
    add  x21, x2, x21
    lw   x22, 0(x21)            # epoch 3: a third warp's B slice

    xor  x23, x22, x14
    add  x24, x3, x12
    sw   x23, 0(x24)

    ecall
