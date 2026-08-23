    .option norvc

    # s4_smem_roundtrip: SHST/SHLD round trip through the scratchpad with a
    # lane REVERSAL between the two. Writing at lane*4 and reading at
    # (31-lane)*4 makes the read a different bank permutation from the write,
    # so a scratchpad that ignored the address (or served a lane its own write
    # port's data) is visible in the dump.
    #
    # ARG0 (x1) = output base (128 B: 32 lanes x 4 B)
    #
    #   shmem[lane*4]     = 0xBEEF0000 + lane
    #   out[lane]         = shmem[(31 - lane)*4] = 0xBEEF0000 + (31 - lane)
    #
    # The BARRIER between the write and the read is the spec sec 2.5 ordering
    # point; at one warp it releases immediately, and it keeps the program
    # correct unchanged at any warp count.

#include "tensor_isa_macros.inc"

    .macro SHLD rd, rs1, imm    # custom-2 funct3=0x2, I-type
        .insn i 0x5b, 0x2, \rd, \rs1, \imm
    .endm

    .section .text
    .globl _start

_start:
    csrr x10, 0xC01             # lane_id
    slli x11, x10, 2            # lane*4

    lui  x13, 0xBEEF0
    add  x13, x13, x10          # 0xBEEF0000 + lane
    SHST x13, x11, 0            # shmem[lane*4] <- value

    BARRIER

    li   x14, 31
    sub  x14, x14, x10          # 31 - lane
    slli x14, x14, 2
    SHLD x15, x14, 0            # read the mirrored slot

    add  x16, x1, x11
    sw   x15, 0(x16)

    ecall
