    .option norvc

    .equ INPUT_BYTES, 128
    .equ INPUT_WORDS, (INPUT_BYTES / 4)
    .equ TILE_OUTPUTS, 32
    .equ TILE_STRIDE_BYTES, (INPUT_WORDS * TILE_OUTPUTS * 4)
    .equ OUTPUT_STRIDE_BYTES, 4
    .equ CHUNK_ITERATIONS, (INPUT_WORDS / 4)
    .equ ACTIVATION_BASE, 512

    # custom-0 (opcode 0x0b, funct3 0x0). VDOT8 accumulates a packed INT8
    # dot-product into a dedicated 16-entry per-lane ACCUMULATOR file, NOT a
    # GPR. For VDOT8/MOV_G2A the rd-position register token is an ACCUMULATOR
    # INDEX (only its low 4 bits select acc[0..15]); for MOV_A2G the
    # rs1-position token is the accumulator index. `.insn r` only accepts
    # register tokens, so accumulator index N is written as the token `xN`
    # (e.g. x0 -> acc[0]). `VDOT8 x0, ...` does NOT clobber GPR x0.
    #
    # This kernel uses a single accumulator: acc[0]. The readout GPR is x12.
    .macro VDOT8 acc, rs1, rs2       # acc[acc&0xF] += dot8(gpr[rs1], gpr[rs2])
        .insn r 0x0b, 0x0, 0x00, \acc, \rs1, \rs2
    .endm
    .macro MOV_G2A acc, rs1          # acc[acc&0xF] <- gpr[rs1]  (rs1=x0 zeros it)
        .insn r 0x0b, 0x0, 0x01, \acc, \rs1, x0
    .endm
    .macro MOV_A2G rd, acc           # gpr[rd] <- acc[acc&0xF]
        .insn r 0x0b, 0x0, 0x02, \rd, \acc, x0
    .endm

    .macro TLOOKUP rd, rs1, imm
        .insn i 0x2b, 0x0, \rd, \rs1, \imm
    .endm

    .section .text
    .globl _start

_start:
    # x1 = input base
    # x2 = packed weight tile base
    # x3 = output base
    # x4 = output count
    mv x18, x1
    mv x19, x2
    mv x20, x3
    mv x21, x4

    csrr x22, 0xC00
    csrr x23, 0xC01
    csrr x24, 0xC02

    # output_index = warp_id * 32 + lane_id
    slli x5, x22, 5
    add x5, x5, x23
    bgeu x5, x21, done

    # input pointer is shared by the warp
    mv x13, x18

    # Each warp owns one 32-output tile.
    slli x7, x22, 12
    add x9, x19, x7
    slli x27, x23, 2
    add x15, x9, x27

    # Output pointer for this lane.
    slli x10, x5, 2
    add x10, x20, x10

    MOV_G2A x0, x0           # acc[0] = 0  (token is accumulator index, not GPR)
    addi x16, x0, CHUNK_ITERATIONS

k_loop:
    lw x5, 0(x13)
    lw x17, 0(x15)
    VDOT8 x0, x5, x17        # acc[0] += dot8

    lw x5, 4(x13)
    lw x17, 128(x15)
    VDOT8 x0, x5, x17        # acc[0] += dot8

    lw x5, 8(x13)
    lw x17, 256(x15)
    VDOT8 x0, x5, x17        # acc[0] += dot8

    lw x5, 12(x13)
    lw x17, 384(x15)
    VDOT8 x0, x5, x17        # acc[0] += dot8

    addi x13, x13, 16
    addi x15, x15, 512
    addi x16, x16, -1
    bnez x16, k_loop

    # Read the accumulator out to x12 (rs1-position token is the accumulator
    # index), then quantize into the 0..255 range used by the SiLU table.
    MOV_A2G x12, x0          # x12 <- acc[0]
    srai x13, x12, 5
    addi x13, x13, 128
    TLOOKUP x14, x13, ACTIVATION_BASE
    sw x14, 0(x10)

done:
    ecall
