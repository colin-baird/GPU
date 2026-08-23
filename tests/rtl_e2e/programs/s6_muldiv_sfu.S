    .option norvc

    # s6_muldiv_sfu: every RV32M form plus four SFU functions, on lane-varying
    # operands, in one straight-line body. This is the long-latency-unit sweep:
    # the pipelined multiplier (all four product halves), the iterative divider
    # (all four quotient/remainder forms), and the PWL evaluator, each writing a
    # distinct word so a unit that returned another unit's result, or the same
    # lane's result for every lane, shows up in the dump.
    #
    # ARG0 (x1) = output base (1536 B: 32 lanes x 12 words, lane slice at lane*48)
    #
    # Operands (lane-varying, both signs, divisor never zero):
    #   a = 0x5A5A55A5 ^ (lane << 27)      # bit 31 flips at lane 16 -> sign varies
    #   b = lane*8 - 60                    # -60 .. 188, never 0 (60 % 8 != 0)
    # The RV32M DIV overflow corner (INT32_MIN / -1) is unreachable: b = -1 would
    # need lane*8 == 59.
    #
    # Lane slice, in order:
    #   +0  MUL     +4  MULH    +8  MULHSU  +12 MULHU
    #   +16 DIV     +20 DIVU    +24 REM     +28 REMU
    #   +32 RECIP(lane+1)       +36 RSQRT(lane+1)
    #   +40 EXP2NEG(lane/16 in U5.11)   +44 SIN(lane/32 turns in Q0.16)
    #
    # The four SFU inputs are chosen so lane 0 and lane 8 land on the spec
    # sec 2.3.1 saturation anchors: RECIP(1) = RSQRT(1) = 0x7fff8000,
    # EXP2NEG(0) = 65535, SIN(1/4 turn) = +16384. RECIP and RSQRT require a
    # u32 input >= 1, which lane+1 guarantees.

    # SFU function IDs (spec sec 2.3.2 locked table).
    .equ EXP2NEG, 1
    .equ RECIP,   2
    .equ RSQRT,   3
    .equ SIN,     9

    # ---- custom-1 SFU op: rd <- f_fid(rs1), fid in imm12[3:0] (spec sec 2.3) --
    .macro SFU rd, rs1, fid
        .insn i 0x2b, 0x1, \rd, \rs1, \fid
    .endm

    .section .text
    .globl _start

_start:
    csrr x10, 0xC01             # lane_id

    li   x11, 0x5A5A55A5
    slli x12, x10, 27
    xor  x11, x11, x12          # a

    slli x13, x10, 3
    addi x13, x13, -60          # b

    # ---- RV32M: all eight forms ------------------------------------------
    mul    x14, x11, x13
    mulh   x15, x11, x13
    mulhsu x16, x11, x13
    mulhu  x17, x11, x13
    div    x18, x11, x13
    divu   x19, x11, x13
    rem    x20, x11, x13
    remu   x21, x11, x13

    # ---- SFU: four functions, each hitting a locked anchor on some lane ----
    addi x22, x10, 1            # u32 >= 1
    SFU  x23, x22, RECIP
    SFU  x24, x22, RSQRT
    slli x25, x10, 7            # lane/16 in U5.11
    SFU  x26, x25, EXP2NEG
    slli x27, x10, 11           # lane/32 turns in Q0.16
    SFU  x28, x27, SIN

    # ---- publish the 12-word lane slice at lane*48 ------------------------
    slli x29, x10, 5
    slli x30, x10, 4
    add  x29, x29, x30          # lane*48
    add  x29, x1, x29

    sw   x14, 0(x29)
    sw   x15, 4(x29)
    sw   x16, 8(x29)
    sw   x17, 12(x29)
    sw   x18, 16(x29)
    sw   x19, 20(x29)
    sw   x20, 24(x29)
    sw   x21, 28(x29)
    sw   x23, 32(x29)
    sw   x24, 36(x29)
    sw   x26, 40(x29)
    sw   x28, 44(x29)

    ecall
