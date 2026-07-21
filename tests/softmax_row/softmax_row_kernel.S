    .option norvc

    .equ ROW_COLS, 32
    .equ OUTPUT_BASE, 0x00018000

    # SFU function IDs (spec sec 2.3.2 locked table).
    .equ EXP2NEG, 1

    # Input requant: the softmax numerator is exp(-delta) = 2^-(delta*log2e).
    # This bench treats one integer logit LSB as 1/32 of a natural-log unit
    # (matching the old exp(-delta/32) table it replaces), so the EXP2NEG input
    # in U5.11 is u = delta * log2e * 2^11 / 32 = delta * (log2e*64) = delta *
    # 92.33248. Implemented as a fixed-point multiply, round-to-nearest:
    #   REQUANT_MUL = round(92.33248 * 2^11) = 189097, shift 11.
    # (Matches tools/sfu_tablegen.py's accuracy-model requant recipe.)
    .equ REQUANT_MUL, 189097
    .equ REQUANT_SH, 11
    .equ REQUANT_RND, (1 << (REQUANT_SH - 1))   # 1024, fits the addi immediate

    # ---- custom-1 SFU op: rd <- f_fid(rs1), fid in imm12[3:0] (spec sec 2.3) --
    .macro SFU rd, rs1, fid
        .insn i 0x2b, 0x1, \rd, \rs1, \fid
    .endm

    .section .text
    .globl _start

_start:
    # x1 = logits base
    # x2 = row max base (host-precomputed per-row int max)
    # x3 = row reciprocal base (host-precomputed per-row RECIP_NORM word)
    # x4 = row count
    mv x18, x1
    mv x19, x2
    mv x20, x3
    mv x21, x4

    csrr x22, 0xC00
    csrr x23, 0xC02
    csrr x24, 0xC01

row_loop:
    bgeu x22, x21, done

    slli x5, x22, 5
    add x6, x18, x5

    slli x7, x22, 2
    add x8, x19, x7
    add x9, x20, x7

    lui x10, %hi(OUTPUT_BASE)
    addi x10, x10, %lo(OUTPUT_BASE)
    slli x11, x22, 7
    add x10, x10, x11

    lw x12, 0(x8)   # row max (int)
    lw x13, 0(x9)   # packed RECIP_NORM of the row sum = (es << 16) | mant

    add x14, x6, x24
    lb x15, 0(x14)  # logit for this lane
    sub x15, x12, x15               # delta = max - logit (>= 0)

    # requant delta -> U5.11 exponent magnitude u
    li x16, REQUANT_MUL
    mul x16, x15, x16
    addi x16, x16, REQUANT_RND
    srli x16, x16, REQUANT_SH

    SFU x16, x16, EXP2NEG           # x16 = e = 2^-(u/2^11) in Q0.16

    # Apply the row reciprocal via RECIP_NORM's (exponent, mantissa):
    # 1/s ~= mant / 2^(16+es), so p = e/s = e*mant / 2^(16+es); as Q0.15 probs
    # p_q15 = round(e*mant >> (1+es)). e*mant < 2^32 (one MUL), but the naive
    # rounding form (e*mant + (1<<es)) >> (es+1) can wrap u32 when e and mant
    # are both near 65535 (row sum just above a power of two). The form below
    # -- shift, then +1, then halve -- is bit-identical for every
    # non-overflowing input (floor((q+2^es)/2^(es+1)) == floor((floor(q/2^es)+1)/2))
    # and cannot overflow.
    srli x17, x13, 16              # es
    slli x28, x13, 16
    srli x28, x28, 16             # mant (low 16 bits)
    mul x16, x16, x28             # e * mant
    srl x16, x16, x17             # >> es
    addi x16, x16, 1              # + round half
    srli x16, x16, 1              # p in Q0.15, round-to-nearest

    slli x17, x24, 2
    add x17, x10, x17
    sw x16, 0(x17)

    add x22, x22, x23
    j row_loop

done:
    ecall
