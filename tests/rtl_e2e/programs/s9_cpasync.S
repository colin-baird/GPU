    .option norvc

    # s9_cpasync: the asynchronous global->SMEM copy engine driven by four
    # warps at once, through the canonical spec sec 5.7 ordering sequence
    #     CPSHAPE -> CPASYNC -> CPWAIT 0 -> BARRIER -> SHLD -> global store
    # CPWAIT 0 is the producer-side drain ("every descriptor this warp enqueued
    # has landed in the scratchpad"); the BARRIER promotes that to cross-warp
    # visibility; the SHLDs read what the engine wrote and the SWs publish it.
    #
    # ARG0 (x1) = global source base (1024 B, host-seeded; 128 B aligned)
    # ARG1 (x2) = global output base (512 B: 4 warps x 32 lanes x 4 B)
    #
    # Warp w copies the 256 B block at source + w*256 into its own scratchpad
    # region at w*1024, then republishes the first 32 words of it:
    #   out[w][lane] = source_word[w*64 + lane]
    #
    # Descriptor: LINEAR, R=4 rows x L=64 B at stride S=64. S == L makes the
    # source contiguous, so the destination region is byte-identical to
    # source[w*256 .. w*256 + 256). Legality (spec sec 2.7.2): R >= 1;
    # L >= 4 and L % 4 == 0; S % 4 == 0; G % 4 == 0; D % 4 == 0 for LINEAR;
    # and each row spans one 128 B cache line, far inside the
    # copy_engine_max_inflight line-buffer bound. A CPASYNC with no preceding
    # CPSHAPE sees R = L = 0 and panics (cause 0xB): the CPSHAPE is not optional.
    #
    # Both copy operands are read from lane 0 only, and all four instructions
    # require a full active mask -- there is no lane-conditional control flow
    # in this program.

    # ---- local .insn encodings (spec sec 2.4 / 2.5 / 2.7) ------------------
    .macro CPSHAPE rs1_stride, rs2_packed     # custom-2 funct3=0x5, S-type
        .insn s 0x5b, 0x5, \rs2_packed, 0(\rs1_stride)
    .endm
    .macro CPASYNC rs1_gsrc, rs2_sdst         # custom-2 funct3=0x4, S-type
        .insn s 0x5b, 0x4, \rs2_sdst, 0(\rs1_gsrc)
    .endm
    .macro CPWAIT n                           # custom-2 funct3=0x6, I-type
        .insn i 0x5b, 0x6, x0, x0, \n
    .endm
    .macro BARRIER                            # custom-2 funct3=0x0, I-type
        .insn i 0x5b, 0x0, x0, x0, 0
    .endm
    .macro SHLD rd, rs1, imm                  # custom-2 funct3=0x2, I-type
        .insn i 0x5b, 0x2, \rd, \rs1, \imm
    .endm

    .section .text
    .globl _start

_start:
    csrr x10, 0xC00             # warp_id
    csrr x11, 0xC01             # lane_id

    slli x12, x10, 8            # warp*256
    add  x13, x1, x12           # G = source + warp*256
    slli x14, x10, 10           # D = warp*1024 (this warp's scratchpad region)

    li   x15, 64                # S = 64
    li   x16, 0x00040040        # pack(rows=4, row_bytes=64, mode=LINEAR)
    CPSHAPE x15, x16
    CPASYNC x13, x14

    CPWAIT 0                    # this warp's descriptors have landed
    BARRIER                     # ... and that is now visible cross-warp

    slli x17, x11, 2            # lane*4
    add  x18, x14, x17
    SHLD x19, x18, 0

    slli x20, x10, 7            # warp*128
    add  x20, x20, x17
    add  x20, x2, x20
    sw   x19, 0(x20)

    ecall
