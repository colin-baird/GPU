    .option norvc

    # copy_engine_smoke: end-to-end exercise of the asynchronous global->SMEM
    # copy engine (spec sec 2.7 ISA / sec 4.6.2 engine / sec 5.7 write-port
    # grant), through the full pipeline.
    #
    # The sequence is the canonical software contract from spec sec 5.7's
    # "Copy-engine ordering contract":
    #     CPSHAPE -> CPASYNC (LINEAR) -> CPSHAPE -> CPASYNC (TILE)
    #             -> CPWAIT 0 -> BARRIER -> SHLD readback -> global store
    # CPWAIT 0 is the producer-side drain ("every descriptor this warp
    # enqueued has landed in the scratchpad"); the BARRIER promotes that to
    # cross-warp visibility; the SHLDs then read what the engine wrote and the
    # SWs publish it for the host to check byte-for-byte.
    #
    # ARG0 (x1) = global source base G   (256 B, 128-B aligned, host-seeded)
    # ARG1 (x2) = SMEM destination for the LINEAR descriptor   (word aligned)
    # ARG2 (x3) = SMEM destination for the TILE descriptor     (256-B aligned)
    # ARG3 (x4) = global output base     (512 B: 256 LINEAR + 256 TILE)
    #
    # Descriptor 1 -- LINEAR: R=4 rows x L=64 B at stride S=64. Because S == L
    # the source is contiguous, so the destination region is byte-identical to
    # source[0..256).
    # Descriptor 2 -- TILE: R=16 rows x L=16 B at stride S=16 (again the same
    # contiguous 256 B). One group, one 256-B tile slot: source byte
    # (r, j) lands at D + ((r << 4) | j), then the self-keyed intra-tile XOR
    # swizzle `d ^= (d >> 4) & 0x70` (spec sec 2.2 / 2.7.2) permutes the rows
    # inside the tile. The host recomputes exactly that permutation.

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
    # ---- Descriptor 1: LINEAR, 4 rows x 64 B, stride 64 -------------------
    li   x5, 64                 # S = 64
    li   x6, 0x00040040         # pack(rows=4, row_bytes=64, mode=LINEAR)
    CPSHAPE x5, x6
    CPASYNC x1, x2

    # ---- Descriptor 2: TILE, 16 rows x 16 B, stride 16 --------------------
    # A later CPSHAPE does NOT retro-apply to the descriptor already enqueued
    # above (spec sec 2.7.1 snapshot rule) -- descriptor 1 keeps its 4x64
    # LINEAR shape.
    li   x7, 16                 # S = 16
    li   x8, 0x10100010         # pack(rows=16, row_bytes=16, mode=TILE)
    CPSHAPE x7, x8
    CPASYNC x1, x3

    # ---- Producer drain, then cross-warp visibility -----------------------
    CPWAIT 0
    BARRIER

    # ---- Read the scratchpad back and publish it --------------------------
    csrr x10, 0xC01             # lane_id
    slli x11, x10, 2            # lane_id * 4

    add  x12, x2, x11           # LINEAR region + lane*4
    SHLD x13, x12, 0
    SHLD x14, x12, 128

    add  x16, x3, x11           # TILE region + lane*4
    SHLD x17, x16, 0
    SHLD x18, x16, 128

    add  x15, x4, x11           # output + lane*4
    sw   x13, 0(x15)
    sw   x14, 128(x15)
    sw   x17, 256(x15)
    sw   x18, 384(x15)

    ecall
