    .option norvc

    # s14_cpasync_wbstall: copy-engine TILE staging driven CONCURRENTLY with
    # heavy writeback contention, so the engine's row formatter primes its
    # buffer reads for a row across writeback-stall cycles.
    #
    # THE HAZARD THIS GUARDS. The formatter's lookahead register captures the
    # buffer read issued on the previous cycle. A machine that freezes
    # that capture on a writeback stall but leaves the buffer READ un-frozen
    # loses the datum on the frozen cycle and captures the FOLLOWING entry in
    # its place, so one bank-row group takes its words from the wrong
    # half-line: one 64 B slice of one descriptor row, staged to the right
    # address with the wrong bytes. Every quiet-machine copy test passes on
    # such a machine -- the window exists only when a writeback stall lands on
    # a priming cycle, which needs load traffic and staging at the same time.
    #
    # The stalls come from the load path: every warp runs a tight loop of
    # stride-128 global loads (each a miss retiring through the gather
    # buffer) interleaved with ALU ops holding reserved writeback slots, so
    # gather retirements preempt due fixed writebacks and the arbiter asserts
    # its combinational writeback stall repeatedly while descriptors are in
    # flight.
    #
    # ARG0 (x1) = global source base (16 KB, host-seeded, 128 B aligned). It
    #             is both the copy source and the load region -- both sides
    #             only read it, and sharing the lines raises transport
    #             contention between the engine's reads and the cache's.
    # ARG1 (x2) = result base: 16 KB of scratchpad readback followed by 1 KB
    #             of per-lane load accumulators.
    #
    # Each warp enqueues two TILE descriptors (R=16 rows, L=64 B, S=64) into
    # its own scratchpad regions, then all warps cooperatively republish the
    # whole 16 KB. Descriptor i covers source [ARG0 + i*1024, +1024) and lands
    # at scratchpad i*1024. L=64 with S=64 makes every row exactly one
    # bank-row group off one 128 B line, so the formatter primes once per row
    # -- sixteen priming windows per descriptor, which is what gives the stall
    # something to collide with.
    #
    # Legality (spec sec 2.7.2): R >= 1; L >= 4 and L % 4 == 0; S % 4 == 0;
    # G % 4 == 0; TILE needs L % 16 == 0 and D % 256 == 0; and each row spans
    # one 128 B line, far inside the copy_engine_max_inflight buffer bound.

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
    csrr x12, 0xC02             # num_warps
    slli x24, x11, 2            # lane*4

    li   x15, 64                # S = 64
    li   x16, 0x10100040        # pack(mode=TILE, rows=16, row_bytes=64)
    CPSHAPE x15, x16

    # ---- descriptor 0: index = warp -------------------------------------
    slli x8, x10, 10            # warp*1024
    add  x13, x1, x8            # G
    mv   x14, x8                # D = warp*1024
    CPASYNC x13, x14

    # ---- descriptor 1: index = num_warps + warp -------------------------
    add  x9, x12, x10           # i = nw + warp
    slli x8, x9, 10
    add  x13, x1, x8            # G
    mv   x14, x8                # D
    CPASYNC x13, x14

    # ---- writeback pressure, concurrent with both descriptors -----------
    li   x28, 0                 # load accumulator
    slli x9, x10, 11            # warp*2048
    add  x29, x1, x9
    add  x29, x29, x24          # per-warp, per-lane cursor
    li   x20, 0
    li   x21, 16                # iterations
1:
    bge  x20, x21, 2f
    slli x9, x20, 7             # stride 128 B: one line per step
    add  x9, x9, x29
    # Four independent misses in flight at once, then a dense run of ALU ops
    # that do NOT consume them: the gather buffer retires the loads while the
    # ALU stream holds reserved writeback slots, which is the collision that
    # makes the arbiter assert its writeback stall.
    lw   x30, 0(x9)
    lw   x31, 256(x9)
    lw   x5,  512(x9)
    lw   x6,  768(x9)
    addi x7, x20, 1
    xor  x7, x7, x20
    slli x7, x7, 1
    add  x7, x7, x20
    xor  x7, x7, x21
    slli x7, x7, 2
    add  x7, x7, x20
    xor  x7, x7, x24
    slli x7, x7, 1
    add  x7, x7, x21
    add  x28, x28, x7
    add  x28, x28, x30
    add  x28, x28, x31
    add  x28, x28, x5
    add  x28, x28, x6
    addi x20, x20, 1
    j    1b
2:

    CPWAIT 0                    # both of this warp's descriptors have landed
    BARRIER                     # ... and that is now visible cross-warp

    # ---- publish the accumulator so the miss traffic is not dead ---------
    li   x26, 16384
    add  x26, x26, x2
    slli x9, x10, 7             # warp*128
    add  x26, x26, x9
    add  x26, x26, x24
    sw   x28, 0(x26)

    # ---- publish all 16 KB of staged scratchpad -------------------------
    mv   x20, x10               # i = warp
    li   x21, 128               # 128 iterations x 128 B = 16 KB
3:
    bge  x20, x21, 4f
    slli x23, x20, 7
    add  x23, x23, x24
    SHLD x25, x23, 0
    add  x26, x2, x23
    sw   x25, 0(x26)
    add  x20, x20, x12
    j    3b
4:
    ecall
