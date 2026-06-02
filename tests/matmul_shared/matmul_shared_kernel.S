    .option norvc

    # ============================================================================
    # Standard 2D-blocked shared-memory matmul (INT8 x INT8 -> INT32).
    #
    # Companion to tests/matmul/matmul_kernel.S; same C = A * B contract and INT8
    # packing, but structured like a textbook optimized GPU GEMM:
    #
    #   * 2D shared-memory block tiling. The SM computes one BM x BN output block
    #     at a time. For each BK-slice of K it COOPERATIVELY stages an A-block
    #     (BM x BK) and a B-block (BK x BN) into the per-SM scratchpad, BARRIERs,
    #     and the inner product reads both operands from the scratchpad (SHLD).
    #     Both operands are therefore read from DRAM ~once per block instead of
    #     being re-fetched per tile, which is the DRAM-traffic win on the tiny
    #     (4 KB) L1.
    #
    #   * Register (accumulator-file) blocking. Each lane owns one output column
    #     and TM output rows, holding TM running sums in the accumulator file
    #     across the whole K loop (no per-K spill). This is the standard
    #     register-tiling that lifts arithmetic intensity over the staged tiles.
    #
    #   * Cooperative loading with warp-uniform control flow. All resident warps
    #     load the shared tiles together; every branch is warp-uniform (the SIMT
    #     model has no divergence handling), and per-lane work rides the address
    #     operands only.
    #
    #   * Conflict-free scratchpad access. The B read is per-lane stride-1
    #     (lane L -> column L -> bank L); the A read is a broadcast (column-
    #     independent), so both inner-loop shared reads are bank-conflict-free.
    #
    # NOTE on the accumulator file: the standard pattern keeps the running sums
    # resident in the accumulator file across the K loop, so it does NOT use the
    # SHLDA/SHSTA shared<->accumulator direct path (which exists for register-
    # pressure spilling). The accumulator file is used here purely as the register
    # tile, fed by VDOT8 and drained by MOV_A2G.
    #
    # Work assignment (all warps march the block loops in lockstep so the
    # cooperative staging + BARRIERs stay aligned):
    #   * BN = 32 columns per block -> lane L owns block column L.
    #   * BM = num_warps * TM rows per block -> warp w owns block rows
    #     [w*TM, w*TM + TM); lane L accumulates acc[0..TM-1] for those rows.
    #
    # Host-side validation (matmul_shared_bench.cpp) guarantees:
    #   N % 32 == 0,  K % BK == 0,  M % (num_warps*TM) == 0,
    #   and the scratchpad bound (BK/4)*(num_warps*TM + 32) <= 4096 words.
    #
    # Scratchpad layout (byte offsets):
    #   As region: [0,             BM*64)        BM rows x (BK/4) words, row stride 64 B
    #   Bs region: [BM*64, BM*64 + BK*BN)        (BK/4) rows x BN words, row stride 128 B
    #
    # B is laid out in memory K-chunk-major (Bp[kc][col] = B[4kc..4kc+3][col] at
    # b_base + (kc*N + col)*4); A is row-major packed (a_base + row*K + kc*4); C is
    # row-major INT32 (c_base + (row*N + col)*4). See matmul_shared_bench.cpp.
    # ============================================================================

    .equ TM, 8                       # output rows per lane (accumulators per lane)
    .equ BN, 32                      # output columns per block (= SIMT lane width)
    .equ BK, 64                      # K-block (reduction tile); BK/4 = 16 chunks
    .equ KCH, (BK / 4)               # packed K-chunks per K-block = 16
    .equ AS_ROW_STRIDE, (KCH * 4)    # As row stride in bytes = 64
    .equ BS_ROW_STRIDE, (BN * 4)     # Bs row stride in bytes = 128

    # custom-0 accumulator ops. The token in the rd position (VDOT8 / MOV_G2A) or
    # rs1 position (MOV_A2G) is an ACCUMULATOR INDEX (low 4 bits), written as `xN`
    # -> acc[N]; it does NOT name GPR xN.
    .macro VDOT8 acc, rs1, rs2       # acc[acc&0xF] += dot8(gpr[rs1], gpr[rs2])
        .insn r 0x0b, 0x0, 0x00, \acc, \rs1, \rs2
    .endm
    .macro MOV_G2A acc, rs1          # acc[acc&0xF] <- gpr[rs1]  (rs1=x0 zeros it)
        .insn r 0x0b, 0x0, 0x01, \acc, \rs1, x0
    .endm
    .macro MOV_A2G rd, acc           # gpr[rd] <- acc[acc&0xF]
        .insn r 0x0b, 0x0, 0x02, \rd, \acc, x0
    .endm

    # Shared-memory word access (GPRF <-> scratchpad) and all-warp barrier.
    .macro SHLD rd, rs1, imm         # gpr[rd]        <- shmem[rs1+imm]
        .insn i 0x5b, 0x2, \rd, \rs1, \imm
    .endm
    .macro SHST rs2, rs1, imm        # shmem[rs1+imm] <- gpr[rs2]
        .insn s 0x7b, 0x2, \rs2, \imm(\rs1)
    .endm
    .macro BARRIER                   # all resident warps synchronize
        .insn i 0x5b, 0x0, x0, x0, 0
    .endm

    .section .text
    .globl _start
_start:
    # Kernel args: x1=A_base, x2=B_base, x3=C_base, x4=M, x5=N, x6=K
    csrr x7, 0xC00            # x7 = warp_id (uniform within a warp)
    csrr x8, 0xC01           # x8 = lane_id
    csrr x9, 0xC02           # x9 = num_warps

    slli x16, x9, 3          # x16 = BM = num_warps*TM (TM=8)
    slli x13, x9, 9          # x13 = Bs_base bytes = BM*64 = num_warps*512
    slli x15, x7, 9          # x15 = warp As base = warp_id*TM*64 = warp_id*512
    slli x14, x9, 2          # x14 = BM/2 = num_warps*4 (As cooperative-stage bound)

    srli x10, x5, 5          # x10 = n_blocks = N / BN (BN=32)
    divu x11, x4, x16        # x11 = m_blocks = M / BM
    srli x12, x6, 6          # x12 = k_blocks = K / BK (BK=64)

    mv   x17, x0             # x17 = Rb = current block row base (0, += BM)
    mv   x18, x11            # x18 = m_block countdown

m_block_loop:
    mv   x19, x0             # x19 = Cb = current block col base (0, += BN)
    mv   x20, x10            # x20 = n_block countdown

n_block_loop:
    # ---- Zero the TM running sums for this output block ----
    MOV_G2A x0, x0
    MOV_G2A x1, x0
    MOV_G2A x2, x0
    MOV_G2A x3, x0
    MOV_G2A x4, x0
    MOV_G2A x5, x0
    MOV_G2A x6, x0
    MOV_G2A x7, x0
    # NOTE: x5 (N) and x6 (K) are accumulator-index tokens here (acc[5]/acc[6]),
    # not GPR reads, so N and K are untouched. x7 (warp_id) likewise: token = acc[7].

    mv   x21, x0             # x21 = kk = K byte offset (0, += BK)
    mv   x22, x12            # x22 = k_block countdown

k_block_loop:
    # ====================================================================
    # Cooperative staging of As (BM rows x BK) and Bs (BK x BN) into shmem.
    # Branch vars (blk) are warp-uniform; lane only feeds the address.
    # ====================================================================

    # ---- Stage As: 2 rows per warp-iteration (lanes 0..15 -> even row of the
    #      pair, lanes 16..31 -> odd row), so all 32 lanes copy a valid word.
    #      As word (rl, kc) <- A[Rb+rl][kk + 4*kc];  rl = 2*blk + (lane>>4),
    #      kc = lane & 15.  blk in [0, BM/2). ----
    mv   x23, x7             # x23 = blk = warp_id
    srli x24, x8, 4          # x24 = lane>>4 (0 or 1: which row of the pair)
    andi x25, x8, 15         # x25 = lane & 15 = kc within the K-block
    slli x26, x25, 2         # x26 = kc*4 (byte offset within a row)
stageA_loop:
    bgeu x23, x14, stageA_done
    slli x27, x23, 1         # 2*blk
    add  x27, x27, x24       # rl = 2*blk + (lane>>4)
    # global A address = a_base + (Rb+rl)*K + kk + kc*4
    add  x28, x17, x27       # Rb + rl
    mul  x28, x28, x6        # (Rb+rl)*K
    add  x28, x28, x1        # + a_base
    add  x28, x28, x21       # + kk
    add  x28, x28, x26       # + kc*4
    lw   x29, 0(x28)
    # shared As address = rl*64 + kc*4
    slli x30, x27, 6         # rl*64
    add  x30, x30, x26       # + kc*4
    SHST x29, x30, 0
    add  x23, x23, x9        # blk += num_warps
    j    stageA_loop
stageA_done:

    # ---- Stage Bs: one K-chunk row per warp-iteration; lane L copies column L.
    #      Bs word (kc, L) <- B[kk/4 + kc][Cb + L] at b_base+((kk/4+kc)*N+Cb+L)*4.
    #      blk = kc in [0, BK/4). ----
    srli x26, x21, 2         # x26 = kk/4 = base K-chunk index
    slli x24, x8, 2          # x24 = lane*4 (byte offset / column)
    li   x31, KCH            # x31 = BK/4 = 16 (stageB loop bound)
    mv   x23, x7             # blk = warp_id
stageB_loop:
    bgeu x23, x31, stageB_done
    add  x27, x26, x23       # kc_global = kk/4 + blk
    mul  x27, x27, x5        # kc_global * N
    add  x27, x27, x19       # + Cb
    slli x27, x27, 2         # *4 (word -> byte, plus the +lane*4 below)
    add  x28, x2, x27        # b_base + (kc_global*N + Cb)*4
    add  x28, x28, x24       # + lane*4
    lw   x29, 0(x28)
    # shared Bs address = Bs_base + blk*128 + lane*4
    slli x30, x23, 7         # blk*128
    add  x30, x30, x13       # + Bs_base
    add  x30, x30, x24       # + lane*4
    SHST x29, x30, 0
    add  x23, x23, x9        # blk += num_warps
    j    stageB_loop
stageB_done:
    BARRIER                  # all staged words visible before any read

    # ====================================================================
    # Inner product over this K-block's KCH chunks: acc[r] += A[r]*B (broadcast
    # A across lanes, per-lane B column).
    # ====================================================================
    slli x23, x8, 2          # x23 = lane*4
    add  x23, x23, x13       # bs_ptr = Bs_base + lane*4 (chunk 0)
    mv   x24, x15            # as_base = warp_as_base + kc*4 (chunk 0: kc=0)
    li   x25, KCH            # chunk countdown
chunk_loop:
    SHLD x26, x23, 0         # x26 = bword = Bs(kc, lane)  [per-lane column]
    SHLD x27, x24, 0;          VDOT8 x0, x27, x26   # acc[0] += A[row0]*B
    SHLD x27, x24, AS_ROW_STRIDE
    VDOT8 x1, x27, x26                                # acc[1] += A[row1]*B
    SHLD x27, x24, (2*AS_ROW_STRIDE)
    VDOT8 x2, x27, x26
    SHLD x27, x24, (3*AS_ROW_STRIDE)
    VDOT8 x3, x27, x26
    SHLD x27, x24, (4*AS_ROW_STRIDE)
    VDOT8 x4, x27, x26
    SHLD x27, x24, (5*AS_ROW_STRIDE)
    VDOT8 x5, x27, x26
    SHLD x27, x24, (6*AS_ROW_STRIDE)
    VDOT8 x6, x27, x26
    SHLD x27, x24, (7*AS_ROW_STRIDE)
    VDOT8 x7, x27, x26
    addi x23, x23, BS_ROW_STRIDE   # next Bs chunk (+128)
    addi x24, x24, 4               # next As chunk (kc*4 += 4)
    addi x25, x25, -1
    bnez x25, chunk_loop

    BARRIER                  # all warps done reading tiles before next staging

    addi x21, x21, BK        # kk += BK
    addi x22, x22, -1
    bnez x22, k_block_loop

    # ---- Write this block's TM x 1 results for each lane to C ----
    # C row = Rb + warp_id*TM + r ; column = Cb + lane.
    slli x23, x7, 3          # warp_id*TM
    add  x23, x23, x17       # + Rb  = first global row of this warp
    mul  x23, x23, x5        # * N
    add  x23, x23, x19       # + Cb
    add  x23, x23, x8        # + lane  = C word index of row r=0
    slli x23, x23, 2         # * 4 = byte offset
    add  x23, x23, x3        # + c_base = C store pointer (row r=0)
    slli x24, x5, 2          # x24 = N*4 = C row stride
    MOV_A2G x25, x0
    sw   x25, 0(x23)
    add  x23, x23, x24
    MOV_A2G x25, x1
    sw   x25, 0(x23)
    add  x23, x23, x24
    MOV_A2G x25, x2
    sw   x25, 0(x23)
    add  x23, x23, x24
    MOV_A2G x25, x3
    sw   x25, 0(x23)
    add  x23, x23, x24
    MOV_A2G x25, x4
    sw   x25, 0(x23)
    add  x23, x23, x24
    MOV_A2G x25, x5
    sw   x25, 0(x23)
    add  x23, x23, x24
    MOV_A2G x25, x6
    sw   x25, 0(x23)
    add  x23, x23, x24
    MOV_A2G x25, x7
    sw   x25, 0(x23)

    addi x19, x19, BN        # Cb += BN
    addi x20, x20, -1
    bnez x20, n_block_loop

    add  x17, x17, x16       # Rb += BM
    addi x18, x18, -1
    bnez x18, m_block_loop

    ecall
