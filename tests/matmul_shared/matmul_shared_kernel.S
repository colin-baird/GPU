    .option norvc

    # ============================================================================
    # Shared-memory cooperative matmul (INT8 x INT8 -> INT32), DRAM-traffic-aware.
    #
    # Companion to tests/matmul/matmul_kernel.S. Same C = A * B contract, same
    # operand packing and tile layout, same VDOT8 accumulate. The difference is
    # how the B operand reaches the VDOT8 units:
    #
    #   * Baseline kernel: every (m_block, n_tile) re-loads its B-tile from global
    #     memory. With a 4 KB L1 the B-tile (K*32 bytes) does not fit, so B is
    #     re-fetched from DRAM on essentially every tile-iteration -- B dominates
    #     DRAM read traffic ~8:1 over A.
    #
    #   * This kernel: all resident warps COOPERATIVELY stage each n_tile's B-tile
    #     into the per-SM shared scratchpad (SHST) exactly once, BARRIER, then each
    #     warp reads B from the scratchpad (SHLD) while computing its OWN disjoint
    #     output rows. B therefore hits DRAM once per n_tile instead of once per
    #     (m_block, n_tile) -- a large reduction in external reads on DRAM-bound
    #     shapes. As a side effect B no longer thrashes the L1, so the broadcast A
    #     loads stop being evicted.
    #
    # Accumulator <-> scratchpad direct path: after the first half of the K loop
    # each row-group checkpoints its 4 partial sums to the scratchpad with SHSTA
    # and reloads them with SHLDA before the second half. This exercises the
    # SHLDA/SHSTA direct path (spec 2.4 / 5.7) on live partial sums without a GPRF
    # round-trip. (With M_TILE=4 the partials also fit in the accumulator file, so
    # the checkpoint is a faithful demonstration of the path rather than a
    # capacity-forced spill; the DRAM win comes from the cooperative B-staging.)
    #
    # Work assignment (all warps march the n_tile loop in lockstep so the
    # cooperative staging + BARRIERs stay aligned):
    #   * lane L within a warp owns output column (n_tile*32 + L).
    #   * warp w owns rows { w*M_TILE + g*(num_warps*M_TILE) + i } for
    #     g in [0, R), i in [0, M_TILE).  R = M / (num_warps*M_TILE).
    #
    # Host-side validation (matmul_shared_bench.cpp) guarantees:
    #   N % 32 == 0,  K % 16 == 0,  M % (num_warps*M_TILE) == 0,  R >= 1,
    #   and the scratchpad capacity bound  K + 16*num_warps <= 512
    #   (B-region = K*32 bytes, partials = num_warps*512 bytes, scratchpad 16 KB).
    #
    # Scratchpad layout (byte offsets):
    #   [0,            K*32)              B-tile staging region (contiguous copy)
    #   [K*32, K*32 + num_warps*512)      per-(warp,lane) partial-sum checkpoint
    #                                     slots: 4 words per lane.
    # ============================================================================

    .ifndef MATMUL_M_TILE
    .equ MATMUL_M_TILE, 4
    .endif
    .equ MATMUL_TILE_COLS, 32                          # SIMT lane width (HW constant)

    # custom-0 (opcode 0x0b, funct3 0x0). The token in the rd position (VDOT8 /
    # MOV_G2A) or rs1 position (MOV_A2G) is an ACCUMULATOR INDEX (low 4 bits),
    # written as `xN` -> acc[N]; it does NOT name GPR xN.
    .macro VDOT8 acc, rs1, rs2       # acc[acc&0xF] += dot8(gpr[rs1], gpr[rs2])
        .insn r 0x0b, 0x0, 0x00, \acc, \rs1, \rs2
    .endm
    .macro MOV_G2A acc, rs1          # acc[acc&0xF] <- gpr[rs1]  (rs1=x0 zeros it)
        .insn r 0x0b, 0x0, 0x01, \acc, \rs1, x0
    .endm
    .macro MOV_A2G rd, acc           # gpr[rd] <- acc[acc&0xF]
        .insn r 0x0b, 0x0, 0x02, \rd, \acc, x0
    .endm

    # Shared-memory access. SHLD/SHST move words between GPRF and scratchpad;
    # SHLDA/SHSTA move words between the ACCUMULATOR file and scratchpad (the
    # acc index rides the rd / rs2 field). Addressing is always rs1 + imm (GPR).
    .macro SHLD rd, rs1, imm         # gpr[rd]            <- shmem[rs1+imm]
        .insn i 0x5b, 0x2, \rd, \rs1, \imm
    .endm
    .macro SHST rs2, rs1, imm        # shmem[rs1+imm]     <- gpr[rs2]
        .insn s 0x7b, 0x2, \rs2, \imm(\rs1)
    .endm
    .macro SHLDA acc, rs1, imm       # acc[acc&0xF]       <- shmem[rs1+imm]
        .insn i 0x5b, 0x3, \acc, \rs1, \imm
    .endm
    .macro SHSTA acc, rs1, imm       # shmem[rs1+imm]     <- acc[acc&0xF]
        .insn s 0x7b, 0x3, \acc, \imm(\rs1)
    .endm
    .macro BARRIER                   # all-warp synchronization (functional no-op)
        .insn i 0x5b, 0x0, x0, x0, 0
    .endm

    .section .text
    .globl _start
_start:
    # Kernel args: x1=A_base, x2=B_base, x3=C_base, x4=M, x5=N, x6=K
    csrr x7, 0xC00            # x7 = warp_id   (uniform within a warp)
    csrr x8, 0xC01            # x8 = lane_id
    csrr x9, 0xC02            # x9 = num_warps

    srli x10, x6, 2           # x10 = chunks = K/4 (B-chunks / A-chunks)
    slli x14, x6, 5           # x14 = K*32 = B-region bytes = B tile stride = part_base

    # ppbase (x15) = per-(warp,lane) checkpoint slot base = part_base + tid*16,
    # tid = warp_id*32 + lane_id, 4 words (16 bytes) of partial-sum slots per lane.
    slli x11, x7, 5           # warp_id*32
    add  x11, x11, x8         # tid
    slli x11, x11, 4          # tid*16
    add  x15, x14, x11        # x15 = ppbase

    srli x16, x5, 5           # x16 = n_tiles = N/32
    slli x17, x5, 2           # x17 = N*4 = C row stride (bytes)

    slli x11, x9, 2           # x11 = num_warps*M_TILE (M_TILE=4) = group row stride
    divu x18, x4, x11         # x18 = R = M / (num_warps*M_TILE)
    mul  x19, x11, x6         # x19 = A group base increment = (num_warps*M_TILE)*K
    mul  x20, x11, x17        # x20 = C group base increment = (num_warps*M_TILE)*N*4

    li   x21, 0               # x21 = n_tile index
    mv   x22, x2              # x22 = current B-tile global base (advances by x14)
    slli x23, x8, 2           # x23 = ccol_byte = (n_tile*32 + lane)*4, init lane*4

nt_loop:
    # ---- Cooperative staging: copy this n_tile's B-tile into scratchpad ----
    # Warp-uniform loop over 32-word blocks: warp w handles blocks w, w+W, ...
    # lane L copies one word per block, so a warp's 32 lanes copy 32 contiguous
    # words (one coalesced 128-byte line) per iteration. Branch is on b*128
    # (uniform across lanes); the per-lane byte offset adds lane*4 for addressing.
    mv   x24, x7              # x24 = block index b = warp_id
    slli x5,  x8, 2           # x5  = lane*4 (per-lane offset; N no longer needed)
stage_loop:
    slli x11, x24, 7          # x11 = b*128 (uniform)
    bgeu x11, x14, stage_done # done when block passes the B-region
    add  x12, x11, x5         # x12 = b*128 + lane*4 = per-lane byte offset
    add  x25, x22, x12        # src = B_tile_global + offset
    lw   x4,  0(x25)
    SHST x4,  x12, 0          # shmem[offset] = B word
    add  x24, x24, x9         # b += num_warps
    j    stage_loop
stage_done:
    BARRIER                   # all B writes visible before any warp reads

    # ---- Compute: this warp's R row-groups against the staged B-tile ----
    slli x11, x7, 2           # base_row = warp_id*M_TILE
    mul  x12, x11, x6         # base_row*K
    add  x25, x1, x12         # x25 = A group base = A_base + base_row*K
    mul  x12, x11, x17        # base_row*(N*4)
    add  x26, x3, x12
    add  x26, x26, x23        # x26 = C out = C_base + base_row*N*4 + ccol_byte
    mv   x24, x18             # x24 = row-group countdown = R

group_loop:
    mv   x27, x25             # x27 = A row 0 pointer
    add  x28, x27, x6         # x28 = A row 1 pointer
    add  x29, x28, x6         # x29 = A row 2 pointer
    add  x30, x29, x6         # x30 = A row 3 pointer
    slli x31, x8, 2           # x31 = B scratchpad pointer = lane*4 (chunk 0)

    MOV_G2A x0, x0            # acc[0] = 0  (row 0)
    MOV_G2A x1, x0            # acc[1] = 0  (row 1)
    MOV_G2A x2, x0            # acc[2] = 0  (row 2)
    MOV_G2A x3, x0            # acc[3] = 0  (row 3)

    # ---- First half of the K loop ----
    srli x13, x10, 1          # x13 = half = chunks/2
half1_loop:
    SHLD x4, x31, 0           # x4 = B word for this lane's column, this chunk
    lw   x5, 0(x27); VDOT8 x0, x5, x4
    lw   x5, 0(x28); VDOT8 x1, x5, x4
    lw   x5, 0(x29); VDOT8 x2, x5, x4
    lw   x5, 0(x30); VDOT8 x3, x5, x4
    addi x27, x27, 4
    addi x28, x28, 4
    addi x29, x29, 4
    addi x30, x30, 4
    addi x31, x31, 128        # next B chunk = +32 words
    addi x13, x13, -1
    bnez x13, half1_loop

    # ---- Checkpoint partial sums through the scratchpad (SHSTA/SHLDA) ----
    SHSTA x0, x15, 0          # shmem[ppbase+0]  <- acc[0]
    SHSTA x1, x15, 4          # shmem[ppbase+4]  <- acc[1]
    SHSTA x2, x15, 8          # shmem[ppbase+8]  <- acc[2]
    SHSTA x3, x15, 12         # shmem[ppbase+12] <- acc[3]
    SHLDA x0, x15, 0          # acc[0] <- shmem[ppbase+0]
    SHLDA x1, x15, 4          # acc[1] <- shmem[ppbase+4]
    SHLDA x2, x15, 8          # acc[2] <- shmem[ppbase+8]
    SHLDA x3, x15, 12         # acc[3] <- shmem[ppbase+12]

    # ---- Second half of the K loop ----
    srli x11, x10, 1
    sub  x13, x10, x11        # x13 = chunks - half (remaining chunks)
half2_loop:
    SHLD x4, x31, 0
    lw   x5, 0(x27); VDOT8 x0, x5, x4
    lw   x5, 0(x28); VDOT8 x1, x5, x4
    lw   x5, 0(x29); VDOT8 x2, x5, x4
    lw   x5, 0(x30); VDOT8 x3, x5, x4
    addi x27, x27, 4
    addi x28, x28, 4
    addi x29, x29, 4
    addi x30, x30, 4
    addi x31, x31, 128
    addi x13, x13, -1
    bnez x13, half2_loop

    # ---- Write the four row results to C[(base_row+i), (n_tile*32 + lane)] ----
    MOV_A2G x5, x0
    sw   x5, 0(x26)
    add  x13, x26, x17
    MOV_A2G x5, x1
    sw   x5, 0(x13)
    add  x13, x13, x17
    MOV_A2G x5, x2
    sw   x5, 0(x13)
    add  x13, x13, x17
    MOV_A2G x5, x3
    sw   x5, 0(x13)

    add  x25, x25, x19        # advance A group base
    add  x26, x26, x20        # advance C out base
    addi x24, x24, -1
    bnez x24, group_loop

    BARRIER                   # all warps done reading B before next n_tile overwrites

    add  x22, x22, x14        # next B-tile global base
    addi x23, x23, 128        # ccol_byte += 32 columns * 4 bytes
    addi x21, x21, 1
    bltu x21, x16, nt_loop

    ecall
