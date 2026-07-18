    .option norvc

    # ============================================================================
    # Baseline tensor-core matmul: C[M x N] = A[M x K] . B[K x N], all row-major
    # INT8, INT32 accumulate, via the weight-stationary 16x16 systolic array
    # (TMMA). Companion to tests/matmul_shared/matmul_shared_kernel.S -- same
    # C = A * B contract and INT8 layout, kept as a separate A/B benchmark
    # target under tools/bench_compare.py.
    #
    # Because every TMMA operand must be staged through the shared-memory
    # scratchpad (SMEM is the tensor core's only input source, spec sec 5.7),
    # and because TMEM output rows are per-warp immediates rather than runtime
    # addresses (forcing exclusive per-warp ownership rather than the old
    # multi-warp cooperative block staging), this kernel's design converges
    # with matmul_shared's: both stage tiles through a private per-warp SMEM
    # region and both walk M/N/K identically. This is an expected consequence
    # of the tensor-core pivot, not an oversight -- see matmul_shared_kernel.S
    # for the fully commented design; this file mirrors it verbatim.
    #
    # Per-warp ownership (no cross-warp cooperation; see the TMEM-immediate trap
    # below). Warp w owns the 16-row band(s) [w*16, w*16+16), striding by
    # num_warps*16 across M. For each owned M-band, the warp walks N in 32-wide
    # super-tiles and, for each, reduces K in 16-wide tiles:
    #
    #   * LO/HI super-tile pairing (the epilog trap). A lone 16x16 tile's TMEMRD
    #     would leave lanes 16-31 with foreign data -- there is no lane masking,
    #     no divergence. So every output tile is a 16-row x 32-column super-tile:
    #     two N-adjacent 16x16 B tiles (columns n..n+16 and n+16..n+32)
    #     accumulated into the LO and HI halves of the SAME 16 TMEM rows. One
    #     TMEMRD per row then yields a full 32-wide output row -> one coalesced
    #     32-lane SW.
    #
    #   * Per-warp TMEM regions (immediate-only rows). TMMA/TMEMRD/TMEMZ take the
    #     TMEM row as a 12-bit IMMEDIATE, never a register -- it cannot be
    #     computed from warp_id at runtime. So this file branches ONCE on
    #     warp_id into one of MAX_WARPS (8) otherwise-identical code blocks
    #     (macro MM_BODY, instantiated per warp with its TMEM row baked in as a
    #     literal). Warp w's TMEM row base is w*16 (tmem_rows=128 = 8*16).
    #
    #   * Per-warp SMEM staging regions. Warp w stages at SMEM byte base w*2048
    #     (16 KB / 8 warps). Within that: A tile at +0 (256 B), B_lo tile at
    #     +256 (256 B), B_hi tile at +512 (256 B). Because each warp's region is
    #     disjoint, no BARRIER is needed anywhere in this kernel -- warps never
    #     observe each other's staged data.
    #
    #   * TWAIT before restaging (the SMEM WAR trap). TMMAs are async: a later
    #     SHST restaging the SAME buffer could -- in a narrow grant-handoff
    #     window -- land before an un-streamed TMMA has read it. So each K-tile
    #     iteration ENDS with the two TMMAs, and the NEXT iteration BEGINS with
    #     TWAIT before restaging (conservative until wait_group(N) exists). The
    #     final TMEMRD epilog needs no TWAIT -- TMEMRD auto-interlocks on the
    #     issuing warp's own outstanding-tensor counter in hardware.
    #
    # Tile staging (STAGE_TILE): a 16x16 INT8 row-major tile is copied from a
    # row-major global matrix (row stride S bytes) into a contiguous 256 B SMEM
    # tile via two 32-lane SHST passes (half=0 rows 0-7, half=8 rows 8-15). Lane
    # l covers tile row (half + l>>2), tile byte-in-row (l&3)*4: global word at
    # tile_origin + row*S + byte_in_row (LW), SHST to smem_dest + row*16 +
    # byte_in_row. Fully divergence-free: lane_id feeds addresses only.
    #
    # Host-side validation (matmul_bench.cpp) guarantees:
    #   N % 32 == 0,  K % 16 == 0,  M % (num_warps*16) == 0.
    # ============================================================================

    # ---- custom-0 tensor-core ops (spec sec 2.2/2.2.1) ----
    # TMMA.LO/HI a_smem, b_smem, row: tmem[row+i][half] += A[i][k]*B[k][j].
    # rs1 = a_base (activation SMEM byte base); the rd FIELD (not a GPRF write)
    # is read as b_base (weight SMEM byte base) via decode's rd-field-source mux.
    .macro TMMA_LO a_smem, b_smem, row
        .insn i 0x0b, 0x0, \b_smem, \a_smem, \row
    .endm
    .macro TMMA_HI a_smem, b_smem, row
        .insn i 0x0b, 0x1, \b_smem, \a_smem, \row
    .endm
    .macro TMEMRD rd, row          # gpr_lane_c[rd] <- tmem[row][c], real GPRF write
        .insn i 0x0b, 0x2, \rd, x0, \row
    .endm
    .macro TMEMZ row               # tmem[row][c] <- 0 for all c (full-row overwrite)
        .insn i 0x0b, 0x3, x0, x0, \row
    .endm
    .macro TWAIT                   # stall until this warp's outstanding-tensor counter == 0
        .insn i 0x0b, 0x4, x0, x0, 0
    .endm

    # ---- Shared-memory word access (GPRF <-> scratchpad, custom-2/custom-3) ----
    .macro SHST rs2, rs1, imm       # shmem[rs1+imm] <- gpr[rs2]
        .insn s 0x7b, 0x2, \rs2, \imm(\rs1)
    .endm

    # ---- Stage a 16x16 row-major INT8 tile from global (row stride = \stride
    #      bytes) into a contiguous 256 B SMEM tile at \dst. \row0/\col0 are
    #      the tile's origin (element indices; 1 byte/element so also byte
    #      offsets). \lh2 = lane_id>>2 (0..7), \bir = (lane_id&3)*4. Clobbers
    #      \s0, \s1, \s2. ----
    .macro STAGE_TILE dst, src, stride, row0, col0, lh2, bir, s0, s1, s2
        mul  \s0, \row0, \stride       # s0 = row0*stride
        add  \s0, \s0, \src
        add  \s0, \s0, \col0           # s0 = tile_origin (byte addr)
        mul  \s1, \lh2, \stride        # s1 = lane_hi2*stride (per-lane)
        add  \s1, \s1, \bir
        add  \s1, \s1, \s0             # s1 = global addr, half 0
        slli \s2, \lh2, 4              # s2 = lane_hi2*16
        add  \s2, \s2, \bir
        add  \s2, \s2, \dst            # s2 = smem addr, half 0
        lw   \s0, 0(\s1)
        SHST \s0, \s2, 0
        slli \s0, \stride, 3           # s0 = 8*stride
        add  \s1, \s1, \s0             # s1 = global addr, half 1 (rows +8)
        addi \s2, \s2, 128             # s2 = smem addr, half 1
        lw   \s0, 0(\s1)
        SHST \s0, \s2, 0
    .endm

    # ---- Per-warp compute body. \trow = warp*16 (both the TMEM row base and,
    #      not coincidentally, the initial M-row -- both use a 16-row unit). ----
    .macro MM_BODY trow
        li   x10, \trow                 # x10 = m_row (current M-band start)
m_loop\@:
        bgeu x10, x4, m_done\@          # x4 = M
        mv   x24, x0                    # x24 = n_col
n_loop\@:
        bgeu x24, x5, n_done\@          # x5 = N

        TMEMZ (\trow+0)
        TMEMZ (\trow+1)
        TMEMZ (\trow+2)
        TMEMZ (\trow+3)
        TMEMZ (\trow+4)
        TMEMZ (\trow+5)
        TMEMZ (\trow+6)
        TMEMZ (\trow+7)
        TMEMZ (\trow+8)
        TMEMZ (\trow+9)
        TMEMZ (\trow+10)
        TMEMZ (\trow+11)
        TMEMZ (\trow+12)
        TMEMZ (\trow+13)
        TMEMZ (\trow+14)
        TMEMZ (\trow+15)

        mv   x25, x0                    # x25 = kt (K-tile origin, element units)
k_loop\@:
        bgeu x25, x6, k_done\@          # x6 = K

        TWAIT                           # drain before restaging (no-op if idle)

        # A tile: A[m_row..+16][kt..+16], row stride K (x6)
        STAGE_TILE x17, x1, x6, x10, x25, x20, x21, x26, x27, x28
        # B_lo tile: B[kt..+16][n_col..+16], row stride N (x5)
        STAGE_TILE x18, x2, x5, x25, x24, x20, x21, x26, x27, x28
        # B_hi tile: B[kt..+16][n_col+16..+32]
        addi x29, x24, 16
        STAGE_TILE x19, x2, x5, x25, x29, x20, x21, x26, x27, x28

        TMMA_LO x17, x18, \trow
        TMMA_HI x17, x19, \trow

        addi x25, x25, 16
        j    k_loop\@
k_done\@:

        # Epilog: 16 x (TMEMRD + coalesced 32-lane SW), stride N (x23).
        mul  x30, x10, x5               # m_row * N
        add  x30, x30, x24               # + n_col
        add  x30, x30, x8                # + lane
        slli x30, x30, 2                 # * 4 (bytes)
        add  x30, x30, x3                # + c_base
        TMEMRD x31, (\trow+0)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+1)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+2)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+3)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+4)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+5)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+6)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+7)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+8)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+9)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+10)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+11)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+12)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+13)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+14)
        sw   x31, 0(x30)
        add  x30, x30, x23
        TMEMRD x31, (\trow+15)
        sw   x31, 0(x30)

        addi x24, x24, 32
        j    n_loop\@
n_done\@:
        add  x10, x10, x15               # m_row += num_warps*16
        j    m_loop\@
m_done\@:
    .endm

    .section .text
    .globl _start
_start:
    # Kernel args: x1=A_base, x2=B_base, x3=C_base, x4=M, x5=N, x6=K
    csrr x7, 0xC00            # x7 = warp_id
    csrr x8, 0xC01            # x8 = lane_id
    csrr x9, 0xC02            # x9 = num_warps

    # Warp-independent derived values, computed once before the dispatch.
    slli x15, x9, 4            # x15 = num_warps*16 (M-band stride)
    slli x16, x7, 11           # x16 = warp_smem_base = warp_id*2048
    mv   x17, x16               # x17 = a_tile_smem   = warp_smem_base + 0
    addi x18, x16, 256          # x18 = blo_tile_smem = warp_smem_base + 256
    addi x19, x16, 512          # x19 = bhi_tile_smem = warp_smem_base + 512
    srli x20, x8, 2             # x20 = lane_hi2 = lane_id>>2
    andi x21, x8, 3
    slli x21, x21, 2            # x21 = byte_in_row = (lane_id&3)*4
    slli x23, x5, 2             # x23 = c_row_stride = N*4

    # Branch once on warp_id into one of 8 otherwise-identical bodies (the TMEM
    # row is an immediate and cannot be computed from warp_id at runtime).
    beq  x7, x0, case0
    li   x11, 1
    beq  x7, x11, case1
    li   x11, 2
    beq  x7, x11, case2
    li   x11, 3
    beq  x7, x11, case3
    li   x11, 4
    beq  x7, x11, case4
    li   x11, 5
    beq  x7, x11, case5
    li   x11, 6
    beq  x7, x11, case6
    j    case7

case0:  MM_BODY 0
        j done
case1:  MM_BODY 16
        j done
case2:  MM_BODY 32
        j done
case3:  MM_BODY 48
        j done
case4:  MM_BODY 64
        j done
case5:  MM_BODY 80
        j done
case6:  MM_BODY 96
        j done
case7:  MM_BODY 112

done:
    ecall
