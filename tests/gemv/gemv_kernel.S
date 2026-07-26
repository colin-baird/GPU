    .option norvc

    # ============================================================================
    # Tensor-core GEMV: y[row] = sum_k W[row][k] * x[k], via the weight-stationary
    # 16x16 systolic array (TMMA). Each warp produces 32 output rows (one LO/HI
    # TMEM row pair) reducing K=256 in sixteen 16-wide tiles.
    #
    # GEMV maps onto the tensor core by forcing the activation tile's row
    # dimension down to 1: for k-tile kt, the A tile is
    #   A[0][k] = x[kt*16 + k]   (row 0, the only nonzero row)
    #   A[i][k] = 0              for i in 1..15
    # so tmem[row+0][j] = sum_k A[0][k]*B[k][j] = sum_k x[kt*16+k]*B[k][j]. Setting
    # B[k][j] = W[warp_out_base+j][kt*16+k] (i.e. B is W^T, tiled) makes
    # tmem[row+0][j] accumulate y[warp_out_base+j] across all 16 k-tiles. Only
    # TMEM row+0 is ever read (rows +1..+15 of the super-tile are wasted array
    # capacity) -- an accepted v1 GEMV inefficiency: N=1 against the tensor
    # core's fixed 16-row tiles wastes 15/16 of the array (spec sec 9.1).
    #
    #   * Per-warp TMEM/SMEM regions: identical convention to
    #     matmul_shared_kernel.S -- warp w's TMEM row base is w*16 (only row+0
    #     used), and its SMEM staging region is byte base w*2048 (A tile at +0,
    #     B_lo at +256, B_hi at +512), all baked as immediates via the MM_BODY-
    #     style per-warp macro dispatch (TMEM rows cannot be computed from
    #     warp_id at runtime).
    #
    #   * B (W^T) tiles are pre-packed by the host in "kernel-friendly" order:
    #     for warp w, k-tile kt (0..15), half h (0=LO,1=HI), a contiguous 256 B
    #     row-major 16x16 tile at b_base + ((w*16+kt)*2+h)*256, holding
    #     tile[k_local][j_local] = W[w*32 + h*16 + j_local][kt*16 + k_local].
    #     Being contiguous, staging it is a straight 64-word copy (COPY_TILE256)
    #     -- no row/stride decomposition needed, unlike the general STAGE_TILE
    #     used by matmul/matmul_shared. See gemv_bench.cpp's load_matrix.
    #
    #   * The A tile (x, mostly zero) is staged branchlessly: lane l's row is
    #     (half + l>>2); only row 0 (half=0, l>>2==0, i.e. lanes 0-3) is
    #     nonzero, so those 4 lanes load a packed word of x while every other
    #     lane's masked value (and all of half 1) is forced to 0 -- see
    #     GEMV_STAGE_A.
    #
    #   * TWAIT before restaging (the SMEM WAR trap): each k-tile iteration ends
    #     with the two TMMAs, and the next iteration begins with TWAIT before
    #     restaging (conservative until wait_group(N) exists; see
    #     matmul_shared_kernel.S for the full rationale). The final TMEMRD
    #     epilog gets its OWN TWAIT: the readback drain is software's
    #     obligation (the last k-tile's TMMAs are still in flight when the
    #     loop exits).
    #
    # Host-side validation (gemv_bench.cpp) guarantees rows = num_warps*32,
    # K = 256 fixed.
    # ============================================================================

    .equ K_TILES, 16                 # K=256 / 16 per tile

    # Tensor-core .insn encodings + SHST (+ STAGE_TILE, unused here) live in the
    # shared file (single source of truth across the four bench kernels).
#include "tensor_isa_macros.inc"

    # ---- Stage the mostly-zero A tile for k-tile \kt (tile index, 0..15):
    #      row (\lh2's half) 0 holds x[kt*16..kt*16+16), all other rows are
    #      zero. \lh2 = lane_id>>2, \bir = (lane_id&3)*4. Clobbers \s0,\s1,\s2.
    #      The intra-tile row swizzle (spec 2.2) is the IDENTITY here: \dst =
    #      warp*2048 gives T = (dst>>8)&7 = 0, so plain row-major addresses
    #      are already the swizzled ones. ----
    .macro GEMV_STAGE_A dst, xbase, kt, lh2, bir, s0, s1, s2
        slli \s0, \kt, 4                # kt*16 = byte offset of this tile in x_packed
        add  \s0, \s0, \bir              # + (lane&3)*4
        add  \s0, \s0, \xbase
        lw   \s1, 0(\s0)                 # raw packed x word (only meaningful for lh2==0)
        sltiu \s2, \lh2, 1               # 1 if lane_hi2==0 (row 0 of half 0) else 0
        neg  \s2, \s2                    # all-ones mask or 0
        and  \s1, \s1, \s2               # masked value
        slli \s0, \lh2, 4                # smem addr half 0 = dst + lane_hi2*16 + bir
        add  \s0, \s0, \bir
        add  \s0, \s0, \dst
        SHST \s1, \s0, 0
        addi \s0, \s0, 128               # half 1 (rows 8-15): always zero
        SHST x0, \s0, 0
    .endm

    # ---- Copy a contiguous pre-packed row-major 256 B (64-word) tile from
    #      \src to \dst via two 32-lane passes (lane l -> word l, then word
    #      l+32), applying the intra-tile XOR row swizzle (spec 2.2) on the
    #      destination. \lane4 = lane_id*4. Clobbers \s0,\s1,\s2. ----
    .macro COPY_TILE256 dst, src, lane4, s0, s1, s2
        srli \s2, \dst, 4
        andi \s2, \s2, 0x70             # intra-tile row swizzle key (spec 2.2)
        add  \s0, \src, \lane4
        lw   \s1, 0(\s0)
        add  \s0, \dst, \lane4
        xor  \s0, \s0, \s2
        SHST \s1, \s0, 0
        add  \s0, \src, \lane4
        lw   \s1, 128(\s0)
        add  \s0, \dst, \lane4
        xor  \s0, \s0, \s2
        SHST \s1, \s0, 128
    .endm

    # ---- Per-warp compute body. \trow = warp*16 (TMEM row base; only row+0 is
    #      used). B_lo tiles for this warp start at b_base + trow*512 (=
    #      warp*16*512 = warp*8192, matching the host's tile-index formula). ----
    .macro GEMV_BODY trow
        li   x17, 0                      # kt_idx = 0..15 (k-tile index)
        li   x23, (\trow*512)
        add  x23, x23, x1                # x23 = running B_lo tile ptr
        TMEMZ \trow
        li   x25, K_TILES
k_loop\@:
        TWAIT                            # drain before restaging (no-op if idle)

        GEMV_STAGE_A x11, x2, x17, x14, x15, x18, x19, x20
        COPY_TILE256 x12, x23, x16, x21, x22, x18
        addi x24, x23, 256
        COPY_TILE256 x13, x24, x16, x21, x22, x18

        TMMA_LO x11, x12, \trow
        TMMA_HI x11, x13, \trow

        addi x17, x17, 1
        addi x23, x23, 512
        addi x25, x25, -1
        bnez x25, k_loop\@

        TWAIT                             # readback drain (software obligation)
        TMEMRD x26, \trow                 # x26 = 32 y-values, lane c = output col c
        li   x27, (\trow*8)               # (trow/16)*32*4 = trow*8 = warp*128 byte offset
        add  x27, x27, x3
        add  x27, x27, x16                # + lane*4
        sw   x26, 0(x27)
    .endm

    .section .text
    .globl _start
_start:
    # Kernel args: x1=b_base (W^T tiles), x2=vec_base (packed x), x3=out_base,
    # x4=rows (= num_warps*32; unused -- every resident warp always owns
    # exactly one 32-row output band).
    csrr x7, 0xC00             # x7 = warp_id
    csrr x8, 0xC01             # x8 = lane_id
    csrr x9, 0xC02             # x9 = num_warps (unused after dispatch)

    # Warp-independent derived values, computed once before the dispatch.
    slli x10, x7, 11            # x10 = warp_smem_base = warp_id*2048
    mv   x11, x10                # x11 = a_tile_smem   = warp_smem_base + 0
    addi x12, x10, 256           # x12 = blo_tile_smem = warp_smem_base + 256
    addi x13, x10, 512           # x13 = bhi_tile_smem = warp_smem_base + 512
    srli x14, x8, 2              # x14 = lane_hi2 = lane_id>>2
    andi x15, x8, 3
    slli x15, x15, 2             # x15 = byte_in_row = (lane_id&3)*4
    slli x16, x8, 2              # x16 = lane4 = lane_id*4

    # Branch once on warp_id into one of 8 otherwise-identical bodies (the TMEM
    # row is an immediate and cannot be computed from warp_id at runtime).
    beq  x7, x0, case0
    li   x28, 1
    beq  x7, x28, case1
    li   x28, 2
    beq  x7, x28, case2
    li   x28, 3
    beq  x7, x28, case3
    li   x28, 4
    beq  x7, x28, case4
    li   x28, 5
    beq  x7, x28, case5
    li   x28, 6
    beq  x7, x28, case6
    j    case7

case0:  GEMV_BODY 0
        j done
case1:  GEMV_BODY 16
        j done
case2:  GEMV_BODY 32
        j done
case3:  GEMV_BODY 48
        j done
case4:  GEMV_BODY 64
        j done
case5:  GEMV_BODY 80
        j done
case6:  GEMV_BODY 96
        j done
case7:  GEMV_BODY 112

done:
    ecall
