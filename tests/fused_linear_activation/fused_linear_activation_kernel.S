    .option norvc

    # ============================================================================
    # Tensor-core fused linear + activation: out[row] = SiLU_table(linear(row)),
    # linear[row] = sum_k input[k] * weight[row][k], via the weight-stationary
    # 16x16 systolic array (TMMA). Follows the gemv_kernel.S mapping exactly for
    # the linear part (see that file's header for the full derivation): each
    # warp produces 32 outputs (one LO/HI TMEM row pair) reducing K=128 in eight
    # 16-wide tiles, then applies an SFU SiLU epilog (requant to Q4.11, one SFU
    # SILU op, requant back to int8-grade) to the TMEMRD result instead of a
    # plain SW.
    #
    #   * Per-warp TMEM/SMEM regions: identical convention to gemv_kernel.S --
    #     warp w's TMEM row base is w*16 (only row+0 used), SMEM staging region
    #     at byte base w*2048 (A tile +0, B_lo +256, B_hi +512).
    #   * B (weight^T) tiles are pre-packed by the host exactly as in
    #     gemv_bench.cpp's load_matrix: contiguous 256 B row-major 16x16 tiles
    #     at weights_base + ((w*K_TILES+kt)*2+h)*256, staged via COPY_TILE256.
    #   * The A tile (input, mostly zero) is staged branchlessly exactly as in
    #     GEMV_STAGE_A: only row 0 (the first 4 lanes of half 0) is nonzero.
    #   * TWAIT before restaging (the SMEM WAR trap): same idiom as
    #     matmul_shared_kernel.S/gemv_kernel.S. The TMEMRD epilog gets its own
    #     TWAIT too -- the readback drain is software's obligation.
    #
    # Epilog: TMEMRD yields the 32 linear outputs (lane c = output c); each lane
    # then requants the INT32 accumulator into S Q4.11, evaluates SiLU in one
    # SFU op (spec sec 2.3), and requants the Q4.11 result down to an int8-grade
    # activation before the coalesced 32-lane SW.
    #
    # Host-side validation (fused_linear_activation_bench.cpp) guarantees
    # output_count = num_warps*32, input length K = 128 fixed.
    # ============================================================================

    .equ K_TILES, 8                  # K=128 / 16 per tile

    # SFU function IDs (spec sec 2.3.2 locked table).
    .equ SILU, 4

    # Tensor-core .insn encodings + SHST (+ STAGE_TILE, unused here) live in the
    # shared file (single source of truth across the four bench kernels).
#include "tensor_isa_macros.inc"

    # ---- custom-1 SFU op: rd <- f_fid(rs1), fid in imm12[3:0] (spec sec 2.3) --
    .macro SFU rd, rs1, fid
        .insn i 0x2b, 0x1, \rd, \rs1, \fid
    .endm

    # ---- Stage the mostly-zero A (input) tile for k-tile \kt (tile index,
    #      0..K_TILES-1): row 0 holds input[kt*16..kt*16+16), all other rows
    #      are zero. \lh2 = lane_id>>2, \bir = (lane_id&3)*4. Clobbers
    #      \s0,\s1,\s2. The intra-tile row swizzle (spec 2.2) is the IDENTITY
    #      here (\dst = warp*2048 -> T = 0). ----
    .macro GEMV_STAGE_A dst, xbase, kt, lh2, bir, s0, s1, s2
        slli \s0, \kt, 4
        add  \s0, \s0, \bir
        add  \s0, \s0, \xbase
        lw   \s1, 0(\s0)
        sltiu \s2, \lh2, 1
        neg  \s2, \s2
        and  \s1, \s1, \s2
        slli \s0, \lh2, 4
        add  \s0, \s0, \bir
        add  \s0, \s0, \dst
        SHST \s1, \s0, 0
        addi \s0, \s0, 128
        SHST x0, \s0, 0
    .endm

    # ---- Copy a contiguous pre-packed row-major 256 B (64-word) tile from
    #      \src to \dst via two 32-lane passes, applying the intra-tile XOR row
    #      swizzle (spec 2.2) on the destination. \lane4 = lane_id*4.
    #      Clobbers \s0,\s1,\s2. ----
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
    #      used). B_lo tiles for this warp start at weights_base + trow*32*K_TILES
    #      = weights_base + trow*256 (K_TILES=8 tiles/warp * 512 B/tile-pair /
    #      16 rows-per-warp-unit = trow*256; see the byte-offset derivation
    #      below, mirroring gemv_kernel.S's trow*512 for K_TILES=16). ----
    .macro FLA_BODY trow
        li   x17, 0                      # kt_idx = 0..K_TILES-1
        li   x23, (\trow*32*K_TILES)     # (trow/16)*K_TILES tiles-of-2 * 256 B = trow*32*K_TILES
        add  x23, x23, x2                # x23 = running B_lo tile ptr (x2 = weights_base)
        TMEMZ \trow
        li   x25, K_TILES
k_loop\@:
        TWAIT                            # drain before restaging (no-op if idle)

        GEMV_STAGE_A x11, x1, x17, x14, x15, x18, x19, x20   # x1 = input_base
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
        TMEMRD x26, \trow                 # x26 = 32 linear outputs, lane c = output col c
        slli x26, x26, 1                  # requant INT32 accum -> S Q4.11 (x = accum/1024)
        SFU  x26, x26, SILU               # SiLU(x) in S Q4.11
        srai x26, x26, 5                  # requant Q4.11 -> int8 grade (SiLU(x) * 64)
        li   x27, (\trow*8)               # warp*128 byte offset (trow=warp*16)
        add  x27, x27, x3                 # x3 = output_base
        add  x27, x27, x16                # + lane*4
        sw   x26, 0(x27)
    .endm

    .section .text
    .globl _start
_start:
    # Kernel args: x1=input_base (packed input), x2=weights_base (weight^T
    # tiles), x3=output_base, x4=output_count (= num_warps*32; unused -- every
    # resident warp always owns exactly one 32-output band).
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

case0:  FLA_BODY 0
        j done
case1:  FLA_BODY 16
        j done
case2:  FLA_BODY 32
        j done
case3:  FLA_BODY 48
        j done
case4:  FLA_BODY 64
        j done
case5:  FLA_BODY 80
        j done
case6:  FLA_BODY 96
        j done
case7:  FLA_BODY 112

done:
    ecall
