# ============================================================================
# Shared gas macros for the tensor-core ISA and SMEM staging, pulled in by
# the benchmark kernels (tests/<bench>/<bench>_kernel.S files are preprocessed; each
# kernel's CMake rule passes -I tests/common).
#
# Single source of truth for the .insn encodings (spec sec 2.2/2.2.1/2.4):
# a funct3/opcode change is made HERE, once, not in four kernels. Macros a
# kernel does not invoke cost nothing.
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

    # ---- Per-warp TMEM base register (custom-2 funct3=0x1, spec sec 2.5) ----
    # Issue-consumed, immediate-only: latches tmem_base[warp] <- \imm, after
    # which every TMEM row reference by this warp resolves to
    # (tmem_base + row_imm) & 0xFFF. Requires a full active mask.
    .macro TMEMBASE imm
        .insn i 0x5b, 0x1, x0, x0, \imm
    .endm

    # ---- All-resident-warp barrier (custom-2 funct3=0x0, spec sec 2.5) ----
    # Consumed at issue; no architectural effect. Pre-barrier SHSTs (across all
    # warps) are visible to post-barrier consumers. Provides NO tensor ordering
    # by itself: producers must TWAIT before the BARRIER (spec sec 2.5/9.1).
    .macro BARRIER
        .insn i 0x5b, 0x0, x0, x0, 0
    .endm

    # ---- Warp-divergence reconvergence control (spec sec 2.6) ----
    # These are pass-inserted in kernel_cc (tools/divergence_pass.py, Phase 4);
    # they are provided here for hand-written divergent .S kernels. DIVERGE_RPC
    # arms the per-warp reconvergence PC with \label (B-type, B-imm = signed
    # byte offset to \label, so the assembler computes the fixup); only a
    # subsequent DIVERGENT branch pushes a stack entry. DIVERGE_JOIN drains
    # entries tagged with its own address -- switch/merge/no-op (spec 2.6).
    .macro DIVERGE_RPC label        # SETRPC \label: arm rpc=\label (no push)
        .insn b 0x0b, 0x5, x0, x0, \label
    .endm
    .macro DIVERGE_JOIN             # JOIN: pop the divergence stack (switch or merge)
        .insn i 0x0b, 0x6, x0, x0, 0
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
