    .option norvc

    # ============================================================================
    # Tensor-core matmul: C[M x N] = A[M x K] . B[K x N], all row-major INT8,
    # INT32 accumulate, via the weight-stationary 16x16 systolic array (TMMA).
    #
    # COOPERATIVE K-STRIP DESIGN. Warp w still owns the 16-row M-band(s)
    # [w*16, w*16+16) striding by num_warps*16 (TMEM rows are per-warp
    # immediates, so output ownership stays per-warp), but all warps walk
    # (n, k) in LOCKSTEP and share ONE B staging buffer, staged cooperatively
    # once per K-strip round instead of once per warp. This is the DRAM-traffic
    # fix for the previous per-warp restaging design, which fetched B
    # num_warps times over and staged A in 16-byte row fragments (1/8th of a
    # cache line per line fetched):
    #
    #   * B is fetched from global memory ONCE per M-pass (was: once per warp)
    #     -- an 8x B-traffic reduction at 8 warps.
    #   * A is staged in 64-element K-strips: each 32-lane LW covers two full
    #     64 B row segments (2 cache-line requests, half a line each) instead
    #     of eight 16 B fragments spread over eight lines.
    #
    # The B strip is DOUBLE-BUFFERED (ping-pong parity per K-strip round) so
    # staging overlaps the array: each round stages the NEXT round's B strip
    # after issuing its own TMMAs, and consumes the strip staged one round
    # earlier. A round needs only ONE barrier, and the tensor streams overlap
    # both the other warps' A staging (private, no barrier needed) and the
    # next B strip's fetch.
    #
    # Loop structure per warp (identical trip counts across warps -- the
    # all-resident-warp BARRIER depends on this):
    #
    #   m_loop (m_row += num_warps*16):
    #     n_loop (n += 32):                  # one 16x32 LO/HI super-tile
    #       TMEMZ x16                        # zero own accumulator rows
    #       prologue: TWAIT; BARRIER;        # drain everyone, then pre-stage
    #                 stage B(kb=0) share    #   round 0's B strip
    #       kb_loop (kb += 64):              # one K-strip round = 4 k-tiles
    #         TWAIT                          #   drain OWN queued tensor ops
    #         BARRIER                        #   -> ALL warps drained round r-1;
    #                                        #      B(r) staging (done during
    #                                        #      round r-1) is visible
    #         flip B parity (x18 ^= 2048)    #   current strip = B(r)
    #         stage my private A strip (8 row-pair passes)
    #         4 x { TMMA_LO t ; TMMA_HI t }  #   async, queued to orchestrator
    #         when kb+64 < K:                #   overlap with array streaming:
    #           stage my share of B(r+1)     #   into the ~current parity
    #       epilog: TWAIT                    #   readback drain (software's
    #                                        #      obligation, see below)
    #               16 x (TMEMRD + coalesced 32-lane SW)
    #
    #   * The TWAIT->BARRIER pair is the spec sec 2.5/9.1 producer-flush idiom.
    #     TWAIT alone drains only the issuing warp's tensor ops; the barrier
    #     after every warp's TWAIT is what proves a shared B buffer has no
    #     un-streamed reader anywhere before anyone overwrites it (the sec 5.7
    #     read-during-write hazard is software-managed). B(r+1) is staged into
    #     the parity whose readers -- round r-1's TMMAs -- were drained by
    #     round r's own TWAIT+BARRIER, so the overlap adds no new hazard. The
    #     private A strip needs only the warp's own TWAIT, and a warp's TMMAs
    #     reading its own just-staged tiles rely on same-warp issue order,
    #     exactly as the pre-cooperative design did.
    #
    #   * The EPILOG TWAIT is a separate obligation from the restaging one:
    #     reading a TMEM row one of the issuing warp's own not-yet-retired
    #     TMMA/TMEMZ/TMEMLD ops targets returns an UNPREDICTABLE value, so
    #     software must drain before a same-warp readback. The kb_loop exits
    #     ahead of its top-of-round TWAIT, leaving the last round's 8 TMMAs in
    #     flight, hence the explicit TWAIT at the epilog head.
    #
    #   * LO/HI super-tile pairing (the epilog trap). A lone 16x16 tile's TMEMRD
    #     would leave lanes 16-31 with foreign data -- there is no lane masking.
    #     So every output tile is a 16-row x 32-column super-tile: two
    #     N-adjacent B tiles accumulated into the LO and HI halves of the SAME
    #     16 TMEM rows. One TMEMRD per row yields a full 32-wide output row ->
    #     one coalesced 32-lane SW.
    #
    #   * Per-warp TMEM regions (immediate-only rows). TMMA/TMEMRD/TMEMZ take
    #     the TMEM row as a 12-bit IMMEDIATE -- it cannot be computed from
    #     warp_id at runtime. This file branches ONCE on warp_id into one of
    #     MAX_WARPS (8) otherwise-identical MM_BODY instantiations with the
    #     TMEM row base (w*16) baked in as a literal.
    #
    # SMEM layout (16 KB scratchpad):
    #   [0    .. 8192)  private A strips: warp w at w*1024. One strip = the
    #                   warp's A[m_row..+16][kb..+64] as FOUR contiguous 256 B
    #                   tiles (tile t = K-columns kb+16t..kb+16t+16), 16 B rows
    #                   inside each tile stored under the intra-tile XOR row
    #                   swizzle (spec 2.2: row r at chunk r ^ ((base>>8)&7)).
    #   [8192 .. 12288) shared B strip, DOUBLE-BUFFERED: parity p at
    #                   8192 + p*2048. One strip = B[kb..+64][n..+32] as four
    #                   512 B tile-PAIRS (pair t at +t*512: B_lo 256 B then
    #                   B_hi 256 B) covering k-rows kb+16t..kb+16t+16, columns
    #                   n..n+16 (lo) / n+16..n+32 (hi). x18 tracks the parity
    #                   the CURRENT round's TMMAs read; staging always targets
    #                   x18 ^ 2048.
    #   [12288..16384)  free.
    #
    # Cooperative B staging: the 64x32 B strip is fetched by 16 "units", unit u
    # covering strip k-rows 4u..4u+4 with one 32-lane LW/SHST pass (lane l ->
    # k-row 4u + (l>>3), byte-in-row (l&7)*4). Warp w stages units
    # u = w, w+num_warps, ... -- a partition of 0..15 for ANY num_warps <= 16,
    # so warp count needs no new divisibility constraint. SMEM dest for unit u
    # is b_lane_dest + (u>>2)*512 + (u&3)*64, where the lane-invariant part
    # b_lane_dest = ((l&7)>>2)*256 + (l>>3)*16 + (l&3)*4 (relative -- the
    # ping-pong buffer base is added per round) folds the LO/HI half select
    # ((l&7)>>2) into a register computed once at startup.
    #
    # A strip staging: 8 unrolled row-pair passes. Pass j covers M-rows
    # m_row+2j, m_row+2j+1 (lane l -> row 2j + (l>>4), K-column byte
    # (l&15)*4): the global address walks by 2K per pass, the SMEM dest is
    # a_lane_dest + j*32 (SHST immediate) with a_lane_dest = warp*1024
    # + ((l&15)>>2)*256 + (l>>4)*16 + (l&3)*4 -- the ((l&15)>>2) term is the
    # tile split: byte 16t of a strip row lands in tile t. Divergence-free:
    # lane_id feeds addresses only.
    #
    # Host-side validation (matmul_shared_bench.cpp) guarantees:
    #   N % 32 == 0,  K % 64 == 0,  M % (num_warps*16) == 0.
    # (K granularity rose from 16 to 64: one strip round is four k-tiles.)
    # ============================================================================

    # Tensor-core .insn encodings + SHST + BARRIER live in the shared file
    # (single source of truth across the bench kernels).
#include "tensor_isa_macros.inc"

    # ---- Cooperative staging of one 64x32 B strip into the NON-current
    #      parity (x18 ^ 2048). \trow/16 = warp_id seeds the unit walk;
    #      \kbreg holds the strip's K origin (elements). Clobbers
    #      x19/x20/x21/x26/x27. ----
    .macro B_STAGE_UNITS trow, kbreg
        xor  x27, x18, x7               # non-current parity base (x7 = 2048)
        add  x27, x27, x14              # + b_lane_dest (relative)
        li   x21, (\trow/16)            # x21 = u (first unit = warp_id)
b_stage\@:
        bgeu x21, x22, b_done\@         # x22 = 16
        slli x19, x21, 2                # 4u
        add  x19, x19, \kbreg           # kb + 4u
        mul  x19, x19, x5               # (kb + 4u) * N
        add  x19, x19, x2               # + B_base
        add  x19, x19, x24              # + n_col
        add  x19, x19, x13              # + b_lane_glob -> global word addr
        lw   x20, 0(x19)
        srli x19, x21, 2
        slli x19, x19, 9                # (u>>2)*512 (tile-pair select)
        add  x26, x27, x19
        andi x19, x21, 3
        slli x19, x19, 6                # (u&3)*64 (4-row group within pair)
        add  x26, x26, x19
        srli x19, x26, 4
        andi x19, x19, 0x70             # intra-tile row swizzle key (spec 2.2)
        xor  x26, x26, x19
        SHST x20, x26, 0
        add  x21, x21, x9               # u += num_warps
        j    b_stage\@
b_done\@:
    .endm

    # ---- Per-warp compute body. \trow = warp*16 (the TMEM row base and the
    #      initial M-row; \trow/16 = warp_id seeds the B staging units;
    #      \trow*64 = warp*1024 is the private A strip base). ----
    .macro MM_BODY trow
        li   x7, 2048                   # x7 = B parity flip constant
        li   x17, (\trow*64)            # x17 = a_buf = warp*1024
        add  x12, x12, x17              # x12 = a_lane_dest (absolute)
        srli x29, x12, 4
        andi x29, x29, 0x70             # x29 = A-tile swizzle key (spec 2.2)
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

        # ---- Prologue: pre-stage round 0's B strip into parity 0 ----
        li   x18, 10240                 # x18 = current parity (flips to 8192)
        TWAIT                           # drain own tensor ops (incl. TMEMZ)
        BARRIER                         # ALL drained -> parity 0 dead
        B_STAGE_UNITS \trow, x0         # stage B(kb=0)

        mv   x25, x0                    # x25 = kb (K-strip origin, elements)
kb_loop\@:
        bgeu x25, x6, kb_done\@         # x6 = K

        TWAIT                           # drain OWN queued tensor ops
        BARRIER                         # ALL drained round r-1; B(r) visible
        xor  x18, x18, x7               # flip: current strip = B(r) (x7 = 2048)

        # ---- Private A strip: 8 row-pair passes; the unswizzled dest walks
        #      j*32, and each store applies the intra-tile XOR row swizzle
        #      (spec 2.2) via the hoisted per-lane key x29 ----
        mul  x19, x10, x6               # m_row * K
        add  x19, x19, x25              # + kb
        add  x19, x19, x1               # + A_base
        add  x19, x19, x11              # + a_lane_glob -> pass-0 word addr
        lw   x20, 0(x19)
        addi x21, x12, 0
        xor  x21, x21, x29              # intra-tile row swizzle (spec 2.2)
        SHST x20, x21, 0
        add  x19, x19, x16              # += 2K
        lw   x20, 0(x19)
        addi x21, x12, 32
        xor  x21, x21, x29              # intra-tile row swizzle (spec 2.2)
        SHST x20, x21, 0
        add  x19, x19, x16
        lw   x20, 0(x19)
        addi x21, x12, 64
        xor  x21, x21, x29              # intra-tile row swizzle (spec 2.2)
        SHST x20, x21, 0
        add  x19, x19, x16
        lw   x20, 0(x19)
        addi x21, x12, 96
        xor  x21, x21, x29              # intra-tile row swizzle (spec 2.2)
        SHST x20, x21, 0
        add  x19, x19, x16
        lw   x20, 0(x19)
        addi x21, x12, 128
        xor  x21, x21, x29              # intra-tile row swizzle (spec 2.2)
        SHST x20, x21, 0
        add  x19, x19, x16
        lw   x20, 0(x19)
        addi x21, x12, 160
        xor  x21, x21, x29              # intra-tile row swizzle (spec 2.2)
        SHST x20, x21, 0
        add  x19, x19, x16
        lw   x20, 0(x19)
        addi x21, x12, 192
        xor  x21, x21, x29              # intra-tile row swizzle (spec 2.2)
        SHST x20, x21, 0
        add  x19, x19, x16
        lw   x20, 0(x19)
        addi x21, x12, 224
        xor  x21, x21, x29              # intra-tile row swizzle (spec 2.2)
        SHST x20, x21, 0

        # ---- 4 k-tiles: TMMA_LO/HI per tile, bases addi'd off x17/x18 ----
        addi x19, x17, 0                # A tile 0
        addi x20, x18, 0                # B_lo 0
        TMMA_LO x19, x20, \trow
        addi x20, x18, 256              # B_hi 0
        TMMA_HI x19, x20, \trow
        addi x19, x17, 256              # A tile 1
        addi x20, x18, 512
        TMMA_LO x19, x20, \trow
        addi x20, x18, 768
        TMMA_HI x19, x20, \trow
        addi x19, x17, 512              # A tile 2
        addi x20, x18, 1024
        TMMA_LO x19, x20, \trow
        addi x20, x18, 1280
        TMMA_HI x19, x20, \trow
        addi x19, x17, 768               # A tile 3
        addi x20, x18, 1536
        TMMA_LO x19, x20, \trow
        addi x20, x18, 1792
        TMMA_HI x19, x20, \trow

        # ---- Overlap: stage B(r+1) into the drained parity while the array
        #      streams round r (skipped on the last round) ----
        addi x28, x25, 64               # kb_next
        bgeu x28, x6, no_bnext\@
        B_STAGE_UNITS \trow, x28
no_bnext\@:

        addi x25, x25, 64
        j    kb_loop\@
kb_done\@:

        # Epilog: 16 x (TMEMRD + coalesced 32-lane SW), stride N*4 (x23).
        # SOFTWARE READBACK DRAIN: the kb_loop exits before its top-of-round
        # TWAIT, so the last round's 8 TMMAs are still in flight; reading a
        # TMEM row a same-warp tensor op has not retired is UNPREDICTABLE.
        # One TWAIT covers all 16 readbacks, placed AFTER the address setup
        # so that setup issues in the shadow of the drain.
        mul  x30, x10, x5               # m_row * N
        add  x30, x30, x24              # + n_col
        add  x30, x30, x8               # + lane
        slli x30, x30, 2                # * 4 (bytes)
        add  x30, x30, x3               # + c_base
        TWAIT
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
        add  x10, x10, x15              # m_row += num_warps*16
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
    slli x16, x6, 1            # x16 = 2*K (A row-pair global stride)
    li   x22, 16               # x22 = B staging unit count
    slli x23, x5, 2            # x23 = c_row_stride = N*4

    # A staging lane decomposition: pass row = lane>>4, K-col byte = (lane&15)*4.
    srli x26, x8, 4            # lane>>4
    andi x27, x8, 15
    slli x27, x27, 2           # (lane&15)*4
    mul  x11, x26, x6
    add  x11, x11, x27         # x11 = a_lane_glob = (lane>>4)*K + (lane&15)*4
    srli x28, x27, 4
    slli x28, x28, 8           # ((lane&15)>>2)*256 (tile split)
    slli x29, x26, 4           # (lane>>4)*16 (row within tile)
    andi x30, x8, 3
    slli x30, x30, 2           # (lane&3)*4 (byte within tile row)
    add  x12, x28, x29
    add  x12, x12, x30         # x12 = a_lane_dest (a_buf added per warp)

    # B staging lane decomposition: unit row = lane>>3, byte-in-row = (lane&7)*4.
    srli x26, x8, 3            # lane>>3
    andi x27, x8, 7
    slli x27, x27, 2           # (lane&7)*4
    mul  x13, x26, x5
    add  x13, x13, x27         # x13 = b_lane_glob = (lane>>3)*N + (lane&7)*4
    srli x28, x27, 4
    slli x28, x28, 8           # ((lane&7)>>2)*256 (LO/HI half select)
    slli x29, x26, 4           # (lane>>3)*16 (row within tile)
    add  x14, x28, x29
    add  x14, x14, x30         # x14 = b_lane_dest (relative; x30 = (lane&3)*4)

    # Branch once on warp_id into one of 8 otherwise-identical bodies (the TMEM
    # row is an immediate and cannot be computed from warp_id at runtime).
    beq  x7, x0, case0
    li   x19, 1
    beq  x7, x19, case1
    li   x19, 2
    beq  x7, x19, case2
    li   x19, 3
    beq  x7, x19, case3
    li   x19, 4
    beq  x7, x19, case4
    li   x19, 5
    beq  x7, x19, case5
    li   x19, 6
    beq  x7, x19, case6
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
