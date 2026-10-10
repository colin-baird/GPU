    # ============================================================================
    # crt0.S — startup shim for C/C++ GPU kernels (see resources/kernel_cc_programming_model.md)
    #
    # The hardware preloads kernel arguments ARG0..ARG5 into x1..x6 and jumps to
    # _start with no stack set up. Those registers are exactly the C ABI's ra/sp/
    # gp/tp/t0/t1, so this shim must capture them BEFORE any C-ABI code runs, then:
    #   1. establish a PER-LANE stack (global memory is shared across all 32 lanes,
    #      so a single uniform sp would make every lane clobber the same spill slots),
    #   2. zero .bss,
    #   3. marshal the captured args into a0..a5 and call kernel_main,
    #   4. ecall on return to mark the warp inactive.
    #
    # Every branch here is warp-uniform; the only per-lane value is sp, which is
    # data (an address), not control flow — exactly what the no-divergence SIMT
    # model permits.
    # ============================================================================
    .option norvc
    .section .text._start, "ax"
    .globl _start
_start:
    # --- 1a. Capture hw-preloaded args x1..x6 into callee-saved regs ----------
    mv  s2, x1                 # ARG0
    mv  s3, x2                 # ARG1
    mv  s4, x3                 # ARG2
    mv  s5, x4                 # ARG3
    mv  s6, x5                 # ARG4
    mv  s7, x6                 # ARG5

    # --- 1b. SM-global warp index: gwarp = sm_id*num_warps + warp_id ----------
    #        Multi-SM launches share one global address space (spec §6.4), so
    #        the warp index that keys the stack and spill arenas folds sm_id
    #        in — every SM's arenas are disjoint by construction. On a single
    #        SM (sm_id = 0) gwarp is exactly warp_id and nothing moves.
    csrr t0, 0xC03             # sm_id
    csrr t1, 0xC02             # num_warps
    mul  t0, t0, t1
    csrr t1, 0xC00             # warp_id
    add  t3, t0, t1            # gwarp = sm_id*num_warps + warp_id

    # Arena guard: the linker reserves __stack_gwarp_blocks 32 KB blocks; a
    # gwarp at or beyond them would run its stack through .bss/.data, so an
    # over-shaped launch (num_sms*num_warps too large for the map) EBREAKs
    # here instead. Warp-uniform branch (gwarp is warp-uniform).
    la   t0, __stack_gwarp_blocks
    bltu t3, t0, 0f
    ebreak
0:

    # --- 1c. Per-lane stack: sp = __stack_top - (gwarp*32 + lane_id)*STACK_PER_LANE
    csrr t1, 0xC01             # lane_id
    slli t0, t3, 5            # gwarp * 32
    add  t0, t0, t1           # flat_lane = gwarp*32 + lane_id
    li   t2, 1024             # STACK_PER_LANE (bytes); mirrors gpu_memory_map.h
    mul  t0, t0, t2
    la   sp, __stack_top
    sub  sp, sp, t0
    andi sp, sp, -16         # 16-byte align (RISC-V ABI)

    # --- 1d. Interleaved-spill cursor: tp = physical address of the word at
    #        virtual sp for THIS lane (see tools/spill_interleave_pass.py).
    #        tp = __stack_top - gwarp*32768 - gwarp*1024 - 128 + lane_id*4
    #        The spill-interleave pass rewrites every off(sp) access to be
    #        tp-relative so a uniform spill coalesces to one 128 B line instead
    #        of scattering across 32 per-lane stacks. Set unconditionally: it
    #        is harmless if the pass bails (then nothing dereferences tp).
    #        The extra -gwarp*1024 is a per-warp set-skew: the warp stack
    #        stride 32768 is congruent to 0 mod the direct-mapped L1 set span,
    #        so without the skew all warps' copies of spill slot k alias to the
    #        same set and round-robin execution thrashes it at ~100% miss. The
    #        1024 B skew (>= the 8-line hot-frame span) puts each warp's frame
    #        in disjoint sets. It is keyed on the GLOBAL index, not the SM-local
    #        warp id: a skew that is monotone in gwarp keeps every arena below
    #        its predecessor's, whereas a local key would reset to 0 at each SM
    #        boundary and let one SM's last warp dip into the next SM's warp 0.
    #        The linker reserves the resulting (blocks-1)*1024 dip below the
    #        stack region (gpu_memory_map.h).
    csrr t1, 0xC01             # lane_id
    slli t0, t3, 15           # gwarp * 32768
    slli t1, t1, 2            # lane_id * 4
    la   tp, __stack_top
    sub  tp, tp, t0           # - gwarp*32768
    add  tp, tp, t1           # + lane_id*4
    addi tp, tp, -128         # - 128 (the (k+1) bias; top 128 B per block unused)
    slli t0, t3, 10            # gwarp * 1024
    sub  tp, tp, t0            # - gwarp*1024 (per-warp set-skew; see comment above)

    # --- 2. Zero .bss (warp-uniform addresses; idempotent across lanes) --------
    la   t0, __bss_start
    la   t1, __bss_end
1:  bgeu t0, t1, 2f
    sw   x0, 0(t0)
    addi t0, t0, 4
    j    1b
2:

    # --- 3. Marshal args into the C ABI and call the kernel --------------------
    mv   a0, s2
    mv   a1, s3
    mv   a2, s4
    mv   a3, s5
    mv   a4, s6
    mv   a5, s7
    call kernel_main

    # --- 4. Exit: ecall marks this warp inactive -------------------------------
    ecall
3:  j    3b                    # unreachable backstop
