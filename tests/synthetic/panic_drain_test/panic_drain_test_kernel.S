    .option norvc

    # panic_drain_test: probes spec §4.8.1 panic drain bound and the
    # "in-flight" definition.
    #
    # The kernel issues a multi-cycle DIV that will still be executing in the
    # divide unit when the subsequent EBREAK reaches decode and triggers the
    # panic controller. DIV is variable-latency (§4.6, per-group radix-2
    # early-out on the narrow datapath): for 1000000 / 3 every lane-group runs
    # 20 iterations, an occupancy of 8*(20+2)+2 = 178 cycles, not the fixed
    # worst case. The panic controller's drain step (§4.8.1 step 5) must wait
    # for the DIV to retire before the SM marks all warps inactive. The drain
    # is bounded at MAX_DRAIN_CYCLES (sized above the worst-case divide).
    #
    # ARG0 (x1) = panic cause code (written to x31 per §4.8.3 before EBREAK).

    .section .text
    .globl _start

_start:
    li   x10, 1000000       # dividend
    li   x11, 3             # divisor
    div  x10, x10, x11      # 19-iter DIV (variable-latency); in-flight at EBREAK
    # The issue/execute forward edges are REGISTERED, so the
    # DIV spends one cycle each in the scheduler->opcoll and opcoll->divide
    # transit registers before it occupies the iterative divide unit. These
    # ALU NOPs (addi x0,x0,0) give the DIV time to reach the divide unit
    # before the EBREAK reaches decode and triggers the panic controller —
    # otherwise the in-flight DIV would still be in the operand collector and
    # the panic flush would discard it, defeating the worst-case-drain probe.
    addi x0, x0, 0
    addi x0, x0, 0
    addi x0, x0, 0
    addi x0, x0, 0
    mv   x31, x1            # panic cause -> r31 (spec §4.8.3 convention)
    ebreak                  # SM halts; drain step waits for DIV
