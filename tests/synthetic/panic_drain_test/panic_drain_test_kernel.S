    .option norvc

    # panic_drain_test: probes spec §4.8.1 panic drain bound and the
    # "in-flight" definition.
    #
    # The kernel issues a multi-cycle DIV that will still be executing in the
    # divide unit when the subsequent EBREAK reaches decode and triggers the
    # panic controller. DIV is variable-latency (§4.6, radix-2 early-out): for
    # 1000000 / 3 the divide unit is busy for 19 iterations, not a fixed 32.
    # The panic controller's drain step (§4.8.1 step 5) must wait for the DIV
    # to retire before the SM marks all warps inactive. The drain is bounded
    # at MAX_DRAIN_CYCLES = 32 (the worst-case divide latency).
    #
    # ARG0 (x1) = panic cause code (written to x31 per §4.8.3 before EBREAK).

    .section .text
    .globl _start

_start:
    li   x10, 1000000       # dividend
    li   x11, 3             # divisor
    div  x10, x10, x11      # 19-iter DIV (variable-latency); in-flight at EBREAK
    # Phase 10B: the issue/execute forward edges are now REGISTERED, so the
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
