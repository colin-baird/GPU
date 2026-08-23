    .option norvc

    # s5_divergence: two NESTED lane-varying branches over one reconvergence
    # block, exercising every reconvergence-stack outcome the spec sec 2.6 drain
    # loop defines -- DIVERGE_PUSH (twice), JOIN_SWITCH, JOIN_MERGE, and
    # JOIN_NOP -- and reconverging fully before the store and the ECALL.
    #
    # ARG0 (x1) = output base (128 B: 32 lanes x 4 B)
    #
    # Three disjoint lane groups take three distinct arithmetic paths:
    #
    #   lanes  0..15              out = lane ^ 0x2A
    #   lanes 16..31, odd         out = lane + 0x100
    #   lanes 16..31, even        out = lane << 4
    #
    # Hand-written assembly is never touched by the divergence instrumentation
    # pass, so the SETRPC/JOIN placement here is the author's obligation:
    # each SETRPC is the instruction IMMEDIATELY before its branch (anything in
    # between clears the arm), the inner JOIN precedes the outer one at the
    # shared reconvergence block (LIFO), and both paths of both regions reach
    # both JOINs. The lanes 0..15 path reaches the inner JOIN without having
    # diverged into that region: the top entry is tagged with the OUTER join's
    # address, so the inner JOIN is a no-op there, which is exactly the shape
    # the armed-rpc scheme exists to make safe.
    #
    # ECALL requires a full active mask (partial-mask panic, cause 0x3), so the
    # store and the ECALL sit below both JOINs where the warp is converged.

#include "tensor_isa_macros.inc"

    .section .text
    .globl _start

_start:
    csrr x10, 0xC01             # lane_id

    andi x11, x10, 16           # outer predicate: upper/lower half
    DIVERGE_RPC .Ldiv_join_0
    beqz x11, .Louter_else      # taken = lanes 0..15 -> parked

    # ---- outer then: lanes 16..31 -----------------------------------------
    andi x12, x10, 1            # inner predicate: odd/even
    DIVERGE_RPC .Ldiv_join_1
    beqz x12, .Linner_else      # taken = even upper lanes -> parked

    addi x20, x10, 0x100        # odd upper lanes
    j    .Lend

.Linner_else:
    slli x20, x10, 4            # even upper lanes
    j    .Lend

.Louter_else:
    xori x20, x10, 0x2A         # lanes 0..15

.Lend:
.Ldiv_join_1:
    DIVERGE_JOIN                # inner region first (LIFO)
.Ldiv_join_0:
    DIVERGE_JOIN                # outer region

    slli x11, x10, 2
    add  x12, x1, x11
    sw   x20, 0(x12)

    ecall
