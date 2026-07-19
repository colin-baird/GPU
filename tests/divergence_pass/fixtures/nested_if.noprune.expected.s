	.text
	.globl	nested_if
	.type	nested_if, @function
# Nested if/else, single ret. Both branches test uniform kernel args (a0,
# a1), so under the DEFAULT --prune-uniform they are proven warp-uniform and
# left uninstrumented -- the instrumented output is byte-identical to this
# input (a "uniform kernel pays zero overhead" snapshot). The shared-IPDOM
# inner-first JOIN ordering rule (outer beqz a0 and inner beqz a1 both
# post-dominate to .Lend) is locked by nested_if.noprune.expected.s, the
# --no-prune-uniform snapshot that instruments every branch.
nested_if:
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_0
	beqz	a0, .Lend
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_1
	beqz	a1, .Linner_else
	li	a2, 1
	j	.Lend
.Linner_else:
	li	a2, 2
.Lend:
.Ldiv_join_1:
	.insn i 0x0b, 0x6, x0, x0, 0
.Ldiv_join_0:
	.insn i 0x0b, 0x6, x0, x0, 0
	mv	a0, a2
	ret
	.size	nested_if, .-nested_if
