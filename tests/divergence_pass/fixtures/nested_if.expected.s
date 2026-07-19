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
	beqz	a0, .Lend
	beqz	a1, .Linner_else
	li	a2, 1
	j	.Lend
.Linner_else:
	li	a2, 2
.Lend:
	mv	a0, a2
	ret
	.size	nested_if, .-nested_if
