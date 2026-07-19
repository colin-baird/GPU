	.text
	.globl	bad_depth
	.type	bad_depth, @function
# Three chained guards all reconverging at .Le. Each guard is genuinely
# lane-varying (lane id via csrr 0xC01, then two loads off a non-stack
# base), so --prune-uniform KEEPS all three. The innermost body block is
# covered by all three open regions => 3 divergent regions = 3 stack
# entries (armed-rpc v3: one entry per divergent region). The test runs this
# with --max-depth 2 to fire the depth check.
bad_depth:
 #APP
	csrr	a4, 0xC01
 #NO_APP
	beqz	a4, .Le
	lw	a5, 0(a0)
	beqz	a5, .Le
	lw	a6, 4(a0)
	beqz	a6, .Le
	li	a3, 1
	mv	a0, a3
.Le:
	ret
	.size	bad_depth, .-bad_depth
