	.text
	.globl	multi_ret
	.type	multi_ret, @function
# Three ret sites (mimicking gcc's duplicated epilogues). Ret unification
# rewrites all three to `j .Ldiv_ret_multi_ret` and appends one
# reconvergence block. The branch whose two sides both return then has a
# real IPDOM (the unified block) instead of the virtual exit.
multi_ret:
	beqz	a0, .Lzero
	li	a3, 5
	blt	a1, a3, .Lsmall
	li	a0, 10
	j .Ldiv_ret_multi_ret
.Lsmall:
	li	a0, 20
	j .Ldiv_ret_multi_ret
.Lzero:
	li	a0, 30
	j .Ldiv_ret_multi_ret
.Ldiv_ret_multi_ret:
	ret
	.size	multi_ret, .-multi_ret
