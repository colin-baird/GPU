	.text
	.globl	ipdom_exit
	.type	ipdom_exit, @function
# Early-return guard: both sides of the guard branch return, so its IPDOM
# is the virtual exit BEFORE ret unification. After unification the two
# rets funnel into .Ldiv_ret_ipdom_exit and the branch reconverges there
# (JOIN before ret), instead of a partial mask escaping to crt0's ECALL.
ipdom_exit:
	bltz	a0, .Lneg
	li	a0, 0
	j .Ldiv_ret_ipdom_exit
.Lneg:
	li	a0, -1
	j .Ldiv_ret_ipdom_exit
.Ldiv_ret_ipdom_exit:
	ret
	.size	ipdom_exit, .-ipdom_exit
