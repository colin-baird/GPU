	.text
	.globl	load_branch
	.type	load_branch, @function
# The first branch condition comes from a memory load off a NON-stack base
# (0(a0)): each active lane loads its own datum under a divergent mask
# (spec 2.6), so the value is lane-varying and --prune-uniform KEEPS the
# branch. The second branch reads only the uniform warp id (csrr 0xC00) and
# an immediate, so it is PRUNED. This fixture pins BOTH sides of the load
# taint decision in one function.
load_branch:
	lw	a5, 0(a0)
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_0
	beqz	a5, .Lelse
	li	a2, 1
	j	.Ljoin
.Lelse:
	li	a2, 2
.Ljoin:
.Ldiv_join_0:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
	csrr	t1, 0xC00
 #NO_APP
	li	t2, 0
	beq	t1, t2, .Lout
	li	a2, 7
.Lout:
	mv	a0, a2
	ret
	.size	load_branch, .-load_branch
