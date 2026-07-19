	.text
	.globl	lane_id_branch
	.type	lane_id_branch, @function
# Two NESTED branches on the lane id (csrr 0xC01, genuinely per-lane): both
# are lane-varying, so --prune-uniform KEEPS both. This exercises the
# shared-IPDOM inner-first JOIN ordering rule (the inner branch's JOIN lands
# above the outer's at .Lend) on the DEFAULT (pruning-on) path.
lane_id_branch:
 #APP
	csrr	a4, 0xC01
 #NO_APP
	li	a2, 0
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_0
	beqz	a4, .Lend
	andi	a5, a4, 1
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_1
	beqz	a5, .Linner_else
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
	.size	lane_id_branch, .-lane_id_branch
