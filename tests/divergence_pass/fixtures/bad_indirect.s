	.text
	.globl	bad_indirect
	.type	bad_indirect, @function
# An indirect jump through a non-return register (a jump table / computed
# goto). Must not appear under -fno-jump-tables; the pass rejects it.
bad_indirect:
	jr	a5
	.size	bad_indirect, .-bad_indirect
