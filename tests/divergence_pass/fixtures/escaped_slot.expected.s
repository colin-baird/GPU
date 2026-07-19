	.text
	.globl	escaped_slot
	.type	escaped_slot, @function
# Audit-finding-2 regression: a UNIFORM value is spilled to a stack slot,
# then the slot's ADDRESS escapes into a0 and a helper is called. The
# callee may store lane-varying data through that pointer, so the
# post-call reload of 12(sp) must NOT inherit the pre-call uniform slot
# taint -- the branch on the reloaded value must be KEPT (instrumented).
# Before the fix, `call` tainted only caller-saved REGISTERS and the slot
# key survived the call, wrongly proving the branch uniform.
# The second function shows the sibling hole: after `addi t0, sp, 20`
# (frame-address escape), a store through the NON-sp base t0 may alias
# any slot, so the reload of 20(sp) is tainted and its branch is KEPT.
escaped_slot:
	addi	sp, sp, -32
	sw	ra, 28(sp)
 #APP
	csrr	a5, 0xC00
 #NO_APP
	sw	a5, 12(sp)
	addi	a0, sp, 12
	call	helper
	lw	a4, 12(sp)
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_0
	beqz	a4, .Lskip
	li	a2, 1
.Lskip:
.Ldiv_join_0:
	.insn i 0x0b, 0x6, x0, x0, 0
	lw	ra, 28(sp)
	addi	sp, sp, 32
	ret
	.size	escaped_slot, .-escaped_slot

	.globl	aliased_store
	.type	aliased_store, @function
aliased_store:
	addi	sp, sp, -32
 #APP
	csrr	a5, 0xC00
 #NO_APP
	sw	a5, 20(sp)
	addi	t0, sp, 20
	sw	a1, 0(t0)
	lw	a4, 20(sp)
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_1
	beqz	a4, .Lskip2
	li	a2, 2
.Lskip2:
.Ldiv_join_1:
	.insn i 0x0b, 0x6, x0, x0, 0
	addi	sp, sp, 32
	ret
	.size	aliased_store, .-aliased_store
