	.text
	.globl	call_warn
	.type	call_warn, @function
# A `call` reachable from inside a divergent region (between the guard's
# SETRPC and its JOIN). The guard is on the lane id (csrr 0xC01), so it is
# genuinely divergent and survives --prune-uniform. Allowed, but the pass
# emits a stderr WARNING since the callee's own SETRPC nesting adds unknown
# runtime stack depth.
call_warn:
	addi	sp, sp, -16
	sw	ra, 12(sp)
 #APP
	csrr	a5, 0xC01
 #NO_APP
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_0
	beqz	a5, .Ldone
	call	helper
.Ldone:
.Ldiv_join_0:
	.insn i 0x0b, 0x6, x0, x0, 0
	lw	ra, 12(sp)
	addi	sp, sp, 16
	ret
	.size	call_warn, .-call_warn
