	.text
	.globl	warp_chain
	.type	warp_chain, @function
# switch(gpu_warp_id()) lowered (under -fno-jump-tables) to a sequential
# compare chain. warp_id (csrr 0xC00) is warp-uniform and every compare
# operand is an immediate, so --prune-uniform proves the whole chain
# uniform: NO SETRPC/JOIN is emitted (the switch-on-warp-id idiom this pass
# was extended to recognise). Single exit -> no ret unification either, so
# the instrumented output is byte-identical to the input.
warp_chain:
 #APP
	csrr	t1, 0xC00
 #NO_APP
	li	a0, -1
	li	t3, 4
	beq	t1, t3, .Lend
	li	a0, 0
	beq	t1, zero, .Lend
	li	a3, 2
	li	a0, 2
	beq	t1, a3, .Lend
	li	a3, 3
	li	a0, 3
	beq	t1, a3, .Lend
	li	a0, 9
.Lend:
	ret
	.size	warp_chain, .-warp_chain
