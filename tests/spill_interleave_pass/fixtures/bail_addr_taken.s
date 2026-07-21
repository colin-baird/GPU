	.text
	.globl	addr_taken
	.type	addr_taken, @function
addr_taken:
	addi	sp,sp,-16
	sw	ra,12(sp)
	addi	a0,sp,4
	call	use_ptr
	lw	ra,12(sp)
	addi	sp,sp,16
	ret
	.size	addr_taken, .-addr_taken
