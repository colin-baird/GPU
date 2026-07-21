	.text
	.globl	leaf
	.type	leaf, @function
leaf:
	addi	sp,sp,-16
	sw	a0,0(sp)
	lw	a5,0(sp)
	addi	a0,a5,1
	addi	sp,sp,16
	ret
	.size	leaf, .-leaf
	.globl	caller
	.type	caller, @function
caller:
	addi	sp,sp,-32
	sw	ra,28(sp)
	sw	s0,24(sp)
	mv	s0,a0
	call	leaf
	add	a0,a0,s0
	lw	s0,24(sp)
	lw	ra,28(sp)
	addi	sp,sp,32
	ret
	.size	caller, .-caller
