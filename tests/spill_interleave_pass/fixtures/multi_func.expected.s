	.text
	.globl	leaf
	.type	leaf, @function
leaf:
	addi	sp,sp,-16
	addi	tp,tp,-512
	sw	a0,0(tp)
	lw	a5,0(tp)
	addi	a0,a5,1
	addi	sp,sp,16
	addi	tp,tp,512
	ret
	.size	leaf, .-leaf
	.globl	caller
	.type	caller, @function
caller:
	addi	sp,sp,-32
	addi	tp,tp,-1024
	sw	ra,896(tp)
	sw	s0,768(tp)
	mv	s0,a0
	call	leaf
	add	a0,a0,s0
	lw	s0,768(tp)
	lw	ra,896(tp)
	addi	sp,sp,32
	addi	tp,tp,1024
	ret
	.size	caller, .-caller
