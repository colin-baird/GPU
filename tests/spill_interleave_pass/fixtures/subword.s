	.text
	.globl	subword
	.type	subword, @function
subword:
	addi	sp,sp,-16
	sb	a0,1(sp)
	sh	a1,2(sp)
	sb	a2,5(sp)
	lb	a3,1(sp)
	lbu	a4,5(sp)
	lh	a5,2(sp)
	lhu	a6,6(sp)
	addi	sp,sp,16
	ret
	.size	subword, .-subword
