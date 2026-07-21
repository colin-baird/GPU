	.text
	.globl	subword
	.type	subword, @function
subword:
	addi	sp,sp,-16
	addi	tp,tp,-512
	sb	a0,1(tp)
	sh	a1,2(tp)
	sb	a2,129(tp)
	lb	a3,1(tp)
	lbu	a4,129(tp)
	lh	a5,2(tp)
	lhu	a6,130(tp)
	addi	sp,sp,16
	addi	tp,tp,512
	ret
	.size	subword, .-subword
