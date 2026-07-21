	.text
	.globl	small_frame
	.type	small_frame, @function
small_frame:
	addi	sp,sp,-16
	addi	tp,tp,-512
	sw	ra,384(tp)
	sw	s0,256(tp)
	sw	a0,0(tp)
	li	a0,1
	lw	s0,256(tp)
	lw	ra,384(tp)
	addi	sp,sp,16
	addi	tp,tp,512
	ret
	.size	small_frame, .-small_frame
