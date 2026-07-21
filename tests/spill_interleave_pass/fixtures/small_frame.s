	.text
	.globl	small_frame
	.type	small_frame, @function
small_frame:
	addi	sp,sp,-16
	sw	ra,12(sp)
	sw	s0,8(sp)
	sw	a0,0(sp)
	li	a0,1
	lw	s0,8(sp)
	lw	ra,12(sp)
	addi	sp,sp,16
	ret
	.size	small_frame, .-small_frame
