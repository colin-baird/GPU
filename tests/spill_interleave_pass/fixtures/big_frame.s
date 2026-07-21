	.text
	.globl	big_frame
	.type	big_frame, @function
big_frame:
	addi	sp,sp,-128
	sw	ra,124(sp)
	sw	s0,64(sp)
	sw	a0,60(sp)
	sw	a1,0(sp)
	lw	a1,0(sp)
	lw	a0,60(sp)
	lw	s0,64(sp)
	lw	ra,124(sp)
	addi	sp,sp,128
	ret
	.size	big_frame, .-big_frame
