	.text
	.globl	big_frame
	.type	big_frame, @function
big_frame:
	addi	sp,sp,-128
	li	gp,-4096
	add	tp,tp,gp
	li	gp,3968
	add	gp,gp,tp
	sw	ra,0(gp)
	li	gp,2048
	add	gp,gp,tp
	sw	s0,0(gp)
	sw	a0,1920(tp)
	sw	a1,0(tp)
	lw	a1,0(tp)
	lw	a0,1920(tp)
	li	gp,2048
	add	gp,gp,tp
	lw	s0,0(gp)
	li	gp,3968
	add	gp,gp,tp
	lw	ra,0(gp)
	addi	sp,sp,128
	li	gp,4096
	add	tp,tp,gp
	ret
	.size	big_frame, .-big_frame
