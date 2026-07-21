	.text
	.globl	deep_a
	.type	deep_a, @function
deep_a:
	addi	sp,sp,-608
	sw	ra,604(sp)
	call	deep_b
	lw	ra,604(sp)
	addi	sp,sp,608
	ret
	.size	deep_a, .-deep_a
	.globl	deep_b
	.type	deep_b, @function
deep_b:
	addi	sp,sp,-608
	sw	ra,604(sp)
	call	deep_c
	lw	ra,604(sp)
	addi	sp,sp,608
	ret
	.size	deep_b, .-deep_b
	.globl	deep_c
	.type	deep_c, @function
deep_c:
	addi	sp,sp,-16
	sw	a0,0(sp)
	lw	a0,0(sp)
	addi	sp,sp,16
	ret
	.size	deep_c, .-deep_c
