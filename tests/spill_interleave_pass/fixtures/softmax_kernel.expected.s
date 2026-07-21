	.file	"softmax_kernel.c"
	.option nopic
	.attribute arch, "rv32i2p1_m2p0_zicsr2p0"
	.attribute unaligned_access, 0
	.attribute stack_align, 16
	.text
	.section	.text.kernel_main,"ax",@progbits
	.align	2
	.globl	kernel_main
	.type	kernel_main, @function
kernel_main:
	addi	a5,a3,-1
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t3, 0xC02
# 0 "" 2
 #NO_APP
	add	a5,t3,a5
	divu	t0,a5,t3
 #APP
# 109 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a6, 0xC00
# 0 "" 2
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t2, 0xC01
# 0 "" 2
 #NO_APP
	bltu	a5,t3,.L15
	addi	sp,sp,-16
	addi	tp,tp,-512
	slli	t4,a6,7
	sw	s0,384(tp)
	sw	s2,128(tp)
	slli	s0,t2,2
	sw	s3,0(tp)
	slli	t1,a6,2
	li	s2,188416
	li	s3,65536
	sw	s1,256(tp)
	add	t6,s0,t4
	add	t1,t1,a1
	slli	t5,t3,2
	addi	a1,t4,128
	add	s0,s0,a2
	li	a7,0
	add	t2,t2,a0
	addi	s2,s2,681
	addi	s1,s3,-1
.L10:
	li	a0,0
	bleu	a3,a6,.L5
	slli	a5,a6,5
	add	a5,t2,a5
	lw	a0,0(t1)
	lbu	a5,0(a5)
	slli	a5,a5,24
	srai	a5,a5,24
	sub	a0,a0,a5
	mul	a0,a0,s2
	addi	a0,a0,1024
	srli	a0,a0,11
	bltu	a0,s3,.L6
	mv	a0,s1
.L6:
 #APP
# 266 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x2b, 0x1, a0, a0, 1
# 0 "" 2
 #NO_APP
.L5:
 #APP
# 81 "/workspace/tests/softmax_cc/softmax_kernel.c" 1
	.insn s 0x7b, 0x2, a0, 0(t6)
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	li	a4,0
	mv	a5,t4
.L7:
 #APP
# 85 "/workspace/tests/softmax_cc/softmax_kernel.c" 1
	.insn i 0x5b, 0x2, a2, a5, 0
# 0 "" 2
 #NO_APP
	addi	a5,a5,4
	add	a4,a4,a2
	bne	a5,a1,.L7
	bleu	a3,a6,.L8
	bne	a4,zero,.L9
	li	a4,1
.L9:
 #APP
# 294 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x2b, 0x1, a4, a4, 11
# 0 "" 2
 #NO_APP
	and	a5,a4,s1
	mul	a5,a5,a0
	srli	a4,a4,16
	slli	a2,a6,7
	add	a2,a2,s0
	srl	a5,a5,a4
	addi	a5,a5,1
	srli	a5,a5,1
	sw	a5,0(a2)
.L8:
	addi	a7,a7,1
	add	a6,a6,t3
	add	t1,t1,t5
	bgtu	t0,a7,.L10
	lw	s0,384(tp)
	lw	s1,256(tp)
	lw	s2,128(tp)
	lw	s3,0(tp)
	li	a0,0
	addi	sp,sp,16
	addi	tp,tp,512
	jr	ra
.L15:
	li	a0,0
	ret
	.size	kernel_main, .-kernel_main
	.ident	"GCC: (13.2.0-11ubuntu1+12) 13.2.0"
