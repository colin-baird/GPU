	.file	"matmul_shared_kernel.c"
	.option nopic
	.attribute arch, "rv32i2p1_m2p0_zicsr2p0"
	.attribute unaligned_access, 0
	.attribute stack_align, 16
	.text
	.align	2
	.globl	kernel_main
	.type	kernel_main, @function
kernel_main:
	addi	sp,sp,-80
 #APP
# 103 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a7, 0xC01
# 0 "" 2
 #NO_APP
	sw	s4,60(sp)
	sw	s11,32(sp)
	slli	t2,a7,2
	li	t3,4
	sw	a3,4(sp)
 #APP
# 105 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a6, 0xC02
# 0 "" 2
 #NO_APP
	srli	t5,a7,2
	slli	s11,a6,4
	andi	s4,t2,12
	slli	a6,a4,2
 #APP
# 104 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t1, 0xC00
# 0 "" 2
 #NO_APP
	beq	t1,t3,.L2
	bgtu	t1,t3,.L3
	li	a3,2
	beq	t1,a3,.L4
	li	a3,3
	beq	t1,a3,.L5
	beq	t1,zero,.L116
	lw	t1,4(sp)
	li	a3,16
	bleu	t1,a3,.L11
	sw	s5,56(sp)
	addi	s5,t5,16
	mul	s5,s5,a5
	sw	s0,76(sp)
	slli	s0,a5,3
	add	s0,s0,a0
	add	a0,s4,a0
	slli	t1,t5,4
	slli	t6,a4,4
	add	a3,a7,t6
	add	a7,t1,s4
	sw	s3,64(sp)
	add	t2,a0,s5
	mul	a0,s11,a6
	li	s3,4096
	addi	s3,s3,-2048
	sw	s1,72(sp)
	sw	s2,68(sp)
	li	s1,4096
	li	s2,4096
	add	t3,a7,s3
	sw	s10,36(sp)
	addi	s2,s2,-1792
	mul	t1,t5,a4
	slli	t5,a4,3
	sw	a0,20(sp)
	addi	a0,t5,16
	addi	s1,s1,-1536
	add	s0,s0,s4
	slli	a3,a3,2
	slli	s10,a4,5
	sw	a0,28(sp)
	mv	a0,s3
	mul	t4,s11,a5
	add	t0,t1,s4
	sw	s9,40(sp)
	add	t1,a7,s2
	add	a3,a3,a2
	sw	s6,52(sp)
	sw	s7,48(sp)
	sw	s8,44(sp)
	add	a7,a7,s1
	add	s0,s0,s5
	mv	s3,t4
	add	s9,t6,a6
	mv	t4,t0
	sub	s10,s10,a6
	li	a2,16
	sw	s11,24(sp)
	mv	t0,s3
.L20:
	beq	a4,zero,.L30
	lw	s3,28(sp)
	add	s7,a6,a3
	add	s6,t6,a3
	add	s11,s3,t4
	mv	s5,t4
	mv	s4,a3
	li	s8,0
	sw	a2,8(sp)
	sw	t4,12(sp)
	sw	a3,16(sp)
.L29:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 16
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 17
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 18
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 19
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 20
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 21
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 22
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 23
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 24
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 25
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 26
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 27
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 28
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 29
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 30
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 31
# 0 "" 2
 #NO_APP
	li	a2,0
	add	a3,a1,s5
	sub	s3,s11,s5
	beq	a5,zero,.L32
.L31:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t4,a2,t2
	lw	t4,0(t4)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 0(t3)
# 0 "" 2
 #NO_APP
	add	t4,a2,s0
	lw	t4,0(t4)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 128(t3)
# 0 "" 2
 #NO_APP
	lw	t4,0(a3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 0(t1)
# 0 "" 2
 #NO_APP
	add	t4,t5,a3
	lw	t4,0(t4)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t4,16(a3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 0(a7)
# 0 "" 2
 #NO_APP
	add	t4,s3,a3
	lw	t4,0(t4)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 128(a7)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s2, a0, 16
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s1, a0, 16
# 0 "" 2
 #NO_APP
	addi	a2,a2,16
	add	a3,a3,t6
	bgtu	a5,a2,.L31
.L32:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a3, x0, 16
# 0 "" 2
 #NO_APP
	sw	a3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a3, x0, 17
# 0 "" 2
 #NO_APP
	sw	a3,0(s7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 18
# 0 "" 2
 #NO_APP
	add	a3,t5,s4
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 19
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 20
# 0 "" 2
 #NO_APP
	sw	a2,0(s6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 21
# 0 "" 2
 #NO_APP
	add	a3,a3,t5
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 22
# 0 "" 2
 #NO_APP
	add	a2,s9,s7
	sw	t4,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 23
# 0 "" 2
 #NO_APP
	add	a3,a3,t5
	sw	t4,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 24
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	t4,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 25
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	t4,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 26
# 0 "" 2
 #NO_APP
	add	a2,t6,a2
	sw	t4,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 27
# 0 "" 2
 #NO_APP
	add	a2,s10,s6
	sw	t4,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 28
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t4,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 29
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t4,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 30
# 0 "" 2
 #NO_APP
	add	a3,a3,s9
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 31
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	a2,0(a3)
	addi	s8,s8,32
	addi	s4,s4,128
	addi	s7,s7,128
	addi	s6,s6,128
	addi	s5,s5,32
	addi	s11,s11,32
	bgtu	a4,s8,.L29
	lw	a2,8(sp)
	lw	t4,12(sp)
	lw	a3,16(sp)
.L30:
	lw	s3,24(sp)
	add	t2,t2,t0
	add	s0,s0,t0
	add	a2,a2,s3
	lw	s3,20(sp)
	add	a3,a3,s3
	lw	s3,4(sp)
	bgtu	s3,a2,.L20
	j	.L114
.L3:
	li	a3,6
	beq	t1,a3,.L8
	li	a3,7
	beq	t1,a3,.L9
	li	a3,5
	bne	t1,a3,.L11
	lw	t1,4(sp)
	li	a3,80
	bleu	t1,a3,.L11
	add	a3,a6,a4
	slli	a3,a3,4
	mul	t4,t5,a4
	add	a3,a3,a7
	sw	s5,56(sp)
	slli	a7,a4,5
	addi	s5,t5,80
	slli	a3,a3,2
	add	a3,a3,a2
	sub	a2,a7,a6
	sw	s1,72(sp)
	slli	s1,a5,3
	mul	t6,s11,a5
	slli	t1,t5,4
	add	s1,s1,a0
	slli	t0,a4,3
	add	t1,t1,s4
	add	a0,s4,a0
	add	s1,s1,s4
	sw	s0,76(sp)
	sw	s2,68(sp)
	add	s0,t4,s4
	mul	s5,s5,a5
	addi	s4,t0,16
	sw	s3,64(sp)
	li	t3,12288
	li	s3,12288
	li	s2,12288
	addi	t3,t3,-2048
	addi	s3,s3,-1792
	addi	s2,s2,-1536
	slli	t2,a4,4
	mul	a7,s11,a6
	sw	s4,28(sp)
	mv	s4,t6
	sw	s10,36(sp)
	add	t5,t1,t3
	add	t4,t1,s3
	mv	t6,s0
	sw	s6,52(sp)
	sw	s7,48(sp)
	sw	s8,44(sp)
	sw	a7,20(sp)
	sw	s9,40(sp)
	add	t1,t1,s2
	add	a0,a0,s5
	add	s1,s1,s5
	add	s10,t2,a6
	li	a7,80
	sw	s11,24(sp)
	mv	s0,s4
.L16:
	beq	a4,zero,.L54
	lw	s4,28(sp)
	add	s8,a6,a3
	add	s7,a3,t2
	add	s11,s4,t6
	mv	s6,t6
	mv	s5,a3
	li	s9,0
	sw	a7,8(sp)
	sw	t6,12(sp)
	sw	s0,16(sp)
.L53:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 80
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 81
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 82
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 83
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 84
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 85
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 86
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 87
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 88
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 89
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 90
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 91
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 92
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 93
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 94
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 95
# 0 "" 2
 #NO_APP
	li	t6,0
	add	a7,a1,s6
	sub	s4,s11,s6
	beq	a5,zero,.L56
.L55:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	s0,t6,a0
	lw	s0,0(s0)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 0(t5)
# 0 "" 2
 #NO_APP
	add	s0,t6,s1
	lw	s0,0(s0)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 128(t5)
# 0 "" 2
 #NO_APP
	lw	s0,0(a7)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 0(t4)
# 0 "" 2
 #NO_APP
	add	s0,t0,a7
	lw	s0,0(s0)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 128(t4)
# 0 "" 2
 #NO_APP
	lw	s0,16(a7)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 0(t1)
# 0 "" 2
 #NO_APP
	add	s0,s4,a7
	lw	s0,0(s0)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 128(t1)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s3, t3, 80
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s2, t3, 80
# 0 "" 2
 #NO_APP
	addi	t6,t6,16
	add	a7,a7,t2
	bgtu	a5,t6,.L55
.L56:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 80
# 0 "" 2
 #NO_APP
	sw	a7,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 81
# 0 "" 2
 #NO_APP
	sw	a7,0(s8)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 82
# 0 "" 2
 #NO_APP
	add	a7,s5,t0
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 83
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 84
# 0 "" 2
 #NO_APP
	sw	t6,0(s7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 85
# 0 "" 2
 #NO_APP
	add	a7,t0,a7
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 86
# 0 "" 2
 #NO_APP
	add	t6,s8,s10
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 87
# 0 "" 2
 #NO_APP
	add	a7,t0,a7
	sw	s0,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 88
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	s0,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 89
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	s0,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 90
# 0 "" 2
 #NO_APP
	add	t6,t6,t2
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 91
# 0 "" 2
 #NO_APP
	add	t6,s7,a2
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 92
# 0 "" 2
 #NO_APP
	add	t6,a6,t6
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 93
# 0 "" 2
 #NO_APP
	add	t6,a6,t6
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 94
# 0 "" 2
 #NO_APP
	add	a7,s10,a7
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 95
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	t6,0(a7)
	addi	s9,s9,32
	addi	s5,s5,128
	addi	s8,s8,128
	addi	s7,s7,128
	addi	s6,s6,32
	addi	s11,s11,32
	bgtu	a4,s9,.L53
	lw	a7,8(sp)
	lw	t6,12(sp)
	lw	s0,16(sp)
.L54:
	lw	s4,24(sp)
	add	a0,a0,s0
	add	s1,s1,s0
	add	a7,a7,s4
	lw	s4,20(sp)
	add	a3,a3,s4
	lw	s4,4(sp)
	bgtu	s4,a7,.L16
.L114:
	lw	s0,76(sp)
	lw	s1,72(sp)
	lw	s2,68(sp)
	lw	s3,64(sp)
	lw	s5,56(sp)
	lw	s6,52(sp)
	lw	s7,48(sp)
	lw	s8,44(sp)
	lw	s9,40(sp)
	lw	s10,36(sp)
.L11:
	lw	s4,60(sp)
	lw	s11,32(sp)
	li	a0,0
	addi	sp,sp,80
	jr	ra
.L4:
	lw	t1,4(sp)
	li	a3,32
	bleu	t1,a3,.L11
	addi	t3,t5,32
	mul	t3,t3,a5
	sw	s0,76(sp)
	slli	s0,a5,3
	add	s0,s0,a0
	slli	t6,a4,3
	add	a0,s4,a0
	add	s0,s0,s4
	slli	t1,t5,4
	sw	s10,36(sp)
	slli	s10,a4,5
	mul	t2,t5,a4
	add	a0,a0,t3
	add	s0,s0,t3
	addi	t3,t6,16
	sw	t3,28(sp)
	add	a3,s10,a7
	sw	s1,72(sp)
	sw	s2,68(sp)
	li	s1,4096
	li	s2,4096
	mul	t5,s11,a5
	add	a7,t1,s4
	add	t2,t2,s4
	sw	s3,64(sp)
	addi	s2,s2,256
	addi	s1,s1,512
	slli	a3,a3,2
	slli	t0,a4,4
	li	t1,4096
	sw	s9,40(sp)
	mul	t3,s11,a6
	mv	s3,t5
	add	t1,a7,t1
	add	t4,a7,s2
	add	a3,a3,a2
	mv	t5,t2
	sw	s5,56(sp)
	sw	s6,52(sp)
	sw	s7,48(sp)
	sw	s8,44(sp)
	sw	t3,20(sp)
	add	a7,a7,s1
	add	s9,t0,a6
	sub	s10,s10,a6
	li	a2,32
	li	t3,4096
	sw	s11,24(sp)
	mv	t2,s3
.L19:
	beq	a4,zero,.L36
	lw	s3,28(sp)
	add	s7,a6,a3
	add	s6,t0,a3
	add	s11,s3,t5
	mv	s5,t5
	mv	s4,a3
	li	s8,0
	sw	a2,8(sp)
	sw	t5,12(sp)
	sw	a3,16(sp)
.L35:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 32
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 33
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 34
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 35
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 36
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 37
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 38
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 39
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 40
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 41
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 42
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 43
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 44
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 45
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 46
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 47
# 0 "" 2
 #NO_APP
	li	a2,0
	add	a3,a1,s5
	sub	s3,s11,s5
	beq	a5,zero,.L38
.L37:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t5,a2,a0
	lw	t5,0(t5)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 0(t1)
# 0 "" 2
 #NO_APP
	add	t5,a2,s0
	lw	t5,0(t5)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t5,0(a3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 0(t4)
# 0 "" 2
 #NO_APP
	add	t5,t6,a3
	lw	t5,0(t5)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 128(t4)
# 0 "" 2
 #NO_APP
	lw	t5,16(a3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 0(a7)
# 0 "" 2
 #NO_APP
	add	t5,s3,a3
	lw	t5,0(t5)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 128(a7)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s2, t3, 32
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s1, t3, 32
# 0 "" 2
 #NO_APP
	addi	a2,a2,16
	add	a3,a3,t0
	bgtu	a5,a2,.L37
.L38:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a3, x0, 32
# 0 "" 2
 #NO_APP
	sw	a3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a3, x0, 33
# 0 "" 2
 #NO_APP
	sw	a3,0(s7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 34
# 0 "" 2
 #NO_APP
	add	a3,t6,s4
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 35
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 36
# 0 "" 2
 #NO_APP
	sw	a2,0(s6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 37
# 0 "" 2
 #NO_APP
	add	a3,a3,t6
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 38
# 0 "" 2
 #NO_APP
	add	a2,s9,s7
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 39
# 0 "" 2
 #NO_APP
	add	a3,a3,t6
	sw	t5,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 40
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	t5,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 41
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	t5,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 42
# 0 "" 2
 #NO_APP
	add	a2,t0,a2
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 43
# 0 "" 2
 #NO_APP
	add	a2,s10,s6
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 44
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 45
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 46
# 0 "" 2
 #NO_APP
	add	a3,a3,s9
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 47
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	a2,0(a3)
	addi	s8,s8,32
	addi	s4,s4,128
	addi	s7,s7,128
	addi	s6,s6,128
	addi	s5,s5,32
	addi	s11,s11,32
	bgtu	a4,s8,.L35
	lw	a2,8(sp)
	lw	t5,12(sp)
	lw	a3,16(sp)
.L36:
	lw	s3,24(sp)
	add	a0,a0,t2
	add	s0,s0,t2
	add	a2,a2,s3
	lw	s3,20(sp)
	add	a3,a3,s3
	lw	s3,4(sp)
	bgtu	s3,a2,.L19
	j	.L114
.L116:
	lw	a3,4(sp)
	beq	a3,zero,.L11
	mul	a3,t5,a5
	slli	a7,t5,4
	sw	s0,76(sp)
	slli	t6,a4,3
	slli	s0,a5,3
	add	s0,s0,a0
	sw	s3,64(sp)
	add	s0,s0,s4
	add	a7,a7,s4
	sw	s9,40(sp)
	mul	t1,t5,a4
	add	t5,s4,a3
	add	a0,t5,a0
	addi	t5,t6,16
	sw	t5,28(sp)
	slli	t0,a4,4
	slli	s9,a4,5
	add	s0,s0,a3
	add	a3,t2,a2
	sw	s1,72(sp)
	mul	t5,s11,a5
	add	t2,t1,s4
	sw	s2,68(sp)
	sw	s8,44(sp)
	sw	s5,56(sp)
	sw	s6,52(sp)
	sw	s7,48(sp)
	sw	s10,36(sp)
	addi	t4,a7,256
	addi	t3,a7,512
	mul	s3,s11,a6
	add	s8,t0,a6
	sub	s9,s9,a6
	li	a2,0
	li	s2,256
	li	t1,0
	li	s1,512
	sw	s11,24(sp)
	sw	s3,20(sp)
	mv	s3,t5
	mv	t5,t2
	mv	t2,s3
.L21:
	beq	a4,zero,.L24
	lw	s3,28(sp)
	add	s7,a6,a3
	add	s6,t0,a3
	add	s11,s3,t5
	mv	s5,t5
	mv	s4,a3
	li	s10,0
	sw	a2,8(sp)
	sw	t5,12(sp)
	sw	a3,16(sp)
.L23:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 0
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 1
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 2
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 3
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 4
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 5
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 6
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 7
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 8
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 9
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 10
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 11
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 12
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 13
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 14
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 15
# 0 "" 2
 #NO_APP
	li	a2,0
	add	a3,a1,s5
	sub	s3,s11,s5
	beq	a5,zero,.L26
.L25:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t5,a2,a0
	lw	t5,0(t5)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 0(a7)
# 0 "" 2
 #NO_APP
	add	t5,a2,s0
	lw	t5,0(t5)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 128(a7)
# 0 "" 2
 #NO_APP
	lw	t5,0(a3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 0(t4)
# 0 "" 2
 #NO_APP
	add	t5,t6,a3
	lw	t5,0(t5)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 128(t4)
# 0 "" 2
 #NO_APP
	lw	t5,16(a3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 0(t3)
# 0 "" 2
 #NO_APP
	add	t5,s3,a3
	lw	t5,0(t5)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t5, 128(t3)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s2, t1, 0
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s1, t1, 0
# 0 "" 2
 #NO_APP
	addi	a2,a2,16
	add	a3,a3,t0
	bgtu	a5,a2,.L25
.L26:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a3, x0, 0
# 0 "" 2
 #NO_APP
	sw	a3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a3, x0, 1
# 0 "" 2
 #NO_APP
	sw	a3,0(s7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 2
# 0 "" 2
 #NO_APP
	add	a3,t6,s4
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 3
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 4
# 0 "" 2
 #NO_APP
	sw	a2,0(s6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 5
# 0 "" 2
 #NO_APP
	add	a3,a3,t6
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 6
# 0 "" 2
 #NO_APP
	add	a2,s8,s7
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 7
# 0 "" 2
 #NO_APP
	add	a3,a3,t6
	sw	t5,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 8
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	t5,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 9
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	t5,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 10
# 0 "" 2
 #NO_APP
	add	a2,t0,a2
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 11
# 0 "" 2
 #NO_APP
	add	a2,s9,s6
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 12
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 13
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t5,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 14
# 0 "" 2
 #NO_APP
	add	a3,a3,s8
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 15
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	a2,0(a3)
	addi	s10,s10,32
	addi	s4,s4,128
	addi	s7,s7,128
	addi	s6,s6,128
	addi	s5,s5,32
	addi	s11,s11,32
	bgtu	a4,s10,.L23
	lw	a2,8(sp)
	lw	t5,12(sp)
	lw	a3,16(sp)
.L24:
	lw	s3,24(sp)
	add	a0,a0,t2
	add	s0,s0,t2
	add	a2,a2,s3
	lw	s3,20(sp)
	add	a3,a3,s3
	lw	s3,4(sp)
	bgtu	s3,a2,.L21
	j	.L114
.L9:
	lw	t1,4(sp)
	li	a3,112
	bleu	t1,a3,.L11
	slli	t0,a4,3
	sub	a3,t0,a4
	slli	a3,a3,4
	add	a7,a3,a7
	sw	s0,76(sp)
	slli	s0,a5,3
	add	s0,s0,a0
	add	a3,s4,a0
	slli	a0,a7,2
	mul	t4,t5,a4
	sw	s3,64(sp)
	add	a0,a0,a2
	addi	s3,t5,112
	slli	t1,t5,4
	sw	s1,72(sp)
	sw	s2,68(sp)
	li	t3,16384
	li	s2,16384
	li	s1,16384
	mul	a2,s11,a6
	add	t1,t1,s4
	add	a7,t4,s4
	sw	s10,36(sp)
	addi	t3,t3,-2048
	addi	s2,s2,-1792
	addi	s1,s1,-1536
	add	s0,s0,s4
	slli	t2,a4,4
	slli	s10,a4,5
	mul	s3,s3,a5
	sw	a2,16(sp)
	addi	a2,t0,16
	sw	s9,40(sp)
	add	t5,t1,t3
	sw	a7,24(sp)
	add	t4,t1,s2
	sw	s5,56(sp)
	sw	s6,52(sp)
	sw	s7,48(sp)
	mul	t6,s11,a5
	sw	s8,44(sp)
	add	t1,t1,s1
	add	a3,a3,s3
	add	s0,s0,s3
	add	s9,t2,a6
	sub	s10,s10,a6
	li	a7,112
	sw	a2,28(sp)
	sw	s11,20(sp)
.L13:
	beq	a4,zero,.L66
	lw	a2,28(sp)
	lw	s5,24(sp)
	add	s7,a6,a0
	add	s6,a0,t2
	add	s11,a2,s5
	mv	s4,a0
	li	s8,0
	sw	a7,8(sp)
	sw	t6,12(sp)
.L65:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 112
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 113
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 114
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 115
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 116
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 117
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 118
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 119
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 120
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 121
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 122
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 123
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 124
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 125
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 126
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 127
# 0 "" 2
 #NO_APP
	li	a7,0
	add	a2,a1,s5
	sub	s3,s11,s5
	beq	a5,zero,.L68
.L67:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t6,a7,a3
	lw	t6,0(t6)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t6, 0(t5)
# 0 "" 2
 #NO_APP
	add	t6,a7,s0
	lw	t6,0(t6)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t6, 128(t5)
# 0 "" 2
 #NO_APP
	lw	t6,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t6, 0(t4)
# 0 "" 2
 #NO_APP
	add	t6,t0,a2
	lw	t6,0(t6)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t6, 128(t4)
# 0 "" 2
 #NO_APP
	lw	t6,16(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t6, 0(t1)
# 0 "" 2
 #NO_APP
	add	t6,s3,a2
	lw	t6,0(t6)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t6, 128(t1)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s2, t3, 112
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s1, t3, 112
# 0 "" 2
 #NO_APP
	addi	a7,a7,16
	add	a2,a2,t2
	bgtu	a5,a7,.L67
.L68:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 112
# 0 "" 2
 #NO_APP
	sw	a2,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 113
# 0 "" 2
 #NO_APP
	sw	a2,0(s7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 114
# 0 "" 2
 #NO_APP
	add	a2,s4,t0
	sw	a7,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 115
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	a7,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 116
# 0 "" 2
 #NO_APP
	sw	a7,0(s6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 117
# 0 "" 2
 #NO_APP
	add	a2,t0,a2
	sw	a7,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 118
# 0 "" 2
 #NO_APP
	add	a7,s7,s9
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 119
# 0 "" 2
 #NO_APP
	add	a2,t0,a2
	sw	t6,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 120
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t6,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 121
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t6,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 122
# 0 "" 2
 #NO_APP
	add	a7,a7,t2
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 123
# 0 "" 2
 #NO_APP
	add	a7,s6,s10
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 124
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 125
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 126
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a7,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 127
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	a7,0(a2)
	addi	s8,s8,32
	addi	s4,s4,128
	addi	s7,s7,128
	addi	s6,s6,128
	addi	s5,s5,32
	addi	s11,s11,32
	bgtu	a4,s8,.L65
	lw	a7,8(sp)
	lw	t6,12(sp)
.L66:
	lw	a2,20(sp)
	add	a3,a3,t6
	add	s0,s0,t6
	add	a7,a7,a2
	lw	a2,16(sp)
	add	a0,a0,a2
	lw	a2,4(sp)
	bgtu	a2,a7,.L13
	j	.L114
.L2:
	lw	t1,4(sp)
	li	a3,64
	bleu	t1,a3,.L11
	slli	a3,a4,6
	add	a3,a3,a7
	sw	s3,64(sp)
	slli	a3,a3,2
	addi	s3,t5,64
	mul	s3,s3,a5
	slli	t1,t5,4
	add	a3,a3,a2
	sw	s0,76(sp)
	slli	s0,a5,3
	add	s0,s0,a0
	sw	s1,72(sp)
	add	a0,s4,a0
	sw	s2,68(sp)
	li	s1,8192
	mul	a7,t5,a4
	li	s2,8192
	slli	t6,a4,3
	add	s0,s0,s4
	add	t1,t1,s4
	sw	s10,36(sp)
	addi	s2,s2,256
	addi	s1,s1,512
	slli	t0,a4,4
	slli	s10,a4,5
	mul	t5,s11,a5
	add	t2,a7,s4
	li	t3,8192
	add	a7,a0,s3
	add	s0,s0,s3
	sw	s9,40(sp)
	add	t3,t1,t3
	add	t4,t1,s2
	sw	s5,56(sp)
	sw	s6,52(sp)
	mul	a2,s11,a6
	mv	s3,t5
	sw	s7,48(sp)
	mv	t5,t2
	sw	s8,44(sp)
	add	t1,t1,s1
	add	s9,t0,a6
	sub	s10,s10,a6
	li	a0,64
	sw	s11,24(sp)
	sw	a2,20(sp)
	addi	a2,t6,16
	sw	a2,28(sp)
	mv	t2,s3
	li	a2,8192
.L17:
	beq	a4,zero,.L48
	lw	s3,28(sp)
	add	s7,a6,a3
	add	s6,a3,t0
	add	s11,s3,t5
	mv	s5,t5
	mv	s4,a3
	li	s8,0
	sw	t5,8(sp)
	sw	a0,12(sp)
	sw	t2,16(sp)
.L47:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 64
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 65
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 66
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 67
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 68
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 69
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 70
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 71
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 72
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 73
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 74
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 75
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 76
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 77
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 78
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 79
# 0 "" 2
 #NO_APP
	li	t5,0
	add	a0,a1,s5
	sub	s3,s11,s5
	beq	a5,zero,.L50
.L49:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t2,a7,t5
	lw	t2,0(t2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 0(t3)
# 0 "" 2
 #NO_APP
	add	t2,t5,s0
	lw	t2,0(t2)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(t3)
# 0 "" 2
 #NO_APP
	lw	t2,0(a0)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 0(t4)
# 0 "" 2
 #NO_APP
	add	t2,a0,t6
	lw	t2,0(t2)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(t4)
# 0 "" 2
 #NO_APP
	lw	t2,16(a0)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 0(t1)
# 0 "" 2
 #NO_APP
	add	t2,s3,a0
	lw	t2,0(t2)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(t1)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s2, a2, 64
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s1, a2, 64
# 0 "" 2
 #NO_APP
	addi	t5,t5,16
	add	a0,a0,t0
	bgtu	a5,t5,.L49
.L50:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a0, x0, 64
# 0 "" 2
 #NO_APP
	sw	a0,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a0, x0, 65
# 0 "" 2
 #NO_APP
	sw	a0,0(s7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 66
# 0 "" 2
 #NO_APP
	add	a0,t6,s4
	sw	t5,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 67
# 0 "" 2
 #NO_APP
	add	a0,a6,a0
	sw	t5,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 68
# 0 "" 2
 #NO_APP
	sw	t5,0(s6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 69
# 0 "" 2
 #NO_APP
	add	a0,t6,a0
	sw	t5,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 70
# 0 "" 2
 #NO_APP
	add	t5,s7,s9
	sw	t2,0(t5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 71
# 0 "" 2
 #NO_APP
	add	a0,t6,a0
	sw	t2,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 72
# 0 "" 2
 #NO_APP
	add	a0,a6,a0
	sw	t2,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 73
# 0 "" 2
 #NO_APP
	add	a0,a6,a0
	sw	t2,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 74
# 0 "" 2
 #NO_APP
	add	t5,t5,t0
	sw	t2,0(t5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 75
# 0 "" 2
 #NO_APP
	add	t5,s6,s10
	sw	t2,0(t5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 76
# 0 "" 2
 #NO_APP
	add	t5,a6,t5
	sw	t2,0(t5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 77
# 0 "" 2
 #NO_APP
	add	t5,a6,t5
	sw	t2,0(t5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 78
# 0 "" 2
 #NO_APP
	add	a0,a0,s9
	sw	t5,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t5, x0, 79
# 0 "" 2
 #NO_APP
	add	a0,a6,a0
	sw	t5,0(a0)
	addi	s8,s8,32
	addi	s4,s4,128
	addi	s7,s7,128
	addi	s6,s6,128
	addi	s5,s5,32
	addi	s11,s11,32
	bgtu	a4,s8,.L47
	lw	t5,8(sp)
	lw	a0,12(sp)
	lw	t2,16(sp)
.L48:
	lw	s3,24(sp)
	add	a7,a7,t2
	add	s0,s0,t2
	add	a0,a0,s3
	lw	s3,20(sp)
	add	a3,a3,s3
	lw	s3,4(sp)
	bgtu	s3,a0,.L17
	j	.L114
.L8:
	lw	t1,4(sp)
	li	a3,96
	bleu	t1,a3,.L11
	slli	a3,a4,1
	add	a3,a3,a4
	slli	a3,a3,5
	add	a7,a3,a7
	addi	t4,t5,96
	sw	s1,72(sp)
	slli	s1,a5,3
	mul	t4,t4,a5
	add	a3,s4,a0
	slli	t1,t5,4
	add	s1,s1,a0
	slli	a0,a7,2
	slli	a7,a4,5
	add	a0,a0,a2
	sub	a2,a7,a6
	add	s1,s1,s4
	sw	s2,68(sp)
	mul	t5,t5,a4
	sw	s3,64(sp)
	li	s2,12288
	li	s3,12288
	slli	t0,a4,3
	add	t1,t1,s4
	sw	s0,76(sp)
	addi	s3,s3,256
	addi	s2,s2,512
	slli	t2,a4,4
	mul	t6,s11,a5
	add	s0,t5,s4
	li	t3,12288
	add	a3,a3,t4
	add	s1,s1,t4
	addi	t4,t0,16
	sw	s10,36(sp)
	add	t3,t1,t3
	add	t5,t1,s3
	sw	t4,28(sp)
	mul	a7,s11,a6
	mv	s4,t6
	sw	s5,56(sp)
	mv	t6,s0
	sw	s6,52(sp)
	sw	s7,48(sp)
	sw	s8,44(sp)
	sw	s9,40(sp)
	add	t1,t1,s2
	add	s10,t2,a6
	sw	a7,20(sp)
	li	t4,12288
	li	a7,96
	sw	s11,24(sp)
	mv	s0,s4
.L15:
	beq	a4,zero,.L60
	lw	s4,28(sp)
	add	s8,a6,a0
	add	s7,a0,t2
	add	s11,s4,t6
	mv	s6,t6
	mv	s5,a0
	li	s9,0
	sw	a7,8(sp)
	sw	t6,12(sp)
	sw	s0,16(sp)
.L59:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 96
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 97
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 98
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 99
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 100
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 101
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 102
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 103
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 104
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 105
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 106
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 107
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 108
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 109
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 110
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 111
# 0 "" 2
 #NO_APP
	li	t6,0
	add	a7,a1,s6
	sub	s4,s11,s6
	beq	a5,zero,.L62
.L61:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	s0,t6,a3
	lw	s0,0(s0)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 0(t3)
# 0 "" 2
 #NO_APP
	add	s0,t6,s1
	lw	s0,0(s0)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 128(t3)
# 0 "" 2
 #NO_APP
	lw	s0,0(a7)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 0(t5)
# 0 "" 2
 #NO_APP
	add	s0,t0,a7
	lw	s0,0(s0)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 128(t5)
# 0 "" 2
 #NO_APP
	lw	s0,16(a7)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 0(t1)
# 0 "" 2
 #NO_APP
	add	s0,s4,a7
	lw	s0,0(s0)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, s0, 128(t1)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s3, t4, 96
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s2, t4, 96
# 0 "" 2
 #NO_APP
	addi	t6,t6,16
	add	a7,a7,t2
	bgtu	a5,t6,.L61
.L62:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 96
# 0 "" 2
 #NO_APP
	sw	a7,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a7, x0, 97
# 0 "" 2
 #NO_APP
	sw	a7,0(s8)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 98
# 0 "" 2
 #NO_APP
	add	a7,s5,t0
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 99
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 100
# 0 "" 2
 #NO_APP
	sw	t6,0(s7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 101
# 0 "" 2
 #NO_APP
	add	a7,t0,a7
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 102
# 0 "" 2
 #NO_APP
	add	t6,s8,s10
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 103
# 0 "" 2
 #NO_APP
	add	a7,t0,a7
	sw	s0,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 104
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	s0,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 105
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	s0,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 106
# 0 "" 2
 #NO_APP
	add	t6,t6,t2
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 107
# 0 "" 2
 #NO_APP
	add	t6,s7,a2
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 108
# 0 "" 2
 #NO_APP
	add	t6,a6,t6
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, s0, x0, 109
# 0 "" 2
 #NO_APP
	add	t6,a6,t6
	sw	s0,0(t6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 110
# 0 "" 2
 #NO_APP
	add	a7,s10,a7
	sw	t6,0(a7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t6, x0, 111
# 0 "" 2
 #NO_APP
	add	a7,a6,a7
	sw	t6,0(a7)
	addi	s9,s9,32
	addi	s5,s5,128
	addi	s8,s8,128
	addi	s7,s7,128
	addi	s6,s6,32
	addi	s11,s11,32
	bgtu	a4,s9,.L59
	lw	a7,8(sp)
	lw	t6,12(sp)
	lw	s0,16(sp)
.L60:
	lw	s4,24(sp)
	add	a3,a3,s0
	add	s1,s1,s0
	add	a7,a7,s4
	lw	s4,20(sp)
	add	a0,a0,s4
	lw	s4,4(sp)
	bgtu	s4,a7,.L15
	j	.L114
.L5:
	lw	t1,4(sp)
	li	a3,48
	bleu	t1,a3,.L11
	slli	a3,a4,1
	add	a3,a3,a4
	sw	s3,64(sp)
	slli	a3,a3,4
	addi	s3,t5,48
	mul	s3,s3,a5
	add	a3,a3,a7
	slli	a3,a3,2
	slli	t3,t5,4
	add	a3,a3,a2
	sw	s0,76(sp)
	slli	s0,a5,3
	add	s0,s0,a0
	slli	t6,a4,3
	add	a0,s4,a0
	mul	t2,t5,a4
	add	s0,s0,s4
	sw	s1,72(sp)
	sw	s2,68(sp)
	li	t1,8192
	li	s2,8192
	li	s1,8192
	add	a0,a0,s3
	add	s0,s0,s3
	addi	s3,t6,16
	mul	t5,s11,a5
	add	t2,t2,s4
	add	a7,t3,s4
	sw	s10,36(sp)
	addi	t1,t1,-2048
	addi	s2,s2,-1792
	addi	s1,s1,-1536
	slli	t0,a4,4
	slli	s10,a4,5
	sw	s3,28(sp)
	mul	a2,s11,a6
	mv	s3,t2
	sw	s9,40(sp)
	add	t4,a7,t1
	add	t3,a7,s2
	mv	t2,t5
	sw	s5,56(sp)
	sw	s6,52(sp)
	sw	s7,48(sp)
	sw	s8,44(sp)
	sw	a2,20(sp)
	add	a7,a7,s1
	add	s9,t0,a6
	sub	s10,s10,a6
	li	a2,48
	sw	s11,24(sp)
	mv	t5,s3
.L18:
	beq	a4,zero,.L42
	lw	s3,28(sp)
	add	s7,a6,a3
	add	s6,t0,a3
	add	s11,s3,t5
	mv	s5,t5
	mv	s4,a3
	li	s8,0
	sw	a3,8(sp)
	sw	a2,12(sp)
	sw	t2,16(sp)
.L41:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 48
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 49
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 50
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 51
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 52
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 53
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 54
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 55
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 56
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 57
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 58
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 59
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 60
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 61
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 62
# 0 "" 2
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 63
# 0 "" 2
 #NO_APP
	li	a2,0
	add	a3,a1,s5
	sub	s3,s11,s5
	beq	a5,zero,.L44
.L43:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t2,a0,a2
	lw	t2,0(t2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 0(t4)
# 0 "" 2
 #NO_APP
	add	t2,s0,a2
	lw	t2,0(t2)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(t4)
# 0 "" 2
 #NO_APP
	lw	t2,0(a3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 0(t3)
# 0 "" 2
 #NO_APP
	add	t2,t6,a3
	lw	t2,0(t2)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(t3)
# 0 "" 2
 #NO_APP
	lw	t2,16(a3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 0(a7)
# 0 "" 2
 #NO_APP
	add	t2,s3,a3
	lw	t2,0(t2)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(a7)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s2, t1, 48
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s1, t1, 48
# 0 "" 2
 #NO_APP
	addi	a2,a2,16
	add	a3,a3,t0
	bgtu	a5,a2,.L43
.L44:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a3, x0, 48
# 0 "" 2
 #NO_APP
	sw	a3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a3, x0, 49
# 0 "" 2
 #NO_APP
	sw	a3,0(s7)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 50
# 0 "" 2
 #NO_APP
	add	a3,t6,s4
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 51
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 52
# 0 "" 2
 #NO_APP
	sw	a2,0(s6)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 53
# 0 "" 2
 #NO_APP
	add	a3,a3,t6
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 54
# 0 "" 2
 #NO_APP
	add	a2,s9,s7
	sw	t2,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 55
# 0 "" 2
 #NO_APP
	add	a3,a3,t6
	sw	t2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 56
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	t2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 57
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	t2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 58
# 0 "" 2
 #NO_APP
	add	a2,t0,a2
	sw	t2,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 59
# 0 "" 2
 #NO_APP
	add	a2,s10,s6
	sw	t2,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 60
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t2,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t2, x0, 61
# 0 "" 2
 #NO_APP
	add	a2,a6,a2
	sw	t2,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 62
# 0 "" 2
 #NO_APP
	add	a3,a3,s9
	sw	a2,0(a3)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 63
# 0 "" 2
 #NO_APP
	add	a3,a6,a3
	sw	a2,0(a3)
	addi	s8,s8,32
	addi	s4,s4,128
	addi	s7,s7,128
	addi	s6,s6,128
	addi	s5,s5,32
	addi	s11,s11,32
	bgtu	a4,s8,.L41
	lw	a3,8(sp)
	lw	a2,12(sp)
	lw	t2,16(sp)
.L42:
	lw	s3,24(sp)
	add	a0,a0,t2
	add	s0,s0,t2
	add	a2,a2,s3
	lw	s3,20(sp)
	add	a3,a3,s3
	lw	s3,4(sp)
	bgtu	s3,a2,.L18
	j	.L114
	.size	kernel_main, .-kernel_main
	.ident	"GCC: (13.2.0-11ubuntu1+12) 13.2.0"
