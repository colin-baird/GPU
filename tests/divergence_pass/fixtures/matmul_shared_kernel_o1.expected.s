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
	addi	sp,sp,-112
	sw	s3,96(sp)
	mv	s3,a1
	sw	a2,24(sp)
	sw	a3,20(sp)
 #APP
# 104 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a7, 0xC00
# 0 "" 2
 #NO_APP
	sw	a7,12(sp)
 #APP
# 103 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t3, 0xC01
# 0 "" 2
# 105 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a3, 0xC02
# 0 "" 2
 #NO_APP
	slli	a3,a3,4
	sw	a3,16(sp)
	srli	a1,t3,2
	slli	a2,t3,2
	andi	a2,a2,12
	slli	a3,a4,2
	li	a6,4
	beq	a7,a6,.L2
	bgtu	a7,a6,.L3
	li	a6,2
	beq	a7,a6,.L4
	bgtu	a7,a6,.L5
	beq	a7,zero,.L86
	li	a6,16
	lw	a7,20(sp)
	bleu	a7,a6,.L11
	sw	s0,108(sp)
	sw	s1,104(sp)
	sw	s2,100(sp)
	sw	s4,92(sp)
	sw	s5,88(sp)
	sw	s6,84(sp)
	sw	s7,80(sp)
	sw	s8,76(sp)
	sw	s9,72(sp)
	sw	s10,68(sp)
	sw	s11,64(sp)
	slli	a6,a1,4
	add	a6,a6,a2
	li	t1,4096
	addi	t1,t1,-2048
	add	t1,a6,t1
	mul	a7,a1,a4
	add	t4,a7,a2
	sw	t4,48(sp)
	li	a7,4096
	addi	a7,a7,-1792
	add	a7,a6,a7
	slli	s1,a4,3
	addi	t4,t4,16
	sw	t4,12(sp)
	li	t5,4096
	addi	t5,t5,-1536
	add	a6,a6,t5
	lw	t4,16(sp)
	mul	t5,t4,a4
	sw	t5,44(sp)
	slli	s2,a4,4
	add	t3,t3,s2
	mul	t5,t4,a5
	addi	a1,a1,16
	mul	a1,a1,a5
	add	t0,a2,a0
	add	t0,t0,a1
	slli	t6,a5,3
	add	t6,t6,a0
	add	t6,t6,a2
	add	t6,t6,a1
	slli	s9,a3,3
	add	a2,s9,a3
	lw	a1,24(sp)
	add	a2,a2,a1
	sw	a2,52(sp)
	slli	s11,a3,1
	slli	s10,a3,2
	sub	s10,a3,s10
	sub	s9,s9,a3
	li	a2,16
	addi	t4,s1,16
	li	s0,4096
	addi	s0,s0,-1792
	li	a0,4096
	addi	a0,a0,-2048
	li	t2,4096
	addi	t2,t2,-1536
	neg	a1,a3
	slli	s8,a1,2
	mv	a1,a2
	mv	a2,t5
	sw	s3,28(sp)
	sw	t4,56(sp)
	j	.L18
.L3:
	li	a6,6
	lw	a7,12(sp)
	beq	a7,a6,.L8
	li	a6,7
	beq	a7,a6,.L9
	li	a6,5
	bne	a7,a6,.L11
	li	a6,80
	lw	a7,20(sp)
	bleu	a7,a6,.L11
	sw	s0,108(sp)
	sw	s1,104(sp)
	sw	s2,100(sp)
	sw	s4,92(sp)
	sw	s5,88(sp)
	sw	s6,84(sp)
	sw	s7,80(sp)
	sw	s8,76(sp)
	sw	s9,72(sp)
	sw	s10,68(sp)
	sw	s11,64(sp)
	slli	a6,a1,4
	add	a6,a6,a2
	li	t1,12288
	addi	t1,t1,-2048
	add	t1,a6,t1
	mul	a7,a1,a4
	add	t4,a7,a2
	sw	t4,48(sp)
	li	a7,12288
	addi	a7,a7,-1792
	add	a7,a6,a7
	slli	s1,a4,3
	addi	t4,t4,16
	sw	t4,12(sp)
	li	t5,12288
	addi	t5,t5,-1536
	add	a6,a6,t5
	lw	t4,16(sp)
	mul	t5,t4,a4
	sw	t5,44(sp)
	slli	t5,a4,2
	add	t5,t5,a4
	slli	t5,t5,4
	add	t3,t5,t3
	mul	t5,t4,a5
	addi	a1,a1,80
	mul	a1,a1,a5
	add	t0,a2,a0
	add	t0,t0,a1
	slli	t6,a5,3
	add	t6,t6,a0
	add	t6,t6,a2
	add	t6,t6,a1
	slli	s9,a3,3
	add	a2,s9,a3
	lw	a1,24(sp)
	add	a2,a2,a1
	sw	a2,52(sp)
	slli	s2,a4,4
	slli	s11,a3,1
	slli	s10,a3,2
	sub	s10,a3,s10
	sub	s9,s9,a3
	li	a2,80
	addi	t4,s1,16
	li	s0,12288
	addi	s0,s0,-1792
	li	a0,12288
	addi	a0,a0,-2048
	li	t2,12288
	addi	t2,t2,-1536
	neg	a1,a3
	slli	s8,a1,2
	mv	a1,a2
	mv	a2,t5
	sw	s3,28(sp)
	sw	t4,56(sp)
	j	.L14
.L9:
	li	a6,112
	lw	a7,20(sp)
	bleu	a7,a6,.L11
	sw	s0,108(sp)
	sw	s1,104(sp)
	sw	s2,100(sp)
	sw	s4,92(sp)
	sw	s5,88(sp)
	sw	s6,84(sp)
	sw	s7,80(sp)
	sw	s8,76(sp)
	sw	s9,72(sp)
	sw	s10,68(sp)
	sw	s11,64(sp)
	slli	a6,a1,4
	add	a6,a6,a2
	li	t1,16384
	addi	t1,t1,-2048
	add	t1,a6,t1
	mul	a7,a1,a4
	add	t4,a7,a2
	sw	t4,48(sp)
	li	a7,16384
	addi	a7,a7,-1792
	add	a7,a6,a7
	slli	s1,a4,3
	addi	t4,t4,16
	sw	t4,12(sp)
	li	t5,16384
	addi	t5,t5,-1536
	add	a6,a6,t5
	lw	t4,16(sp)
	mul	t5,t4,a4
	sw	t5,44(sp)
	sub	t5,s1,a4
	slli	t5,t5,4
	add	t5,t5,t3
	mul	t6,t4,a5
	addi	a1,a1,112
	mul	a1,a1,a5
	add	t2,a2,a0
	add	t2,t2,a1
	slli	t0,a5,3
	add	t0,t0,a0
	add	t0,t0,a2
	add	t0,t0,a1
	slli	s9,a3,3
	add	a2,s9,a3
	lw	a1,24(sp)
	add	a2,a2,a1
	sw	a2,52(sp)
	slli	s2,a4,4
	slli	s11,a3,1
	slli	s10,a3,2
	sub	s10,a3,s10
	sub	s9,s9,a3
	li	a2,112
	addi	t4,s1,16
	li	s0,16384
	addi	s0,s0,-1792
	li	t3,16384
	addi	t3,t3,-2048
	li	a1,16384
	addi	a1,a1,-1536
	neg	a0,a3
	slli	s8,a0,2
	mv	a0,a2
	mv	a2,t6
	sw	s3,28(sp)
	sw	t4,56(sp)
	j	.L12
.L8:
	li	a6,96
	lw	a7,20(sp)
	bleu	a7,a6,.L11
	sw	s0,108(sp)
	sw	s1,104(sp)
	sw	s2,100(sp)
	sw	s4,92(sp)
	sw	s5,88(sp)
	sw	s6,84(sp)
	sw	s7,80(sp)
	sw	s8,76(sp)
	sw	s9,72(sp)
	sw	s10,68(sp)
	sw	s11,64(sp)
	slli	a6,a1,4
	add	a6,a6,a2
	li	t1,12288
	add	t1,a6,t1
	mul	a7,a1,a4
	add	t4,a7,a2
	sw	t4,48(sp)
	li	a7,12288
	addi	a7,a7,256
	add	a7,a6,a7
	slli	s1,a4,3
	addi	t4,t4,16
	sw	t4,12(sp)
	li	t5,12288
	addi	t5,t5,512
	add	a6,a6,t5
	lw	t4,16(sp)
	mul	t5,t4,a4
	sw	t5,44(sp)
	slli	t5,a4,1
	add	t5,t5,a4
	slli	t5,t5,5
	add	t3,t5,t3
	mul	t5,t4,a5
	addi	a1,a1,96
	mul	a1,a1,a5
	add	t0,a2,a0
	add	t0,t0,a1
	slli	t6,a5,3
	add	t6,t6,a0
	add	t6,t6,a2
	add	t6,t6,a1
	slli	s9,a3,3
	add	a2,s9,a3
	lw	a1,24(sp)
	add	a2,a2,a1
	sw	a2,52(sp)
	slli	s2,a4,4
	slli	s11,a3,1
	slli	s10,a3,2
	sub	s10,a3,s10
	sub	s9,s9,a3
	li	a2,96
	addi	t4,s1,16
	li	a0,12288
	li	s0,12288
	addi	s0,s0,256
	li	t2,12288
	addi	t2,t2,512
	neg	a1,a3
	slli	s8,a1,2
	mv	a1,a2
	mv	a2,t5
	sw	s3,28(sp)
	sw	t4,56(sp)
	j	.L13
.L2:
	li	a6,64
	lw	a7,20(sp)
	bleu	a7,a6,.L11
	sw	s0,108(sp)
	sw	s1,104(sp)
	sw	s2,100(sp)
	sw	s4,92(sp)
	sw	s5,88(sp)
	sw	s6,84(sp)
	sw	s7,80(sp)
	sw	s8,76(sp)
	sw	s9,72(sp)
	sw	s10,68(sp)
	sw	s11,64(sp)
	slli	a6,a1,4
	add	a6,a6,a2
	li	t1,8192
	add	t1,a6,t1
	mul	a7,a1,a4
	add	t4,a7,a2
	sw	t4,48(sp)
	li	a7,8192
	addi	a7,a7,256
	add	a7,a6,a7
	slli	s1,a4,3
	addi	t4,t4,16
	sw	t4,12(sp)
	li	t5,8192
	addi	t5,t5,512
	add	a6,a6,t5
	lw	t4,16(sp)
	mul	t5,t4,a4
	sw	t5,44(sp)
	slli	t5,a4,6
	add	t3,t5,t3
	mul	t5,t4,a5
	addi	a1,a1,64
	mul	a1,a1,a5
	add	t0,a2,a0
	add	t0,t0,a1
	slli	t6,a5,3
	add	t6,t6,a0
	add	t6,t6,a2
	add	t6,t6,a1
	slli	s9,a3,3
	add	a2,s9,a3
	lw	a1,24(sp)
	add	a2,a2,a1
	sw	a2,52(sp)
	slli	s2,a4,4
	slli	s11,a3,1
	slli	s10,a3,2
	sub	s10,a3,s10
	sub	s9,s9,a3
	li	a2,64
	addi	t4,s1,16
	li	a0,8192
	li	s0,8192
	addi	s0,s0,256
	li	t2,8192
	addi	t2,t2,512
	neg	a1,a3
	slli	s8,a1,2
	mv	a1,a2
	mv	a2,t5
	sw	s3,28(sp)
	sw	t4,56(sp)
	j	.L15
.L5:
	li	a6,48
	lw	a7,20(sp)
	bleu	a7,a6,.L11
	sw	s0,108(sp)
	sw	s1,104(sp)
	sw	s2,100(sp)
	sw	s4,92(sp)
	sw	s5,88(sp)
	sw	s6,84(sp)
	sw	s7,80(sp)
	sw	s8,76(sp)
	sw	s9,72(sp)
	sw	s10,68(sp)
	sw	s11,64(sp)
	slli	a6,a1,4
	add	a6,a6,a2
	li	t1,8192
	addi	t1,t1,-2048
	add	t1,a6,t1
	mul	a7,a1,a4
	add	t4,a7,a2
	sw	t4,48(sp)
	li	a7,8192
	addi	a7,a7,-1792
	add	a7,a6,a7
	slli	s1,a4,3
	addi	t4,t4,16
	sw	t4,12(sp)
	li	t5,8192
	addi	t5,t5,-1536
	add	a6,a6,t5
	lw	t4,16(sp)
	mul	t5,t4,a4
	sw	t5,44(sp)
	slli	t5,a4,1
	add	t5,t5,a4
	slli	t5,t5,4
	add	t3,t5,t3
	mul	t5,t4,a5
	addi	a1,a1,48
	mul	a1,a1,a5
	add	t0,a2,a0
	add	t0,t0,a1
	slli	t6,a5,3
	add	t6,t6,a0
	add	t6,t6,a2
	add	t6,t6,a1
	slli	s9,a3,3
	add	a2,s9,a3
	lw	a1,24(sp)
	add	a2,a2,a1
	sw	a2,52(sp)
	slli	s2,a4,4
	slli	s11,a3,1
	slli	s10,a3,2
	sub	s10,a3,s10
	sub	s9,s9,a3
	li	a2,48
	addi	t4,s1,16
	li	s0,8192
	addi	s0,s0,-1792
	li	a0,8192
	addi	a0,a0,-2048
	li	t2,8192
	addi	t2,t2,-1536
	neg	a1,a3
	slli	s8,a1,2
	mv	a1,a2
	mv	a2,t5
	sw	s3,28(sp)
	sw	t4,56(sp)
	j	.L16
.L4:
	li	a6,32
	lw	a7,20(sp)
	bleu	a7,a6,.L11
	sw	s0,108(sp)
	sw	s1,104(sp)
	sw	s2,100(sp)
	sw	s4,92(sp)
	sw	s5,88(sp)
	sw	s6,84(sp)
	sw	s7,80(sp)
	sw	s8,76(sp)
	sw	s9,72(sp)
	sw	s10,68(sp)
	sw	s11,64(sp)
	slli	a6,a1,4
	add	a6,a6,a2
	li	t1,4096
	add	t1,a6,t1
	mul	a7,a1,a4
	add	t4,a7,a2
	sw	t4,48(sp)
	li	a7,4096
	addi	a7,a7,256
	add	a7,a6,a7
	slli	s1,a4,3
	addi	t4,t4,16
	sw	t4,12(sp)
	li	t5,4096
	addi	t5,t5,512
	add	a6,a6,t5
	lw	t4,16(sp)
	mul	t5,t4,a4
	sw	t5,44(sp)
	slli	t5,a4,5
	add	t3,t5,t3
	mul	t5,t4,a5
	addi	a1,a1,32
	mul	a1,a1,a5
	add	t0,a2,a0
	add	t0,t0,a1
	slli	t6,a5,3
	add	t6,t6,a0
	add	t6,t6,a2
	add	t6,t6,a1
	slli	s9,a3,3
	add	a2,s9,a3
	lw	a1,24(sp)
	add	a2,a2,a1
	sw	a2,52(sp)
	slli	s2,a4,4
	slli	s11,a3,1
	slli	s10,a3,2
	sub	s10,a3,s10
	sub	s9,s9,a3
	li	a2,32
	addi	t4,s1,16
	li	a0,4096
	li	s0,4096
	addi	s0,s0,256
	li	t2,4096
	addi	t2,t2,512
	neg	a1,a3
	slli	s8,a1,2
	mv	a1,a2
	mv	a2,t5
	sw	s3,28(sp)
	sw	t4,56(sp)
	j	.L17
.L86:
	lw	a6,20(sp)
	beq	a6,zero,.L11
	sw	s0,108(sp)
	sw	s1,104(sp)
	sw	s2,100(sp)
	sw	s4,92(sp)
	sw	s5,88(sp)
	sw	s6,84(sp)
	sw	s7,80(sp)
	sw	s8,76(sp)
	sw	s9,72(sp)
	sw	s10,68(sp)
	sw	s11,64(sp)
	slli	a6,a1,4
	add	a6,a6,a2
	mul	a7,a1,a4
	add	a7,a7,a2
	sw	a7,56(sp)
	addi	t1,a6,256
	slli	t2,a4,3
	addi	a7,a7,16
	sw	a7,28(sp)
	addi	a7,a6,512
	lw	t4,16(sp)
	mul	t5,t4,a4
	sw	t5,48(sp)
	mul	t5,t4,a5
	mul	a1,a1,a5
	add	t0,a2,a1
	add	t0,t0,a0
	slli	t6,a5,3
	add	t6,t6,a0
	add	t6,t6,a2
	add	t6,t6,a1
	slli	s9,a3,3
	add	a2,s9,a3
	lw	a1,24(sp)
	add	a2,a2,a1
	sw	a2,52(sp)
	slli	s2,a4,4
	slli	s11,a3,1
	slli	s10,a3,2
	sub	s10,a3,s10
	sub	s9,s9,a3
	lw	a2,12(sp)
	addi	t4,t2,16
	li	s1,256
	li	a0,0
	li	s0,512
	neg	a1,a3
	slli	s8,a1,2
	mv	a1,a2
	mv	a2,t5
	sw	s3,32(sp)
	sw	t4,60(sp)
	j	.L19
.L23:
	slli	s4,t3,2
	lw	t4,24(sp)
	add	s5,t4,s4
	lw	t4,52(sp)
	add	s4,s4,t4
	lw	t4,60(sp)
	lw	s3,56(sp)
	add	s7,t4,s3
	lw	s6,12(sp)
	sw	a1,36(sp)
	sw	t3,40(sp)
	sw	a2,44(sp)
.L22:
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
	beq	a5,zero,.L20
	lw	a2,28(sp)
	add	t4,a2,s6
	lw	a2,32(sp)
	add	a2,a2,s3
	lw	a1,12(sp)
	sub	t4,t4,s3
	sub	t5,s7,s3
.L21:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t3,t0,a1
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a6)
# 0 "" 2
 #NO_APP
	add	t3,t6,a1
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a6)
# 0 "" 2
 #NO_APP
	lw	t3,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(t1)
# 0 "" 2
 #NO_APP
	add	t3,t2,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(t1)
# 0 "" 2
 #NO_APP
	add	t3,t4,a2
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a7)
# 0 "" 2
 #NO_APP
	add	t3,t5,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a7)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s1, a0, 0
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, s0, a0, 0
# 0 "" 2
 #NO_APP
	addi	a1,a1,16
	add	a2,a2,s2
	bgtu	a5,a1,.L21
.L20:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 0
# 0 "" 2
 #NO_APP
	sw	a2,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 1
# 0 "" 2
 #NO_APP
	add	a2,a3,s5
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 2
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 3
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 4
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 5
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 6
# 0 "" 2
 #NO_APP
	add	a1,s4,s10
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 7
# 0 "" 2
 #NO_APP
	add	a2,s11,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 8
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 9
# 0 "" 2
 #NO_APP
	sw	t3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 10
# 0 "" 2
 #NO_APP
	sub	a1,a1,s8
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 11
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 12
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 13
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 14
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 15
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a1,0(a2)
	addi	s6,s6,32
	addi	s5,s5,128
	addi	s4,s4,128
	addi	s3,s3,32
	addi	s7,s7,32
	bgtu	a4,s6,.L22
	lw	a1,36(sp)
	lw	t3,40(sp)
	lw	a2,44(sp)
.L24:
	lw	t4,16(sp)
	add	a1,a1,t4
	lw	t4,48(sp)
	add	t3,t3,t4
	add	t0,t0,a2
	add	t6,t6,a2
	lw	t4,20(sp)
	bleu	t4,a1,.L78
.L19:
	bne	a4,zero,.L23
	j	.L24
.L28:
	slli	s4,t3,2
	lw	t4,24(sp)
	add	s5,t4,s4
	lw	t4,52(sp)
	add	s4,s4,t4
	lw	t4,56(sp)
	lw	s3,48(sp)
	add	s7,t4,s3
	li	s6,0
	sw	a1,32(sp)
	sw	t3,36(sp)
	sw	a2,40(sp)
.L27:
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
	beq	a5,zero,.L25
	lw	a2,12(sp)
	add	t4,a2,s6
	lw	a2,28(sp)
	add	a2,a2,s3
	li	a1,0
	sub	t4,t4,s3
	sub	t5,s7,s3
.L26:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t3,a1,t0
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(t1)
# 0 "" 2
 #NO_APP
	add	t3,a1,t6
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t3,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a7)
# 0 "" 2
 #NO_APP
	add	t3,s1,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a7)
# 0 "" 2
 #NO_APP
	add	t3,t4,a2
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a6)
# 0 "" 2
 #NO_APP
	add	t3,t5,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a6)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s0, a0, 16
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t2, a0, 16
# 0 "" 2
 #NO_APP
	addi	a1,a1,16
	add	a2,a2,s2
	bgtu	a5,a1,.L26
.L25:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 16
# 0 "" 2
 #NO_APP
	sw	a2,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 17
# 0 "" 2
 #NO_APP
	add	a2,a3,s5
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 18
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 19
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 20
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 21
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 22
# 0 "" 2
 #NO_APP
	add	a1,s4,s10
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 23
# 0 "" 2
 #NO_APP
	add	a2,s11,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 24
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 25
# 0 "" 2
 #NO_APP
	sw	t3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 26
# 0 "" 2
 #NO_APP
	sub	a1,a1,s8
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 27
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 28
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 29
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 30
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 31
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a1,0(a2)
	addi	s6,s6,32
	addi	s5,s5,128
	addi	s4,s4,128
	addi	s3,s3,32
	addi	s7,s7,32
	bgtu	a4,s6,.L27
	lw	a1,32(sp)
	lw	t3,36(sp)
	lw	a2,40(sp)
.L29:
	lw	t4,16(sp)
	add	a1,a1,t4
	lw	t4,44(sp)
	add	t3,t3,t4
	add	t0,t0,a2
	add	t6,t6,a2
	lw	t4,20(sp)
	bleu	t4,a1,.L79
.L18:
	bne	a4,zero,.L28
	j	.L29
.L33:
	slli	s4,t3,2
	lw	t4,24(sp)
	add	s5,t4,s4
	lw	t4,52(sp)
	add	s4,s4,t4
	lw	t4,56(sp)
	lw	s3,48(sp)
	add	s7,t4,s3
	li	s6,0
	sw	a1,32(sp)
	sw	t3,36(sp)
	sw	a2,40(sp)
.L32:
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
	beq	a5,zero,.L30
	lw	a2,12(sp)
	add	t4,a2,s6
	lw	a2,28(sp)
	add	a2,a2,s3
	li	a1,0
	sub	t4,t4,s3
	sub	t5,s7,s3
.L31:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t3,a1,t0
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(t1)
# 0 "" 2
 #NO_APP
	add	t3,a1,t6
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t3,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a7)
# 0 "" 2
 #NO_APP
	add	t3,s1,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a7)
# 0 "" 2
 #NO_APP
	add	t3,t4,a2
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a6)
# 0 "" 2
 #NO_APP
	add	t3,t5,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a6)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s0, a0, 32
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t2, a0, 32
# 0 "" 2
 #NO_APP
	addi	a1,a1,16
	add	a2,a2,s2
	bgtu	a5,a1,.L31
.L30:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 32
# 0 "" 2
 #NO_APP
	sw	a2,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 33
# 0 "" 2
 #NO_APP
	add	a2,a3,s5
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 34
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 35
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 36
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 37
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 38
# 0 "" 2
 #NO_APP
	add	a1,s4,s10
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 39
# 0 "" 2
 #NO_APP
	add	a2,s11,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 40
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 41
# 0 "" 2
 #NO_APP
	sw	t3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 42
# 0 "" 2
 #NO_APP
	sub	a1,a1,s8
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 43
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 44
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 45
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 46
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 47
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a1,0(a2)
	addi	s6,s6,32
	addi	s5,s5,128
	addi	s4,s4,128
	addi	s3,s3,32
	addi	s7,s7,32
	bgtu	a4,s6,.L32
	lw	a1,32(sp)
	lw	t3,36(sp)
	lw	a2,40(sp)
.L34:
	lw	t4,16(sp)
	add	a1,a1,t4
	lw	t4,44(sp)
	add	t3,t3,t4
	add	t0,t0,a2
	add	t6,t6,a2
	lw	t4,20(sp)
	bleu	t4,a1,.L80
.L17:
	bne	a4,zero,.L33
	j	.L34
.L38:
	slli	s4,t3,2
	lw	t4,24(sp)
	add	s5,t4,s4
	lw	t4,52(sp)
	add	s4,s4,t4
	lw	t4,56(sp)
	lw	s3,48(sp)
	add	s7,t4,s3
	li	s6,0
	sw	a1,32(sp)
	sw	t3,36(sp)
	sw	a2,40(sp)
.L37:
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
	beq	a5,zero,.L35
	lw	a2,12(sp)
	add	t4,a2,s6
	lw	a2,28(sp)
	add	a2,a2,s3
	li	a1,0
	sub	t4,t4,s3
	sub	t5,s7,s3
.L36:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t3,a1,t0
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(t1)
# 0 "" 2
 #NO_APP
	add	t3,a1,t6
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t3,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a7)
# 0 "" 2
 #NO_APP
	add	t3,s1,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a7)
# 0 "" 2
 #NO_APP
	add	t3,t4,a2
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a6)
# 0 "" 2
 #NO_APP
	add	t3,t5,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a6)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s0, a0, 48
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t2, a0, 48
# 0 "" 2
 #NO_APP
	addi	a1,a1,16
	add	a2,a2,s2
	bgtu	a5,a1,.L36
.L35:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 48
# 0 "" 2
 #NO_APP
	sw	a2,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 49
# 0 "" 2
 #NO_APP
	add	a2,a3,s5
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 50
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 51
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 52
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 53
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 54
# 0 "" 2
 #NO_APP
	add	a1,s4,s10
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 55
# 0 "" 2
 #NO_APP
	add	a2,s11,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 56
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 57
# 0 "" 2
 #NO_APP
	sw	t3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 58
# 0 "" 2
 #NO_APP
	sub	a1,a1,s8
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 59
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 60
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 61
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 62
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 63
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a1,0(a2)
	addi	s6,s6,32
	addi	s5,s5,128
	addi	s4,s4,128
	addi	s3,s3,32
	addi	s7,s7,32
	bgtu	a4,s6,.L37
	lw	a1,32(sp)
	lw	t3,36(sp)
	lw	a2,40(sp)
.L39:
	lw	t4,16(sp)
	add	a1,a1,t4
	lw	t4,44(sp)
	add	t3,t3,t4
	add	t0,t0,a2
	add	t6,t6,a2
	lw	t4,20(sp)
	bleu	t4,a1,.L81
.L16:
	bne	a4,zero,.L38
	j	.L39
.L43:
	slli	s4,t3,2
	lw	t4,24(sp)
	add	s5,t4,s4
	lw	t4,52(sp)
	add	s4,s4,t4
	lw	t4,56(sp)
	lw	s3,48(sp)
	add	s7,t4,s3
	li	s6,0
	sw	a1,32(sp)
	sw	t3,36(sp)
	sw	a2,40(sp)
.L42:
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
	beq	a5,zero,.L40
	lw	a2,12(sp)
	add	t4,a2,s6
	lw	a2,28(sp)
	add	a2,a2,s3
	li	a1,0
	sub	t4,t4,s3
	sub	t5,s7,s3
.L41:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t3,a1,t0
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(t1)
# 0 "" 2
 #NO_APP
	add	t3,a1,t6
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t3,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a7)
# 0 "" 2
 #NO_APP
	add	t3,s1,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a7)
# 0 "" 2
 #NO_APP
	add	t3,t4,a2
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a6)
# 0 "" 2
 #NO_APP
	add	t3,t5,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a6)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s0, a0, 64
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t2, a0, 64
# 0 "" 2
 #NO_APP
	addi	a1,a1,16
	add	a2,a2,s2
	bgtu	a5,a1,.L41
.L40:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 64
# 0 "" 2
 #NO_APP
	sw	a2,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 65
# 0 "" 2
 #NO_APP
	add	a2,a3,s5
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 66
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 67
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 68
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 69
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 70
# 0 "" 2
 #NO_APP
	add	a1,s4,s10
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 71
# 0 "" 2
 #NO_APP
	add	a2,s11,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 72
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 73
# 0 "" 2
 #NO_APP
	sw	t3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 74
# 0 "" 2
 #NO_APP
	sub	a1,a1,s8
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 75
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 76
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 77
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 78
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 79
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a1,0(a2)
	addi	s6,s6,32
	addi	s5,s5,128
	addi	s4,s4,128
	addi	s3,s3,32
	addi	s7,s7,32
	bgtu	a4,s6,.L42
	lw	a1,32(sp)
	lw	t3,36(sp)
	lw	a2,40(sp)
.L44:
	lw	t4,16(sp)
	add	a1,a1,t4
	lw	t4,44(sp)
	add	t3,t3,t4
	add	t0,t0,a2
	add	t6,t6,a2
	lw	t4,20(sp)
	bleu	t4,a1,.L82
.L15:
	bne	a4,zero,.L43
	j	.L44
.L48:
	slli	s4,t3,2
	lw	t4,24(sp)
	add	s5,t4,s4
	lw	t4,52(sp)
	add	s4,s4,t4
	lw	t4,56(sp)
	lw	s3,48(sp)
	add	s7,t4,s3
	li	s6,0
	sw	a1,32(sp)
	sw	t3,36(sp)
	sw	a2,40(sp)
.L47:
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
	beq	a5,zero,.L45
	lw	a2,12(sp)
	add	t4,a2,s6
	lw	a2,28(sp)
	add	a2,a2,s3
	li	a1,0
	sub	t4,t4,s3
	sub	t5,s7,s3
.L46:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t3,a1,t0
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(t1)
# 0 "" 2
 #NO_APP
	add	t3,a1,t6
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t3,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a7)
# 0 "" 2
 #NO_APP
	add	t3,s1,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a7)
# 0 "" 2
 #NO_APP
	add	t3,t4,a2
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a6)
# 0 "" 2
 #NO_APP
	add	t3,t5,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a6)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s0, a0, 80
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t2, a0, 80
# 0 "" 2
 #NO_APP
	addi	a1,a1,16
	add	a2,a2,s2
	bgtu	a5,a1,.L46
.L45:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 80
# 0 "" 2
 #NO_APP
	sw	a2,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 81
# 0 "" 2
 #NO_APP
	add	a2,a3,s5
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 82
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 83
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 84
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 85
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 86
# 0 "" 2
 #NO_APP
	add	a1,s4,s10
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 87
# 0 "" 2
 #NO_APP
	add	a2,s11,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 88
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 89
# 0 "" 2
 #NO_APP
	sw	t3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 90
# 0 "" 2
 #NO_APP
	sub	a1,a1,s8
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 91
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 92
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 93
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 94
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 95
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a1,0(a2)
	addi	s6,s6,32
	addi	s5,s5,128
	addi	s4,s4,128
	addi	s3,s3,32
	addi	s7,s7,32
	bgtu	a4,s6,.L47
	lw	a1,32(sp)
	lw	t3,36(sp)
	lw	a2,40(sp)
.L49:
	lw	t4,16(sp)
	add	a1,a1,t4
	lw	t4,44(sp)
	add	t3,t3,t4
	add	t0,t0,a2
	add	t6,t6,a2
	lw	t4,20(sp)
	bleu	t4,a1,.L83
.L14:
	bne	a4,zero,.L48
	j	.L49
.L53:
	slli	s4,t3,2
	lw	t4,24(sp)
	add	s5,t4,s4
	lw	t4,52(sp)
	add	s4,s4,t4
	lw	t4,56(sp)
	lw	s3,48(sp)
	add	s7,t4,s3
	li	s6,0
	sw	a1,32(sp)
	sw	t3,36(sp)
	sw	a2,40(sp)
.L52:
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
	beq	a5,zero,.L50
	lw	a2,12(sp)
	add	t4,a2,s6
	lw	a2,28(sp)
	add	a2,a2,s3
	li	a1,0
	sub	t4,t4,s3
	sub	t5,s7,s3
.L51:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t3,a1,t0
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(t1)
# 0 "" 2
 #NO_APP
	add	t3,a1,t6
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t3,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a7)
# 0 "" 2
 #NO_APP
	add	t3,s1,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a7)
# 0 "" 2
 #NO_APP
	add	t3,t4,a2
	lw	t3,0(t3)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 0(a6)
# 0 "" 2
 #NO_APP
	add	t3,t5,a2
	lw	t3,0(t3)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t3, 128(a6)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s0, a0, 96
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t2, a0, 96
# 0 "" 2
 #NO_APP
	addi	a1,a1,16
	add	a2,a2,s2
	bgtu	a5,a1,.L51
.L50:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 96
# 0 "" 2
 #NO_APP
	sw	a2,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 97
# 0 "" 2
 #NO_APP
	add	a2,a3,s5
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 98
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 99
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 100
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 101
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a1,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 102
# 0 "" 2
 #NO_APP
	add	a1,s4,s10
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 103
# 0 "" 2
 #NO_APP
	add	a2,s11,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 104
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	t3,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 105
# 0 "" 2
 #NO_APP
	sw	t3,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 106
# 0 "" 2
 #NO_APP
	sub	a1,a1,s8
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 107
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 108
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 109
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t3, x0, 110
# 0 "" 2
 #NO_APP
	add	a1,a3,a1
	sw	t3,0(a1)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a1, x0, 111
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a1,0(a2)
	addi	s6,s6,32
	addi	s5,s5,128
	addi	s4,s4,128
	addi	s3,s3,32
	addi	s7,s7,32
	bgtu	a4,s6,.L52
	lw	a1,32(sp)
	lw	t3,36(sp)
	lw	a2,40(sp)
.L54:
	lw	t4,16(sp)
	add	a1,a1,t4
	lw	t4,44(sp)
	add	t3,t3,t4
	add	t0,t0,a2
	add	t6,t6,a2
	lw	t4,20(sp)
	bleu	t4,a1,.L84
.L13:
	bne	a4,zero,.L53
	j	.L54
.L58:
	slli	s4,t5,2
	lw	t4,24(sp)
	add	s5,t4,s4
	lw	t4,52(sp)
	add	s4,s4,t4
	lw	t4,56(sp)
	lw	s3,48(sp)
	add	s7,t4,s3
	li	s6,0
	sw	a0,32(sp)
	sw	t5,36(sp)
	sw	a2,40(sp)
.L57:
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
	beq	a5,zero,.L55
	lw	a2,12(sp)
	add	t5,a2,s6
	lw	a2,28(sp)
	add	a2,a2,s3
	li	a0,0
	sub	t5,t5,s3
	sub	t6,s7,s3
.L56:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	t4,a0,t2
	lw	t4,0(t4)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 0(t1)
# 0 "" 2
 #NO_APP
	add	t4,a0,t0
	lw	t4,0(t4)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 128(t1)
# 0 "" 2
 #NO_APP
	lw	t4,0(a2)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 0(a7)
# 0 "" 2
 #NO_APP
	add	t4,s1,a2
	lw	t4,0(t4)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 128(a7)
# 0 "" 2
 #NO_APP
	add	t4,t5,a2
	lw	t4,0(t4)
 #APP
# 29 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 0(a6)
# 0 "" 2
 #NO_APP
	add	t4,t6,a2
	lw	t4,0(t4)
 #APP
# 31 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 128(a6)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, s0, t3, 112
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, t3, 112
# 0 "" 2
 #NO_APP
	addi	a0,a0,16
	add	a2,a2,s2
	bgtu	a5,a0,.L56
.L55:
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a2, x0, 112
# 0 "" 2
 #NO_APP
	sw	a2,0(s5)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a0, x0, 113
# 0 "" 2
 #NO_APP
	add	a2,a3,s5
	sw	a0,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a0, x0, 114
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a0,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a0, x0, 115
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a0,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a0, x0, 116
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a0,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a0, x0, 117
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	a0,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 118
# 0 "" 2
 #NO_APP
	add	a0,s4,s10
	sw	t4,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 119
# 0 "" 2
 #NO_APP
	add	a2,s11,a2
	sw	t4,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 120
# 0 "" 2
 #NO_APP
	add	a2,a3,a2
	sw	t4,0(a2)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 121
# 0 "" 2
 #NO_APP
	sw	t4,0(s4)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 122
# 0 "" 2
 #NO_APP
	sub	a0,a0,s8
	sw	t4,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 123
# 0 "" 2
 #NO_APP
	add	a0,a3,a0
	sw	t4,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 124
# 0 "" 2
 #NO_APP
	add	a0,a3,a0
	sw	t4,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 125
# 0 "" 2
 #NO_APP
	add	a0,a3,a0
	sw	t4,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, t4, x0, 126
# 0 "" 2
 #NO_APP
	add	a0,a3,a0
	sw	t4,0(a0)
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a0, x0, 127
# 0 "" 2
 #NO_APP
	add	a2,s9,a2
	sw	a0,0(a2)
	addi	s6,s6,32
	addi	s5,s5,128
	addi	s4,s4,128
	addi	s3,s3,32
	addi	s7,s7,32
	bgtu	a4,s6,.L57
	lw	a0,32(sp)
	lw	t5,36(sp)
	lw	a2,40(sp)
.L59:
	lw	t4,16(sp)
	add	a0,a0,t4
	lw	t4,44(sp)
	add	t5,t5,t4
	add	t2,t2,a2
	add	t0,t0,a2
	lw	t4,20(sp)
	bleu	t4,a0,.L85
.L12:
	bne	a4,zero,.L58
	j	.L59
.L78:
	lw	s0,108(sp)
	lw	s1,104(sp)
	lw	s2,100(sp)
	lw	s4,92(sp)
	lw	s5,88(sp)
	lw	s6,84(sp)
	lw	s7,80(sp)
	lw	s8,76(sp)
	lw	s9,72(sp)
	lw	s10,68(sp)
	lw	s11,64(sp)
.L11:
	li	a0,0
	lw	s3,96(sp)
	addi	sp,sp,112
	jr	ra
.L79:
	lw	s0,108(sp)
	lw	s1,104(sp)
	lw	s2,100(sp)
	lw	s4,92(sp)
	lw	s5,88(sp)
	lw	s6,84(sp)
	lw	s7,80(sp)
	lw	s8,76(sp)
	lw	s9,72(sp)
	lw	s10,68(sp)
	lw	s11,64(sp)
	j	.L11
.L80:
	lw	s0,108(sp)
	lw	s1,104(sp)
	lw	s2,100(sp)
	lw	s4,92(sp)
	lw	s5,88(sp)
	lw	s6,84(sp)
	lw	s7,80(sp)
	lw	s8,76(sp)
	lw	s9,72(sp)
	lw	s10,68(sp)
	lw	s11,64(sp)
	j	.L11
.L81:
	lw	s0,108(sp)
	lw	s1,104(sp)
	lw	s2,100(sp)
	lw	s4,92(sp)
	lw	s5,88(sp)
	lw	s6,84(sp)
	lw	s7,80(sp)
	lw	s8,76(sp)
	lw	s9,72(sp)
	lw	s10,68(sp)
	lw	s11,64(sp)
	j	.L11
.L82:
	lw	s0,108(sp)
	lw	s1,104(sp)
	lw	s2,100(sp)
	lw	s4,92(sp)
	lw	s5,88(sp)
	lw	s6,84(sp)
	lw	s7,80(sp)
	lw	s8,76(sp)
	lw	s9,72(sp)
	lw	s10,68(sp)
	lw	s11,64(sp)
	j	.L11
.L83:
	lw	s0,108(sp)
	lw	s1,104(sp)
	lw	s2,100(sp)
	lw	s4,92(sp)
	lw	s5,88(sp)
	lw	s6,84(sp)
	lw	s7,80(sp)
	lw	s8,76(sp)
	lw	s9,72(sp)
	lw	s10,68(sp)
	lw	s11,64(sp)
	j	.L11
.L84:
	lw	s0,108(sp)
	lw	s1,104(sp)
	lw	s2,100(sp)
	lw	s4,92(sp)
	lw	s5,88(sp)
	lw	s6,84(sp)
	lw	s7,80(sp)
	lw	s8,76(sp)
	lw	s9,72(sp)
	lw	s10,68(sp)
	lw	s11,64(sp)
	j	.L11
.L85:
	lw	s0,108(sp)
	lw	s1,104(sp)
	lw	s2,100(sp)
	lw	s4,92(sp)
	lw	s5,88(sp)
	lw	s6,84(sp)
	lw	s7,80(sp)
	lw	s8,76(sp)
	lw	s9,72(sp)
	lw	s10,68(sp)
	lw	s11,64(sp)
	j	.L11
	.size	kernel_main, .-kernel_main
	.ident	"GCC: (13.2.0-11ubuntu1+12) 13.2.0"
