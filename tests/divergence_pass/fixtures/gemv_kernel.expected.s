	.file	"gemv_kernel.c"
	.option nopic
	.attribute arch, "rv32i2p1_m2p0_zicsr2p0"
	.attribute unaligned_access, 0
	.attribute stack_align, 16
	.text
	.align	2
	.globl	kernel_main
	.type	kernel_main, @function
kernel_main:
 #APP
# 103 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	li	a7,4
	slli	a3,a5,2
	srli	a6,a5,2
	andi	a4,a3,12
 #APP
# 104 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC00
# 0 "" 2
 #NO_APP
	beq	a5,a7,.L2
	bgtu	a5,a7,.L3
	li	a7,2
	beq	a5,a7,.L4
	li	a7,3
	beq	a5,a7,.L5
	beq	a5,zero,.L46
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 16
# 0 "" 2
 #NO_APP
	li	a7,4096
	slli	t1,a6,4
	li	t6,4096
	li	t5,4096
	li	a5,8192
	li	t0,16384
	addi	a7,a7,-2048
	addi	t5,t5,-1536
	add	a5,a0,a5
	add	t0,a0,t0
	addi	t6,t6,-1792
	add	t1,t1,a4
	seqz	a6,a6
	add	t1,t1,a7
	mv	a0,a7
	add	a1,a4,a1
	add	t4,a3,t6
	add	t3,a3,t5
	add	a5,a5,a3
	add	t0,t0,a3
	neg	a6,a6
	li	t2,0
	mv	a7,t5
.L17:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a4,0(a1)
	and	a4,a4,a6
 #APP
# 30 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t1)
# 0 "" 2
# 31 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(t1)
# 0 "" 2
 #NO_APP
	lw	a4,0(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t4)
# 0 "" 2
 #NO_APP
	lw	a4,128(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t4)
# 0 "" 2
 #NO_APP
	lw	a4,256(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t3)
# 0 "" 2
 #NO_APP
	lw	a4,384(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t3)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, t6, a0, 16
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a7, a0, 16
# 0 "" 2
 #NO_APP
	addi	a5,a5,512
	addi	a1,a1,16
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_0
	bne	t0,a5,.L17
.Ldiv_join_0:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 16
# 0 "" 2
 #NO_APP
	addi	a2,a2,128
	add	a2,a2,a3
	sw	a5,0(a2)
	li	a0,0
	j .Ldiv_ret_kernel_main
.L3:
	li	a7,6
	beq	a5,a7,.L8
	li	a7,7
	beq	a5,a7,.L9
	li	a7,5
	bne	a5,a7,.L11
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 80
# 0 "" 2
 #NO_APP
	li	a7,12288
	slli	t1,a6,4
	li	t6,12288
	li	t5,12288
	li	a5,40960
	li	t0,49152
	addi	a7,a7,-2048
	addi	t5,t5,-1536
	add	a5,a0,a5
	add	t0,a0,t0
	addi	t6,t6,-1792
	add	t1,t1,a4
	seqz	a6,a6
	add	t1,t1,a7
	mv	a0,a7
	add	a1,a4,a1
	add	t4,a3,t6
	add	t3,a3,t5
	add	a5,a5,a3
	add	t0,t0,a3
	neg	a6,a6
	li	t2,0
	mv	a7,t5
.L29:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a4,0(a1)
	and	a4,a4,a6
 #APP
# 30 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t1)
# 0 "" 2
# 31 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(t1)
# 0 "" 2
 #NO_APP
	lw	a4,0(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t4)
# 0 "" 2
 #NO_APP
	lw	a4,128(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t4)
# 0 "" 2
 #NO_APP
	lw	a4,256(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t3)
# 0 "" 2
 #NO_APP
	lw	a4,384(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t3)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, t6, a0, 80
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a7, a0, 80
# 0 "" 2
 #NO_APP
	addi	a5,a5,512
	addi	a1,a1,16
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_1
	bne	a5,t0,.L29
.Ldiv_join_1:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 80
# 0 "" 2
 #NO_APP
	addi	a2,a2,640
	add	a2,a2,a3
	sw	a5,0(a2)
	li	a0,0
	j .Ldiv_ret_kernel_main
.L46:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 0
# 0 "" 2
 #NO_APP
	li	t5,8192
	slli	a7,a6,4
	add	t5,a0,t5
	seqz	a6,a6
	add	a7,a7,a4
	add	a1,a4,a1
	addi	t3,a3,256
	addi	t1,a3,512
	add	a0,a3,a0
	add	t5,t5,a3
	neg	a6,a6
	li	a4,0
	li	t0,256
	li	t6,512
.L14:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a5,0(a1)
	and	a5,a5,a6
 #APP
# 30 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a7)
# 0 "" 2
# 31 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(a7)
# 0 "" 2
 #NO_APP
	lw	t4,0(a0)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 0(t3)
# 0 "" 2
 #NO_APP
	lw	t4,128(a0)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 128(t3)
# 0 "" 2
 #NO_APP
	lw	t4,256(a0)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 0(t1)
# 0 "" 2
 #NO_APP
	lw	t4,384(a0)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t4, 128(t1)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, t0, a4, 0
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t6, a4, 0
# 0 "" 2
 #NO_APP
	addi	a0,a0,512
	addi	a1,a1,16
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_2
	bne	t5,a0,.L14
.Ldiv_join_2:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 0
# 0 "" 2
 #NO_APP
	add	a3,a3,a2
	sw	a5,0(a3)
	li	a0,0
	j .Ldiv_ret_kernel_main
.L9:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 112
# 0 "" 2
 #NO_APP
	li	t3,65536
	slli	t1,a6,4
	li	a7,16384
	li	t6,16384
	li	t5,16384
	li	a5,57344
	add	a5,a0,a5
	addi	a7,a7,-2048
	add	a0,a0,t3
	addi	t6,t6,-1792
	addi	t5,t5,-1536
	add	t1,t1,a4
	seqz	a6,a6
	add	t1,t1,a7
	add	a1,a4,a1
	add	t4,a3,t6
	add	t3,a3,t5
	add	a5,a5,a3
	add	a0,a0,a3
	neg	a6,a6
	li	t0,0
.L35:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a4,0(a1)
	and	a4,a4,a6
 #APP
# 30 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t1)
# 0 "" 2
# 31 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t0, 128(t1)
# 0 "" 2
 #NO_APP
	lw	a4,0(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t4)
# 0 "" 2
 #NO_APP
	lw	a4,128(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t4)
# 0 "" 2
 #NO_APP
	lw	a4,256(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t3)
# 0 "" 2
 #NO_APP
	lw	a4,384(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t3)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, t6, a7, 112
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t5, a7, 112
# 0 "" 2
 #NO_APP
	addi	a5,a5,512
	addi	a1,a1,16
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_3
	bne	a0,a5,.L35
.Ldiv_join_3:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 112
# 0 "" 2
 #NO_APP
	addi	a2,a2,896
	add	a2,a2,a3
	sw	a5,0(a2)
.L11:
	li	a0,0
	j .Ldiv_ret_kernel_main
.L8:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 96
# 0 "" 2
 #NO_APP
	li	t5,12288
	slli	a7,a6,4
	li	t4,12288
	li	a5,49152
	li	t6,57344
	add	a7,a7,a4
	add	a5,a0,a5
	add	t6,a0,t6
	addi	t5,t5,256
	addi	t4,t4,512
	seqz	a6,a6
	li	a0,12288
	add	a0,a7,a0
	add	a1,a4,a1
	add	t3,a3,t5
	add	t1,a3,t4
	add	a5,a5,a3
	add	t6,t6,a3
	neg	a6,a6
	li	t0,0
	li	a7,12288
.L32:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a4,0(a1)
	and	a4,a4,a6
 #APP
# 30 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(a0)
# 0 "" 2
# 31 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t0, 128(a0)
# 0 "" 2
 #NO_APP
	lw	a4,0(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t3)
# 0 "" 2
 #NO_APP
	lw	a4,128(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t3)
# 0 "" 2
 #NO_APP
	lw	a4,256(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t1)
# 0 "" 2
 #NO_APP
	lw	a4,384(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t1)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, t5, a7, 96
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t4, a7, 96
# 0 "" 2
 #NO_APP
	addi	a5,a5,512
	addi	a1,a1,16
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_4
	bne	t6,a5,.L32
.Ldiv_join_4:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 96
# 0 "" 2
 #NO_APP
	addi	a2,a2,768
	add	a2,a2,a3
	sw	a5,0(a2)
	li	a0,0
	j .Ldiv_ret_kernel_main
.L2:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 64
# 0 "" 2
 #NO_APP
	li	t5,8192
	slli	a7,a6,4
	li	t4,8192
	li	a5,32768
	li	t6,40960
	add	a7,a7,a4
	add	a5,a0,a5
	add	t6,a0,t6
	addi	t5,t5,256
	addi	t4,t4,512
	seqz	a6,a6
	li	a0,8192
	add	a0,a7,a0
	add	a1,a4,a1
	add	t3,a3,t5
	add	t1,a3,t4
	add	a5,a5,a3
	add	t6,t6,a3
	neg	a6,a6
	li	t0,0
	li	a7,8192
.L26:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a4,0(a1)
	and	a4,a4,a6
 #APP
# 30 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(a0)
# 0 "" 2
# 31 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t0, 128(a0)
# 0 "" 2
 #NO_APP
	lw	a4,0(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t3)
# 0 "" 2
 #NO_APP
	lw	a4,128(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t3)
# 0 "" 2
 #NO_APP
	lw	a4,256(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t1)
# 0 "" 2
 #NO_APP
	lw	a4,384(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t1)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, t5, a7, 64
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t4, a7, 64
# 0 "" 2
 #NO_APP
	addi	a5,a5,512
	addi	a1,a1,16
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_5
	bne	t6,a5,.L26
.Ldiv_join_5:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 64
# 0 "" 2
 #NO_APP
	addi	a2,a2,512
	add	a2,a2,a3
	sw	a5,0(a2)
	li	a0,0
	j .Ldiv_ret_kernel_main
.L5:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 48
# 0 "" 2
 #NO_APP
	li	a7,8192
	slli	t1,a6,4
	li	t6,8192
	li	t5,8192
	li	a5,24576
	li	t0,32768
	addi	a7,a7,-2048
	addi	t5,t5,-1536
	add	a5,a0,a5
	add	t0,a0,t0
	addi	t6,t6,-1792
	add	t1,t1,a4
	seqz	a6,a6
	add	t1,t1,a7
	mv	a0,a7
	add	a1,a4,a1
	add	t4,a3,t6
	add	t3,a3,t5
	add	a5,a5,a3
	add	t0,t0,a3
	neg	a6,a6
	li	t2,0
	mv	a7,t5
.L23:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a4,0(a1)
	and	a4,a4,a6
 #APP
# 30 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t1)
# 0 "" 2
# 31 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t2, 128(t1)
# 0 "" 2
 #NO_APP
	lw	a4,0(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t4)
# 0 "" 2
 #NO_APP
	lw	a4,128(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t4)
# 0 "" 2
 #NO_APP
	lw	a4,256(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t3)
# 0 "" 2
 #NO_APP
	lw	a4,384(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t3)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, t6, a0, 48
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a7, a0, 48
# 0 "" 2
 #NO_APP
	addi	a5,a5,512
	addi	a1,a1,16
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_6
	bne	t0,a5,.L23
.Ldiv_join_6:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 48
# 0 "" 2
 #NO_APP
	addi	a2,a2,384
	add	a2,a2,a3
	sw	a5,0(a2)
	li	a0,0
	j .Ldiv_ret_kernel_main
.L4:
 #APP
# 186 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 32
# 0 "" 2
 #NO_APP
	li	t5,4096
	slli	a7,a6,4
	li	t4,4096
	li	a5,16384
	li	t6,24576
	add	a7,a7,a4
	add	a5,a0,a5
	add	t6,a0,t6
	addi	t5,t5,256
	addi	t4,t4,512
	seqz	a6,a6
	li	a0,4096
	add	a0,a7,a0
	add	a1,a4,a1
	add	t3,a3,t5
	add	t1,a3,t4
	add	a5,a5,a3
	add	t6,t6,a3
	neg	a6,a6
	li	t0,0
	li	a7,4096
.L20:
 #APP
# 204 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a4,0(a1)
	and	a4,a4,a6
 #APP
# 30 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(a0)
# 0 "" 2
# 31 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, t0, 128(a0)
# 0 "" 2
 #NO_APP
	lw	a4,0(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t3)
# 0 "" 2
 #NO_APP
	lw	a4,128(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t3)
# 0 "" 2
 #NO_APP
	lw	a4,256(a5)
 #APP
# 37 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 0(t1)
# 0 "" 2
 #NO_APP
	lw	a4,384(a5)
 #APP
# 38 "/workspace/kernel_cc/examples/gemv_kernel.c" 1
	.insn s 0x7b, 0x2, a4, 128(t1)
# 0 "" 2
# 160 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, t5, a7, 32
# 0 "" 2
# 167 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, t4, a7, 32
# 0 "" 2
 #NO_APP
	addi	a5,a5,512
	addi	a1,a1,16
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_7
	bne	t6,a5,.L20
.Ldiv_join_7:
	.insn i 0x0b, 0x6, x0, x0, 0
 #APP
# 177 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 32
# 0 "" 2
 #NO_APP
	addi	a2,a2,256
	add	a2,a2,a3
	sw	a5,0(a2)
	li	a0,0
	j .Ldiv_ret_kernel_main
.Ldiv_ret_kernel_main:
	ret
	.size	kernel_main, .-kernel_main
	.ident	"GCC: (13.2.0-11ubuntu1+12) 13.2.0"
