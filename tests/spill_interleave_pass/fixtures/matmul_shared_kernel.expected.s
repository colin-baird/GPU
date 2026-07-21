	.file	"matmul_shared_kernel.c"
	.option nopic
	.attribute arch, "rv32i2p1_m2p0_zicsr2p0"
	.attribute unaligned_access, 0
	.attribute stack_align, 16
	.text
	.section	.text.mm_tmemz_for_warp,"ax",@progbits
	.align	2
	.type	mm_tmemz_for_warp, @function
mm_tmemz_for_warp:
	li	a5,4
	beq	a0,a5,.L2
	bgtu	a0,a5,.L3
	li	a5,2
	beq	a0,a5,.L4
	bgtu	a0,a5,.L5
	beq	a0,zero,.L13
 #APP
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 16
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 17
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 18
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 19
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 20
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 21
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 22
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 23
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 24
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 25
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 26
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 27
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 28
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 29
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 30
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 31
# 0 "" 2
 #NO_APP
	ret
.L3:
	li	a5,6
	beq	a0,a5,.L8
	li	a5,7
	beq	a0,a5,.L9
	li	a5,5
	bne	a0,a5,.L14
 #APP
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 80
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 81
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 82
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 83
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 84
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 85
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 86
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 87
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 88
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 89
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 90
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 91
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 92
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 93
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 94
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 95
# 0 "" 2
 #NO_APP
	ret
.L14:
	ret
.L13:
 #APP
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 0
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 1
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 2
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 3
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 4
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 5
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 6
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 7
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 8
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 9
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 10
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 11
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 12
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 13
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 14
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 15
# 0 "" 2
 #NO_APP
	ret
.L4:
 #APP
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 32
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 33
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 34
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 35
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 36
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 37
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 38
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 39
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 40
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 41
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 42
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 43
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 44
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 45
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 46
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 47
# 0 "" 2
 #NO_APP
	ret
.L5:
 #APP
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 48
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 49
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 50
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 51
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 52
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 53
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 54
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 55
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 56
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 57
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 58
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 59
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 60
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 61
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 62
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 63
# 0 "" 2
 #NO_APP
	ret
.L2:
 #APP
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 64
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 65
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 66
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 67
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 68
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 69
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 70
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 71
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 72
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 73
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 74
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 75
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 76
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 77
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 78
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 79
# 0 "" 2
 #NO_APP
	ret
.L8:
 #APP
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 96
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 97
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 98
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 99
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 100
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 101
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 102
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 103
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 104
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 105
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 106
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 107
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 108
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 109
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 110
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 111
# 0 "" 2
 #NO_APP
	ret
.L9:
 #APP
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 112
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 113
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 114
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 115
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 116
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 117
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 118
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 119
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 120
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 121
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 122
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 123
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 124
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 125
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 126
# 0 "" 2
# 191 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x3, x0, x0, 127
# 0 "" 2
 #NO_APP
	ret
	.size	mm_tmemz_for_warp, .-mm_tmemz_for_warp
	.section	.text.mm_epilog_for_warp,"ax",@progbits
	.align	2
	.type	mm_epilog_for_warp, @function
mm_epilog_for_warp:
	li	a5,4
	beq	a0,a5,.L16
	bgtu	a0,a5,.L17
	li	a5,2
	beq	a0,a5,.L18
	bgtu	a0,a5,.L19
	beq	a0,zero,.L27
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 16
# 0 "" 2
 #NO_APP
	sw	a5,0(a1)
	add	a5,a1,a2
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 17
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 18
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 19
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 20
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 21
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 22
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 23
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 24
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 25
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 26
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 27
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 28
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 29
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 30
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 31
# 0 "" 2
 #NO_APP
	add	a5,a2,a5
	sw	a4,0(a5)
	ret
.L17:
	li	a5,6
	beq	a0,a5,.L22
	li	a5,7
	beq	a0,a5,.L23
	li	a5,5
	bne	a0,a5,.L28
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 80
# 0 "" 2
 #NO_APP
	sw	a5,0(a1)
	add	a5,a1,a2
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 81
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 82
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 83
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 84
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 85
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 86
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 87
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 88
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 89
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 90
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 91
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 92
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 93
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 94
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 95
# 0 "" 2
 #NO_APP
	add	a5,a2,a5
	sw	a4,0(a5)
	ret
.L28:
	ret
.L27:
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 0
# 0 "" 2
 #NO_APP
	sw	a5,0(a1)
	add	a5,a1,a2
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 1
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 2
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 3
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 4
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 5
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 6
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 7
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 8
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 9
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 10
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 11
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 12
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 13
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 14
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 15
# 0 "" 2
 #NO_APP
	add	a5,a2,a5
	sw	a4,0(a5)
	ret
.L18:
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 32
# 0 "" 2
 #NO_APP
	sw	a5,0(a1)
	add	a5,a1,a2
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 33
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 34
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 35
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 36
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 37
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 38
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 39
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 40
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 41
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 42
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 43
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 44
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 45
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 46
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 47
# 0 "" 2
 #NO_APP
	add	a5,a2,a5
	sw	a4,0(a5)
	ret
.L19:
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 48
# 0 "" 2
 #NO_APP
	sw	a5,0(a1)
	add	a5,a1,a2
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 49
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 50
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 51
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 52
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 53
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 54
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 55
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 56
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 57
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 58
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 59
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 60
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 61
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 62
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 63
# 0 "" 2
 #NO_APP
	add	a5,a2,a5
	sw	a4,0(a5)
	ret
.L16:
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 64
# 0 "" 2
 #NO_APP
	sw	a5,0(a1)
	add	a5,a1,a2
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 65
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 66
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 67
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 68
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 69
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 70
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 71
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 72
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 73
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 74
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 75
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 76
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 77
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 78
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 79
# 0 "" 2
 #NO_APP
	add	a5,a2,a5
	sw	a4,0(a5)
	ret
.L22:
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 96
# 0 "" 2
 #NO_APP
	sw	a5,0(a1)
	add	a5,a1,a2
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 97
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 98
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 99
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 100
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 101
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 102
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 103
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 104
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 105
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 106
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 107
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 108
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 109
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 110
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 111
# 0 "" 2
 #NO_APP
	add	a5,a2,a5
	sw	a4,0(a5)
	ret
.L23:
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a5, x0, 112
# 0 "" 2
 #NO_APP
	sw	a5,0(a1)
	add	a5,a1,a2
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 113
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 114
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 115
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 116
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 117
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 118
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 119
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 120
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 121
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 122
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 123
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 124
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 125
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
	add	a5,a2,a5
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 126
# 0 "" 2
 #NO_APP
	sw	a4,0(a5)
 #APP
# 182 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x2, a4, x0, 127
# 0 "" 2
 #NO_APP
	add	a2,a2,a5
	sw	a4,0(a2)
	ret
	.size	mm_epilog_for_warp, .-mm_epilog_for_warp
	.section	.text.kernel_main,"ax",@progbits
	.align	2
	.globl	kernel_main
	.type	kernel_main, @function
kernel_main:
	addi	sp,sp,-96
	li	gp,-3072
	add	tp,tp,gp
	li	gp,2944
	add	gp,gp,tp
	sw	ra,0(gp)
	li	gp,2688
	add	gp,gp,tp
	sw	s1,0(gp)
	li	gp,2560
	add	gp,gp,tp
	sw	s2,0(gp)
	li	gp,2176
	add	gp,gp,tp
	sw	s5,0(gp)
	li	gp,2048
	add	gp,gp,tp
	sw	s6,0(gp)
	sw	s7,1920(tp)
	sw	s11,1408(tp)
	sw	a2,128(tp)
	mv	s5,a3
	mv	s11,a4
	mv	s6,a5
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	slli	a3,a5,2
	srli	a4,a5,4
	mul	a4,a4,s6
	andi	a2,a3,60
	add	a4,a4,a2
	add	s1,a4,a0
	srli	a5,a5,3
	mul	a5,a5,s11
	andi	a3,a3,28
	add	a5,a5,a3
	add	s2,a5,a1
 #APP
# 109 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s7, 0xC00
# 0 "" 2
 #NO_APP
	slli	s7,s7,4
	bgeu	s7,s5,.L30
	li	gp,2816
	add	gp,gp,tp
	sw	s0,0(gp)
	li	gp,2432
	add	gp,gp,tp
	sw	s3,0(gp)
	li	gp,2304
	add	gp,gp,tp
	sw	s4,0(gp)
	sw	s8,1792(tp)
	sw	s9,1664(tp)
	sw	s10,1536(tp)
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	andi	a4,a5,-16
	li	s4,8192
	addi	s4,s4,-2048
	add	a4,a4,s4
	slli	a3,a5,2
	andi	a3,a3,12
	add	a4,a4,a3
	slli	a5,a5,6
	andi	a5,a5,768
	add	a5,a4,a5
	sw	a5,896(tp)
	sw	s5,768(tp)
	mv	s0,s4
	j	.L67
.L33:
	li	a4,6
	beq	s3,a4,.L38
	li	a4,7
	beq	s3,a4,.L39
	li	a4,5
	bne	s3,a4,.L41
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	srli	a1,a5,3
	slli	a1,a1,4
	slli	a4,a5,2
	andi	a4,a4,12
	add	a1,a1,a4
	li	a4,8192
	add	a1,a1,a4
	slli	a5,a5,6
	andi	a5,a5,256
	add	a1,a1,a5
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t1, 0xC02
# 0 "" 2
 #NO_APP
	mul	a7,s11,t1
	slli	a7,a7,2
	add	a2,s2,s8
	slli	a5,s11,2
	add	a5,a5,s11
	slli	a5,a5,2
	add	a2,a2,a5
	mv	a4,s3
	li	a6,15
.L57:
	lw	a0,0(a2)
	srli	a5,a4,2
	slli	a5,a5,9
	add	a5,a5,a1
	slli	a3,a4,6
	andi	a3,a3,255
	add	a5,a5,a3
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a0, 0(a5)
# 0 "" 2
 #NO_APP
	add	a4,a4,t1
	add	a2,a2,a7
	bleu	a4,a6,.L57
	beq	s6,zero,.L41
	li	a6,0
	li	a4,12288
	addi	a4,a4,-2048
	li	ra,4096
	addi	ra,ra,-2048
	mul	t2,s7,s6
	add	t2,t2,s1
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	slli	t0,a5,2
	andi	t0,t0,12
	andi	a3,a5,-16
	li	t5,4096
	addi	t5,t5,1024
	add	a3,a3,t5
	add	t0,t0,a3
	slli	a5,a5,6
	andi	a5,a5,768
	add	t0,t0,a5
	slli	a0,s6,1
	addi	s4,t0,32
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s5, 0xC01
# 0 "" 2
 #NO_APP
	srli	s9,s5,3
	slli	s9,s9,4
	slli	a5,s5,2
	andi	a5,a5,12
	add	s9,s9,a5
	slli	s5,s5,6
	andi	s5,s5,256
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t6, 0xC02
# 0 "" 2
 #NO_APP
	mul	t3,s11,t6
	slli	t3,t3,2
	add	s10,s2,s8
	j	.L59
.L105:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	add	a2,s2,s8
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	slli	a1,a5,2
	andi	a1,a1,12
	srli	a4,a5,3
	slli	a4,a4,4
	add	a1,a1,a4
	li	a4,8192
	add	a1,a1,a4
	slli	a5,a5,6
	andi	a5,a5,256
	add	a1,a1,a5
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a7, 0xC02
# 0 "" 2
 #NO_APP
	mul	a6,s11,a7
	slli	a6,a6,2
	mv	a4,s3
	li	t1,15
.L42:
	lw	a0,0(a2)
	srli	a5,a4,2
	slli	a5,a5,9
	add	a5,a5,a1
	slli	a3,a4,6
	andi	a3,a3,255
	add	a5,a5,a3
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a0, 0(a5)
# 0 "" 2
 #NO_APP
	add	a4,a4,a7
	add	a2,a2,a6
	bleu	a4,t1,.L42
	beq	s6,zero,.L41
	mv	a6,s3
	li	a4,12288
	addi	a4,a4,-2048
	li	s4,4096
	addi	s4,s4,-2048
	mv	t0,s6
	mul	ra,s7,s6
	add	ra,ra,s1
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	slli	t2,a5,2
	andi	t2,t2,12
	andi	a3,a5,-16
	or	t2,t2,a3
	slli	a5,a5,6
	andi	a5,a5,768
	add	t2,t2,a5
	slli	a0,s6,1
	addi	a2,t2,32
	li	t6,0
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s5, 0xC01
# 0 "" 2
 #NO_APP
	srli	s9,s5,3
	slli	s9,s9,4
	slli	a5,s5,2
	andi	a5,a5,12
	add	s9,s9,a5
	slli	s5,s5,6
	andi	s5,s5,256
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t5, 0xC02
# 0 "" 2
 #NO_APP
	mul	t3,s11,t5
	slli	t3,t3,2
	add	s10,s2,s8
	mv	a1,s3
	j	.L44
.L104:
	add	t4,s9,t4
	add	t4,t4,s5
	mul	a7,a6,s11
	add	a7,s10,a7
	mv	a3,a1
	li	s3,15
	sw	t0,0(tp)
.L43:
	lw	t0,0(a7)
	srli	a5,a3,2
	slli	a5,a5,9
	add	a5,a5,t4
	slli	t1,a3,6
	andi	t1,t1,255
	add	a5,a5,t1
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t0, 0(a5)
# 0 "" 2
 #NO_APP
	add	a3,a3,t5
	add	a7,a7,t3
	bleu	a3,s3,.L43
	lw	t0,0(tp)
	bgeu	a6,t0,.L41
.L44:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	mv	t4,a4
	xor	a4,a4,s4
	add	a5,ra,a6
	lw	a3,0(a5)
 #APP
# 263 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a3, 0(t2)
# 0 "" 2
 #NO_APP
	add	a5,a5,a0
	mv	a3,a2
	lw	a7,0(a5)
 #APP
# 263 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a3)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a3,a3,32
	lw	a7,0(a5)
 #APP
# 263 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a3)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a3,a3,32
	lw	a7,0(a5)
 #APP
# 263 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a3)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a3,a3,32
	lw	a7,0(a5)
 #APP
# 263 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a3)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a3,a3,32
	lw	a7,0(a5)
 #APP
# 263 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a3)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a3,a3,32
	lw	a7,0(a5)
 #APP
# 263 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a3)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a3,a3,32
	lw	a5,0(a5)
 #APP
# 263 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a3)
# 0 "" 2
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a4, t6, 0
# 0 "" 2
 #NO_APP
	addi	a5,a4,256
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, t6, 0
# 0 "" 2
 #NO_APP
	addi	a3,a4,512
	li	a5,256
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a3, a5, 0
# 0 "" 2
 #NO_APP
	addi	a3,a4,768
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a3, a5, 0
# 0 "" 2
 #NO_APP
	addi	a3,a4,1024
	li	a5,512
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a3, a5, 0
# 0 "" 2
 #NO_APP
	addi	a3,a4,1280
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a3, a5, 0
# 0 "" 2
 #NO_APP
	addi	a3,a4,1536
	li	a5,768
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a3, a5, 0
# 0 "" 2
 #NO_APP
	addi	a3,a4,1792
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a3, a5, 0
# 0 "" 2
 #NO_APP
	addi	a6,a6,64
	bltu	a6,t0,.L104
.L41:
 #APP
# 109 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a0, 0xC00
# 0 "" 2
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	mul	a1,s7,s11
	add	a1,a1,s8
	add	a1,a1,a5
	slli	a1,a1,2
	slli	a2,s11,2
	lw	a5,128(tp)
	add	a1,a1,a5
	call	mm_epilog_for_warp
	addi	s8,s8,32
	bgeu	s8,s11,.L31
.L66:
 #APP
# 109 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s3, 0xC00
# 0 "" 2
 #NO_APP
	mv	a0,s3
	call	mm_tmemz_for_warp
	li	a4,4
	beq	s3,a4,.L32
	bgtu	s3,a4,.L33
	li	a4,2
	beq	s3,a4,.L34
	bgtu	s3,a4,.L35
	beq	s3,zero,.L105
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	srli	a1,a5,3
	slli	a1,a1,4
	slli	a4,a5,2
	andi	a4,a4,12
	add	a1,a1,a4
	li	a4,8192
	add	a1,a1,a4
	slli	a5,a5,6
	andi	a5,a5,256
	add	a1,a1,a5
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a6, 0xC02
# 0 "" 2
 #NO_APP
	slli	a5,s11,2
	mul	t1,a6,a5
	add	a2,s2,s8
	add	a2,a2,a5
	li	a4,1
	li	a7,15
.L45:
	lw	a0,0(a2)
	srli	a5,a4,2
	slli	a5,a5,9
	add	a5,a5,a1
	slli	a3,a4,6
	andi	a3,a3,255
	add	a5,a5,a3
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a0, 0(a5)
# 0 "" 2
 #NO_APP
	add	a4,a4,a6
	add	a2,a2,t1
	bleu	a4,a7,.L45
	beq	s6,zero,.L41
	li	a6,0
	li	a4,12288
	addi	a4,a4,-2048
	li	s3,4096
	addi	s3,s3,-2048
	mv	t0,s6
	mul	ra,s7,s6
	add	ra,ra,s1
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	andi	t2,a5,-16
	addi	t2,t2,1024
	slli	a3,a5,2
	andi	a3,a3,12
	add	t2,t2,a3
	slli	a5,a5,6
	andi	a5,a5,768
	add	t2,t2,a5
	slli	a0,s6,1
	addi	s4,t2,32
	li	t6,1024
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s5, 0xC01
# 0 "" 2
 #NO_APP
	srli	s9,s5,3
	slli	s9,s9,4
	slli	a5,s5,2
	andi	a5,a5,12
	add	s9,s9,a5
	slli	s5,s5,6
	andi	s5,s5,256
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t5, 0xC02
# 0 "" 2
 #NO_APP
	mul	t3,s11,t5
	slli	t3,t3,2
	add	s10,s2,s8
	j	.L47
.L106:
	bgeu	a6,t0,.L41
.L47:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	mv	a3,a4
	xor	a4,a4,s3
	add	a5,ra,a6
	lw	a2,0(a5)
 #APP
# 264 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a2, 0(t2)
# 0 "" 2
 #NO_APP
	add	a5,a5,a0
	mv	a2,s4
	lw	a1,0(a5)
 #APP
# 264 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(a2)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a2,a2,32
	lw	a1,0(a5)
 #APP
# 264 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(a2)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a2,a2,32
	lw	a1,0(a5)
 #APP
# 264 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(a2)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a2,a2,32
	lw	a1,0(a5)
 #APP
# 264 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(a2)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a2,a2,32
	lw	a1,0(a5)
 #APP
# 264 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(a2)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a2,a2,32
	lw	a1,0(a5)
 #APP
# 264 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(a2)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a2,a2,32
	lw	a5,0(a5)
 #APP
# 264 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a2)
# 0 "" 2
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a4, t6, 16
# 0 "" 2
 #NO_APP
	addi	a5,a4,256
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, t6, 16
# 0 "" 2
 #NO_APP
	addi	a2,a4,512
	li	a5,1280
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a2, a5, 16
# 0 "" 2
 #NO_APP
	addi	a2,a4,768
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a2, a5, 16
# 0 "" 2
 #NO_APP
	addi	a2,a4,1024
	li	a5,1536
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a2, a5, 16
# 0 "" 2
 #NO_APP
	addi	a2,a4,1280
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a2, a5, 16
# 0 "" 2
 #NO_APP
	addi	a2,a4,1536
	li	a5,1792
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a2, a5, 16
# 0 "" 2
 #NO_APP
	addi	a2,a4,1792
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a2, a5, 16
# 0 "" 2
 #NO_APP
	mv	a1,a6
	addi	a6,a6,64
	bgeu	a6,t0,.L41
	add	a3,s9,a3
	add	a3,a3,s5
	addi	a1,a1,68
	mul	a1,a1,s11
	add	a1,a1,s10
	li	a2,1
	li	t1,15
.L46:
	lw	a7,0(a1)
	srli	a5,a2,2
	slli	a5,a5,9
	add	a5,a5,a3
	slli	t4,a2,6
	andi	t4,t4,255
	add	a5,a5,t4
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a5)
# 0 "" 2
 #NO_APP
	add	a2,a2,t5
	add	a1,a1,t3
	bleu	a2,t1,.L46
	j	.L106
.L34:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	srli	a1,a5,3
	slli	a1,a1,4
	slli	a4,a5,2
	andi	a4,a4,12
	add	a1,a1,a4
	li	a4,8192
	add	a1,a1,a4
	slli	a5,a5,6
	andi	a5,a5,256
	add	a1,a1,a5
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t1, 0xC02
# 0 "" 2
 #NO_APP
	mul	a7,s11,t1
	slli	a7,a7,2
	add	a2,s2,s8
	slli	a5,s11,3
	add	a2,a2,a5
	mv	a4,s3
	li	a6,15
.L48:
	lw	a0,0(a2)
	srli	a5,a4,2
	slli	a5,a5,9
	add	a5,a5,a1
	slli	a3,a4,6
	andi	a3,a3,255
	add	a5,a5,a3
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a0, 0(a5)
# 0 "" 2
 #NO_APP
	add	a4,a4,t1
	add	a2,a2,a7
	bleu	a4,a6,.L48
	beq	s6,zero,.L41
	li	a6,0
	li	a4,12288
	addi	a4,a4,-2048
	li	t3,4096
	addi	t3,t3,-2048
	mul	ra,s7,s6
	add	ra,ra,s1
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	slli	t2,a5,2
	andi	t2,t2,12
	andi	a3,a5,-16
	add	a3,a3,t3
	add	t2,t2,a3
	slli	a5,a5,6
	andi	a5,a5,768
	add	t2,t2,a5
	slli	a0,s6,1
	addi	s4,t2,32
	li	t0,4096
	addi	t0,t0,-1792
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s5, 0xC01
# 0 "" 2
 #NO_APP
	srli	s9,s5,3
	slli	s9,s9,4
	slli	a5,s5,2
	andi	a5,a5,12
	add	s9,s9,a5
	slli	s5,s5,6
	andi	s5,s5,256
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t6, 0xC02
# 0 "" 2
 #NO_APP
	mul	t4,s11,t6
	slli	t4,t4,2
	add	s10,s2,s8
	j	.L50
.L107:
	bgeu	a6,s6,.L41
.L50:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	mv	a3,a4
	xor	a4,a4,t3
	add	a5,ra,a6
	lw	a1,0(a5)
 #APP
# 265 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(t2)
# 0 "" 2
 #NO_APP
	add	a5,a5,a0
	mv	a1,s4
	lw	a7,0(a5)
 #APP
# 265 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 265 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 265 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 265 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 265 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 265 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a5,0(a5)
 #APP
# 265 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a1)
# 0 "" 2
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a4, t3, 32
# 0 "" 2
 #NO_APP
	addi	a5,a4,256
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, t3, 32
# 0 "" 2
 #NO_APP
	addi	a5,a4,512
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a5, t0, 32
# 0 "" 2
 #NO_APP
	addi	a5,a4,768
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, t0, 32
# 0 "" 2
 #NO_APP
	addi	a1,a4,1024
	li	a5,4096
	addi	a5,a5,-1536
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 32
# 0 "" 2
 #NO_APP
	addi	a1,a4,1280
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 32
# 0 "" 2
 #NO_APP
	addi	a1,a4,1536
	li	a5,4096
	addi	a5,a5,-1280
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 32
# 0 "" 2
 #NO_APP
	addi	a1,a4,1792
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 32
# 0 "" 2
 #NO_APP
	mv	a1,a6
	addi	a6,a6,64
	bgeu	a6,s6,.L41
	add	a3,s9,a3
	add	a3,a3,s5
	addi	a1,a1,72
	mul	a1,a1,s11
	add	a1,a1,s10
	mv	a2,s3
	li	t1,15
.L49:
	lw	a7,0(a1)
	srli	a5,a2,2
	slli	a5,a5,9
	add	a5,a5,a3
	slli	t5,a2,6
	andi	t5,t5,255
	add	a5,a5,t5
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a5)
# 0 "" 2
 #NO_APP
	add	a2,a2,t6
	add	a1,a1,t4
	bleu	a2,t1,.L49
	j	.L107
.L35:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	srli	a1,a5,3
	slli	a1,a1,4
	slli	a4,a5,2
	andi	a4,a4,12
	add	a1,a1,a4
	li	a4,8192
	add	a1,a1,a4
	slli	a5,a5,6
	andi	a5,a5,256
	add	a1,a1,a5
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t1, 0xC02
# 0 "" 2
 #NO_APP
	mul	a7,s11,t1
	slli	a7,a7,2
	add	a2,s2,s8
	slli	a5,s11,1
	add	a5,a5,s11
	slli	a5,a5,2
	add	a2,a2,a5
	li	a4,3
	li	a6,15
.L51:
	lw	a0,0(a2)
	srli	a5,a4,2
	slli	a5,a5,9
	add	a5,a5,a1
	slli	a3,a4,6
	andi	a3,a3,255
	add	a5,a5,a3
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a0, 0(a5)
# 0 "" 2
 #NO_APP
	add	a4,a4,t1
	add	a2,a2,a7
	bleu	a4,a6,.L51
	beq	s6,zero,.L41
	li	a6,0
	li	a4,12288
	addi	a4,a4,-2048
	li	ra,4096
	addi	ra,ra,-2048
	mul	t2,s7,s6
	add	t2,t2,s1
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	andi	t0,a5,-16
	li	t5,4096
	addi	t5,t5,-1024
	add	t0,t0,t5
	slli	a3,a5,2
	andi	a3,a3,12
	add	t0,t0,a3
	slli	a5,a5,6
	andi	a5,a5,768
	add	t0,t0,a5
	slli	a0,s6,1
	addi	s3,t0,32
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s4, 0xC01
# 0 "" 2
 #NO_APP
	srli	s5,s4,3
	slli	s5,s5,4
	slli	a5,s4,2
	andi	a5,a5,12
	add	s5,s5,a5
	slli	s4,s4,6
	andi	s4,s4,256
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t6, 0xC02
# 0 "" 2
 #NO_APP
	mul	t3,s11,t6
	slli	t3,t3,2
	add	s9,s2,s8
	j	.L53
.L108:
	bgeu	a6,s6,.L41
.L53:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	mv	a3,a4
	xor	a4,a4,ra
	add	a5,t2,a6
	lw	a1,0(a5)
 #APP
# 266 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(t0)
# 0 "" 2
 #NO_APP
	add	a5,a5,a0
	mv	a1,s3
	lw	a7,0(a5)
 #APP
# 266 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 266 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 266 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 266 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 266 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 266 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a5,0(a5)
 #APP
# 266 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a1)
# 0 "" 2
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a4, t5, 48
# 0 "" 2
 #NO_APP
	addi	a5,a4,256
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, t5, 48
# 0 "" 2
 #NO_APP
	addi	a1,a4,512
	li	a5,4096
	addi	a5,a5,-768
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 48
# 0 "" 2
 #NO_APP
	addi	a1,a4,768
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 48
# 0 "" 2
 #NO_APP
	addi	a1,a4,1024
	li	a5,4096
	addi	a5,a5,-512
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 48
# 0 "" 2
 #NO_APP
	addi	a1,a4,1280
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 48
# 0 "" 2
 #NO_APP
	addi	a1,a4,1536
	li	a5,4096
	addi	a5,a5,-256
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 48
# 0 "" 2
 #NO_APP
	addi	a1,a4,1792
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 48
# 0 "" 2
 #NO_APP
	mv	a1,a6
	addi	a6,a6,64
	bgeu	a6,s6,.L41
	add	a3,s5,a3
	add	a3,a3,s4
	addi	a1,a1,76
	mul	a1,a1,s11
	add	a1,a1,s9
	li	a2,3
	li	t1,15
.L52:
	lw	a7,0(a1)
	srli	a5,a2,2
	slli	a5,a5,9
	add	a5,a5,a3
	slli	t4,a2,6
	andi	t4,t4,255
	add	a5,a5,t4
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a5)
# 0 "" 2
 #NO_APP
	add	a2,a2,t6
	add	a1,a1,t3
	bleu	a2,t1,.L52
	j	.L108
.L32:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	lw	a5,640(tp)
	slli	a0,a5,6
	andi	a0,a0,256
	lw	a5,256(tp)
	add	a0,a5,a0
	add	a2,s2,s8
	slli	a5,s11,4
	add	a2,a2,a5
	mv	a4,s3
	li	a6,15
	lw	a7,384(tp)
	lw	t1,512(tp)
.L54:
	lw	a1,0(a2)
	srli	a5,a4,2
	slli	a5,a5,9
	add	a5,a5,a0
	slli	a3,a4,6
	andi	a3,a3,255
	add	a5,a5,a3
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(a5)
# 0 "" 2
 #NO_APP
	add	a4,a4,a7
	add	a2,a2,t1
	bleu	a4,a6,.L54
	beq	s6,zero,.L41
	li	a6,0
	li	a4,12288
	addi	a4,a4,-2048
	li	t6,4096
	li	ra,4096
	addi	ra,ra,-2048
	mul	t2,s7,s6
	add	t2,t2,s1
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	slli	t0,a5,2
	andi	t0,t0,12
	andi	a3,a5,-16
	add	a3,a3,t6
	add	t0,t0,a3
	slli	a5,a5,6
	andi	a5,a5,768
	add	t0,t0,a5
	slli	a0,s6,1
	addi	s4,t0,32
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s5, 0xC01
# 0 "" 2
 #NO_APP
	srli	s9,s5,3
	slli	s9,s9,4
	slli	a5,s5,2
	andi	a5,a5,12
	add	s9,s9,a5
	slli	s5,s5,6
	andi	s5,s5,256
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t5, 0xC02
# 0 "" 2
 #NO_APP
	mul	t3,s11,t5
	slli	t3,t3,2
	add	s10,s2,s8
	j	.L56
.L109:
	bgeu	a6,s6,.L41
.L56:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	mv	a3,a4
	xor	a4,a4,ra
	add	a5,t2,a6
	lw	a1,0(a5)
 #APP
# 267 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(t0)
# 0 "" 2
 #NO_APP
	add	a5,a5,a0
	mv	a1,s4
	lw	a7,0(a5)
 #APP
# 267 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 267 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 267 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 267 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 267 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 267 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a5,0(a5)
 #APP
# 267 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a1)
# 0 "" 2
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a4, t6, 64
# 0 "" 2
 #NO_APP
	addi	a5,a4,256
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, t6, 64
# 0 "" 2
 #NO_APP
	addi	a1,a4,512
	li	a5,4096
	addi	a5,a5,256
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 64
# 0 "" 2
 #NO_APP
	addi	a1,a4,768
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 64
# 0 "" 2
 #NO_APP
	addi	a1,a4,1024
	li	a5,4096
	addi	a5,a5,512
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 64
# 0 "" 2
 #NO_APP
	addi	a1,a4,1280
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 64
# 0 "" 2
 #NO_APP
	addi	a1,a4,1536
	li	a5,4096
	addi	a5,a5,768
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 64
# 0 "" 2
 #NO_APP
	addi	a1,a4,1792
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 64
# 0 "" 2
 #NO_APP
	mv	a1,a6
	addi	a6,a6,64
	bgeu	a6,s6,.L41
	add	a3,s9,a3
	add	a3,a3,s5
	addi	a1,a1,80
	mul	a1,a1,s11
	add	a1,a1,s10
	mv	a2,s3
	li	t1,15
.L55:
	lw	a7,0(a1)
	srli	a5,a2,2
	slli	a5,a5,9
	add	a5,a5,a3
	slli	t4,a2,6
	andi	t4,t4,255
	add	a5,a5,t4
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a5)
# 0 "" 2
 #NO_APP
	add	a2,a2,t5
	add	a1,a1,t3
	bleu	a2,t1,.L55
	j	.L109
.L110:
	bgeu	a6,s6,.L41
.L59:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	mv	a3,a4
	xor	a4,a4,ra
	add	a5,t2,a6
	lw	a1,0(a5)
 #APP
# 268 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(t0)
# 0 "" 2
 #NO_APP
	add	a5,a5,a0
	mv	a1,s4
	lw	a7,0(a5)
 #APP
# 268 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 268 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 268 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 268 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 268 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 268 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a5,0(a5)
 #APP
# 268 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a1)
# 0 "" 2
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a4, t5, 80
# 0 "" 2
 #NO_APP
	addi	a5,a4,256
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, t5, 80
# 0 "" 2
 #NO_APP
	addi	a1,a4,512
	li	a5,4096
	addi	a5,a5,1280
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 80
# 0 "" 2
 #NO_APP
	addi	a1,a4,768
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 80
# 0 "" 2
 #NO_APP
	addi	a1,a4,1024
	li	a5,4096
	addi	a5,a5,1536
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 80
# 0 "" 2
 #NO_APP
	addi	a1,a4,1280
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 80
# 0 "" 2
 #NO_APP
	addi	a1,a4,1536
	li	a5,4096
	addi	a5,a5,1792
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 80
# 0 "" 2
 #NO_APP
	addi	a1,a4,1792
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 80
# 0 "" 2
 #NO_APP
	mv	a1,a6
	addi	a6,a6,64
	bgeu	a6,s6,.L41
	add	a3,s9,a3
	add	a3,a3,s5
	addi	a1,a1,84
	mul	a1,a1,s11
	add	a1,a1,s10
	mv	a2,s3
	li	t1,15
.L58:
	lw	a7,0(a1)
	srli	a5,a2,2
	slli	a5,a5,9
	add	a5,a5,a3
	slli	t4,a2,6
	andi	t4,t4,255
	add	a5,a5,t4
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a5)
# 0 "" 2
 #NO_APP
	add	a2,a2,t6
	add	a1,a1,t3
	bleu	a2,t1,.L58
	j	.L110
.L38:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	srli	a1,a5,3
	slli	a1,a1,4
	slli	a4,a5,2
	andi	a4,a4,12
	add	a1,a1,a4
	li	a4,8192
	add	a1,a1,a4
	slli	a5,a5,6
	andi	a5,a5,256
	add	a1,a1,a5
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t1, 0xC02
# 0 "" 2
 #NO_APP
	mul	a7,s11,t1
	slli	a7,a7,2
	add	a2,s2,s8
	slli	a5,s11,1
	add	a5,a5,s11
	slli	a5,a5,3
	add	a2,a2,a5
	mv	a4,s3
	li	a6,15
.L60:
	lw	a0,0(a2)
	srli	a5,a4,2
	slli	a5,a5,9
	add	a5,a5,a1
	slli	a3,a4,6
	andi	a3,a3,255
	add	a5,a5,a3
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a0, 0(a5)
# 0 "" 2
 #NO_APP
	add	a4,a4,t1
	add	a2,a2,a7
	bleu	a4,a6,.L60
	beq	s6,zero,.L41
	li	a6,0
	li	a4,12288
	addi	a4,a4,-2048
	li	t0,4096
	addi	t0,t0,-2048
	mul	t6,s7,s6
	add	t6,t6,s1
	slli	a0,s6,1
	lw	a1,896(tp)
	addi	t2,a1,32
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr ra, 0xC01
# 0 "" 2
 #NO_APP
	srli	s4,ra,3
	slli	s4,s4,4
	slli	a5,ra,2
	andi	a5,a5,12
	add	s4,s4,a5
	slli	ra,ra,6
	andi	ra,ra,256
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t5, 0xC02
# 0 "" 2
 #NO_APP
	mul	t3,s11,t5
	slli	t3,t3,2
	add	s5,s2,s8
	j	.L62
.L111:
	bgeu	a6,s6,.L41
.L62:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	mv	a3,a4
	xor	a4,a4,t0
	add	a5,t6,a6
	lw	a7,0(a5)
 #APP
# 269 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a5,a0
	mv	a7,t2
	lw	t1,0(a5)
 #APP
# 269 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t1, 0(a7)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a7,a7,32
	lw	t1,0(a5)
 #APP
# 269 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t1, 0(a7)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a7,a7,32
	lw	t1,0(a5)
 #APP
# 269 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t1, 0(a7)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a7,a7,32
	lw	t1,0(a5)
 #APP
# 269 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t1, 0(a7)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a7,a7,32
	lw	t1,0(a5)
 #APP
# 269 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t1, 0(a7)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a7,a7,32
	lw	t1,0(a5)
 #APP
# 269 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t1, 0(a7)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a7,a7,32
	lw	a5,0(a5)
 #APP
# 269 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a7)
# 0 "" 2
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a4, s0, 96
# 0 "" 2
 #NO_APP
	addi	a5,a4,256
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, s0, 96
# 0 "" 2
 #NO_APP
	addi	a7,a4,512
	li	a5,8192
	addi	a5,a5,-1792
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a7, a5, 96
# 0 "" 2
 #NO_APP
	addi	a7,a4,768
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a7, a5, 96
# 0 "" 2
 #NO_APP
	addi	a7,a4,1024
	li	a5,8192
	addi	a5,a5,-1536
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a7, a5, 96
# 0 "" 2
 #NO_APP
	addi	a7,a4,1280
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a7, a5, 96
# 0 "" 2
 #NO_APP
	addi	a7,a4,1536
	li	a5,8192
	addi	a5,a5,-1280
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a7, a5, 96
# 0 "" 2
 #NO_APP
	addi	a7,a4,1792
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a7, a5, 96
# 0 "" 2
 #NO_APP
	mv	a7,a6
	addi	a6,a6,64
	bgeu	a6,s6,.L41
	add	a3,s4,a3
	add	a3,a3,ra
	addi	a7,a7,88
	mul	a7,a7,s11
	add	a7,a7,s5
	mv	a2,s3
	li	t4,15
.L61:
	lw	t1,0(a7)
	srli	a5,a2,2
	slli	a5,a5,9
	add	a5,a5,a3
	slli	s9,a2,6
	andi	s9,s9,255
	add	a5,a5,s9
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, t1, 0(a5)
# 0 "" 2
 #NO_APP
	add	a2,a2,t5
	add	a7,a7,t3
	bleu	a2,t4,.L61
	j	.L111
.L39:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	srli	a1,a5,3
	slli	a1,a1,4
	slli	a4,a5,2
	andi	a4,a4,12
	add	a1,a1,a4
	li	a4,8192
	add	a1,a1,a4
	slli	a5,a5,6
	andi	a5,a5,256
	add	a1,a1,a5
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t1, 0xC02
# 0 "" 2
 #NO_APP
	mul	a7,s11,t1
	slli	a7,a7,2
	add	a2,s2,s8
	slli	a5,s11,3
	sub	a5,a5,s11
	slli	a5,a5,2
	add	a2,a2,a5
	mv	a4,s3
	li	a6,15
.L63:
	lw	a0,0(a2)
	srli	a5,a4,2
	slli	a5,a5,9
	add	a5,a5,a1
	slli	a3,a4,6
	andi	a3,a3,255
	add	a5,a5,a3
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a0, 0(a5)
# 0 "" 2
 #NO_APP
	add	a4,a4,t1
	add	a2,a2,a7
	bleu	a4,a6,.L63
	beq	s6,zero,.L41
	li	a6,0
	li	a4,12288
	addi	a4,a4,-2048
	li	ra,4096
	addi	ra,ra,-2048
	mul	t2,s7,s6
	add	t2,t2,s1
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC01
# 0 "" 2
 #NO_APP
	andi	t0,a5,-16
	li	t5,8192
	addi	t5,t5,-1024
	add	t0,t0,t5
	slli	a3,a5,2
	andi	a3,a3,12
	add	t0,t0,a3
	slli	a5,a5,6
	andi	a5,a5,768
	add	t0,t0,a5
	slli	a0,s6,1
	addi	s4,t0,32
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr s5, 0xC01
# 0 "" 2
 #NO_APP
	srli	s9,s5,3
	slli	s9,s9,4
	slli	a5,s5,2
	andi	a5,a5,12
	add	s9,s9,a5
	slli	s5,s5,6
	andi	s5,s5,256
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr t6, 0xC02
# 0 "" 2
 #NO_APP
	mul	t3,s11,t6
	slli	t3,t3,2
	add	s10,s2,s8
	j	.L65
.L112:
	bgeu	a6,s6,.L41
.L65:
 #APP
# 209 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x4, x0, x0, 0
# 0 "" 2
# 143 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x5b, 0x0, x0, x0, 0
# 0 "" 2
 #NO_APP
	mv	a3,a4
	xor	a4,a4,ra
	add	a5,t2,a6
	lw	a1,0(a5)
 #APP
# 270 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a1, 0(t0)
# 0 "" 2
 #NO_APP
	add	a5,a5,a0
	mv	a1,s4
	lw	a7,0(a5)
 #APP
# 270 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 270 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 270 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 270 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 270 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a7,0(a5)
 #APP
# 270 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a1)
# 0 "" 2
 #NO_APP
	add	a5,a0,a5
	addi	a1,a1,32
	lw	a5,0(a5)
 #APP
# 270 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a5, 0(a1)
# 0 "" 2
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a4, t5, 112
# 0 "" 2
 #NO_APP
	addi	a5,a4,256
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a5, t5, 112
# 0 "" 2
 #NO_APP
	addi	a1,a4,512
	li	a5,8192
	addi	a5,a5,-768
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 112
# 0 "" 2
 #NO_APP
	addi	a1,a4,768
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 112
# 0 "" 2
 #NO_APP
	addi	a1,a4,1024
	li	a5,8192
	addi	a5,a5,-512
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 112
# 0 "" 2
 #NO_APP
	addi	a1,a4,1280
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 112
# 0 "" 2
 #NO_APP
	addi	a1,a4,1536
	li	a5,8192
	addi	a5,a5,-256
 #APP
# 165 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x0, a1, a5, 112
# 0 "" 2
 #NO_APP
	addi	a1,a4,1792
 #APP
# 172 "/workspace/kernel_cc/include/gpu.h" 1
	.insn i 0x0b, 0x1, a1, a5, 112
# 0 "" 2
 #NO_APP
	mv	a1,a6
	addi	a6,a6,64
	bgeu	a6,s6,.L41
	add	a3,s9,a3
	add	a3,a3,s5
	addi	a1,a1,92
	mul	a1,a1,s11
	add	a1,a1,s10
	mv	a2,s3
	li	t1,15
.L64:
	lw	a7,0(a1)
	srli	a5,a2,2
	slli	a5,a5,9
	add	a5,a5,a3
	slli	t4,a2,6
	andi	t4,t4,255
	add	a5,a5,t4
 #APP
# 60 "/workspace/kernel_cc/examples/matmul_shared_kernel.c" 1
	.insn s 0x7b, 0x2, a7, 0(a5)
# 0 "" 2
 #NO_APP
	add	a2,a2,t6
	add	a1,a1,t3
	bleu	a2,t1,.L64
	j	.L112
.L31:
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC02
# 0 "" 2
 #NO_APP
	slli	a5,a5,4
	add	s7,a5,s7
	lw	a5,768(tp)
	bgeu	s7,a5,.L113
.L67:
	li	s8,0
	beq	s11,zero,.L31
 #APP
# 108 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a2, 0xC01
# 0 "" 2
 #NO_APP
	srli	a5,a2,3
	slli	a5,a5,4
	slli	a4,a2,2
	andi	a4,a4,12
	add	a5,a5,a4
	li	a4,8192
	add	a5,a5,a4
	sw	a5,256(tp)
 #APP
# 110 "/workspace/kernel_cc/include/gpu.h" 1
	csrr a5, 0xC02
# 0 "" 2
 #NO_APP
	sw	a5,384(tp)
	mul	a5,s11,a5
	slli	a5,a5,2
	sw	a5,512(tp)
	sw	a2,640(tp)
	j	.L66
.L113:
	li	gp,2816
	add	gp,gp,tp
	lw	s0,0(gp)
	li	gp,2432
	add	gp,gp,tp
	lw	s3,0(gp)
	li	gp,2304
	add	gp,gp,tp
	lw	s4,0(gp)
	lw	s8,1792(tp)
	lw	s9,1664(tp)
	lw	s10,1536(tp)
.L30:
	li	a0,0
	li	gp,2944
	add	gp,gp,tp
	lw	ra,0(gp)
	li	gp,2688
	add	gp,gp,tp
	lw	s1,0(gp)
	li	gp,2560
	add	gp,gp,tp
	lw	s2,0(gp)
	li	gp,2176
	add	gp,gp,tp
	lw	s5,0(gp)
	li	gp,2048
	add	gp,gp,tp
	lw	s6,0(gp)
	lw	s7,1920(tp)
	lw	s11,1408(tp)
	addi	sp,sp,96
	li	gp,3072
	add	tp,tp,gp
	jr	ra
	.size	kernel_main, .-kernel_main
	.ident	"GCC: (13.2.0-11ubuntu1+12) 13.2.0"
