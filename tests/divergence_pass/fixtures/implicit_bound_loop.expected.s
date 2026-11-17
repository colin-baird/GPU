	.text
	.globl	implicit_bound_loop
	.type	implicit_bound_loop, @function
# gcc 13.2 -O2 output for
#
#     uint32_t n = 4;
#     if (lane >= sel) { store(flag + lane * 4, 1); n = 8; }
#     for (i = 0; i < n; ++i) acc += load(tab + i * 4);
#
# The loop bound is written with an IMMEDIATE on both arms of the lane-varying
# `if` (`li a1,4` on the fall-through, `li a1,8` at .L2), so every reaching
# definition of a1 is a constant -- yet a1 differs per lane once the two arms
# rejoin at .L3, because only the lanes inside an arm took that arm's write.
# The back-edge `bne a2,a1,.L4` therefore has a lane-varying trip count and
# must be KEPT: a pass that tracked data dependence alone would prune it and
# the kernel would panic (cause 0x6) the first time the lanes disagree.
implicit_bound_loop:
 #APP
	csrr a5, 0xC01
 #NO_APP
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_0
	bgeu	a5,a0,.L2
	slli	a0,a5,2
	li	a1,4
.L3:
.Ldiv_join_0:
	.insn i 0x0b, 0x6, x0, x0, 0
	slli	a1,a1,2
	add	a1,a1,a2
	li	a5,0
.L4:
	lw	a4,0(a2)
	addi	a2,a2,4
	add	a5,a5,a4
	.insn b 0x0b, 0x5, x0, x0, .Ldiv_join_1
	bne	a2,a1,.L4
.Ldiv_join_1:
	.insn i 0x0b, 0x6, x0, x0, 0
	add	a3,a3,a0
	sw	a5,0(a3)
	li	a0,0
	ret
.L2:
	slli	a0,a5,2
	add	a1,a0,a1
	li	a5,1
	sw	a5,0(a1)
	li	a1,8
	j	.L3
	.size	implicit_bound_loop, .-implicit_bound_loop
