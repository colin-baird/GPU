	.text
	.globl	loop_exit
	.type	loop_exit, @function
# A counted loop with a divergent back-edge branch. The loop back-branch
# (blt) is instrumented like any other conditional branch; its IPDOM is
# the post-loop block, so the JOIN lands right after the loop.
loop_exit:
	li	a2, 0
.Lloop:
	add	a2, a2, a1
	blt	a2, a0, .Lloop
	mv	a0, a2
	ret
	.size	loop_exit, .-loop_exit
