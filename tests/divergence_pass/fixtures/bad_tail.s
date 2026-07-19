	.text
	.globl	bad_tail
	.type	bad_tail, @function
# A tail call to another function (sibling call). Must not appear under
# -fno-optimize-sibling-calls; the pass rejects the cross-function jump.
bad_tail:
	beqz	a0, .Lskip
	tail	other_function
.Lskip:
	ret
	.size	bad_tail, .-bad_tail
