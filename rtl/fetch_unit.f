# fetch_unit (the spec 4.2 fetch stage: the per-warp next-fetch PC file, the
# round-robin eligibility scan, the static branch predictor, the redirect
# apply and the fetch->decode register's sideband) - canonical file list
# (packages first, then prim -> common -> core). The one common member is
# rr_ptr, the round-robin pointer; the scan is a registered pointer-priority
# plane read directly by a two-level pick, so there is no lowest-set-bit
# encode to share. No prim member either: the PC file is 8 x 32 flops with
# four write arms, not a memory, and this unit holds no image, so it carries 0
# M10K / 0 MLAB / 0 DSP on its own. issue_pkg supplies NUM_WARPS and WARP_W
# and dispatch_pkg rides along beside it - the instr_buffer.f precedent.
# rv_pkg holds the opcodes and immediates this unit shares with decode_unit.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/rv_pkg.sv
common/rr_ptr.sv
core/fetch_unit.sv
