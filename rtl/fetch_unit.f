# fetch_unit (the spec 4.2 fetch stage: the per-warp PC file, the round-robin
# eligibility scan, the static branch predictor, the redirect apply and the
# fetch->decode register's sideband) - canonical file list (packages first,
# then prim -> common -> core). One common member, instantiated twice: the
# round-robin scan is a pointer-mask double encode (first eligible at or past
# the pointer, else first eligible overall) and both encodes are the shared
# lowest-set-bit block (the rtl/common/ reuse rule). No prim member: the PC file is 8 x 32
# flops with three write arms, not a memory, and this unit holds no image, so
# it carries 0 M10K / 0 MLAB / 0 DSP on its own. issue_pkg supplies NUM_WARPS
# and WARP_W and dispatch_pkg rides along beside it - the instr_buffer.f
# precedent.
core/dispatch_pkg.sv
core/issue_pkg.sv
common/prio_lowest_oh.sv
core/fetch_unit.sv
