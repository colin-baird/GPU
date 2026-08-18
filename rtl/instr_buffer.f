# instr_buffer unit (the spec 4.2 per-warp instruction buffers, shift-style,
# producing the two-deep REGISTERED head face the spec 4.3 scheduler consumes)
# - canonical file list (packages first, then prim -> common -> core). No
# prim and no common member: the storage is flops by construction (a pointer
# FIFO's read mux is what the shift structure exists to avoid), so this unit
# carries 0 M10K / 0 MLAB / 0 DSP. dispatch_pkg rides along so the two
# issue-side packages stay parse-checked together, the scoreboard.f precedent.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/instr_buffer.sv
