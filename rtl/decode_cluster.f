# decode_cluster (the composed spec 4.2 front-end half: decode_unit +
# instr_buffer, wires only, producing the two-deep REGISTERED head face the
# spec 4.3 scheduler consumes) - canonical file list (packages first, then
# prim -> common -> core). The union of decode_unit.f and instr_buffer.f,
# deduped, plus the node. No prim and no common member: decode is pure logic
# and the buffer is flops by construction, so the cluster carries
# 0 M10K / 0 MLAB / 0 DSP.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/rv_pkg.sv
core/decode_unit.sv
core/instr_buffer.sv
core/decode_cluster.sv
