# synth_probe_decode_cluster (P45: the composed spec 4.2 decode half —
# decode_unit + instr_buffer — standalone fit probe) - canonical file list
# (packages first, then prim -> common -> core -> probe). decode_cluster.f
# plus the probe top; no prim and no common member, because neither unit
# instantiates a storage wrapper: the decode map is pure logic and the buffer
# is flops by construction, so the probe carries 0 M10K / 0 MLAB / 0 DSP.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/rv_pkg.sv
core/decode_unit.sv
core/instr_buffer.sv
core/decode_cluster.sv
synth/probes/decode_cluster/synth_probe_decode_cluster.sv
