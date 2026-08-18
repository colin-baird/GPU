# frontend_cluster (the composed spec 4.1/4.2 front end: fetch_unit +
# instr_mem + decode_cluster, wires only, turning a preloaded image and a
# launch pulse into the two-deep REGISTERED head face the spec 4.3 scheduler
# consumes) - canonical file list (packages first, then prim -> common ->
# core). The union of fetch_unit.f, instr_mem.f and decode_cluster.f, deduped,
# plus the node.
#
# Unlike the decode-half lists this one DOES carry both a prim and a common
# member: prim_ram_sdp because the instruction image is storage and storage
# lives in a wrapper (contract rule 2), and prio_lowest_oh because the fetch
# scan's first-eligible encode is the shared block. At the default
# 2048 x 32 image this cluster is 8 M10K / 0 MLAB / 0 DSP - every block of it
# the image, since decode, the buffers and the PC file are all flops.
core/dispatch_pkg.sv
core/issue_pkg.sv
prim/prim_ram_sdp.sv
common/prio_lowest_oh.sv
core/fetch_unit.sv
core/instr_mem.sv
core/decode_unit.sv
core/instr_buffer.sv
core/decode_cluster.sv
core/frontend_cluster.sv
