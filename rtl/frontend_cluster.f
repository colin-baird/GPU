# frontend_cluster (the composed spec 4.1/4.2 front end: fetch_unit +
# instr_mem + decode_cluster, wires only, turning a preloaded image and a
# launch pulse into the two-deep REGISTERED head face the spec 4.3 scheduler
# consumes) - canonical file list (packages first, then prim -> common ->
# core). The union of fetch_unit.f, instr_mem.f and decode_cluster.f, deduped,
# plus the node.
#
# Unlike the decode-half lists this one DOES carry a prim member:
# prim_ram_sdp, because the instruction image is storage and storage lives in
# a wrapper (contract rule 2). The one common member is rr_ptr, the fetch scan's
# pointer; the scan is a registered priority plane read by a two-level pick,
# not the shared encoder. At the
# default 8192 x 32 image this cluster is 32 M10K / 0 MLAB / 0 DSP by the
# width-slicing rule (the M10K's 8K x 1 simple-dual-port mode at 8,192 words;
# a geometry estimate until a fit agrees) - every block of it the image, since
# decode, the buffers and the address file are all flops.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/rv_pkg.sv
prim/prim_ram_sdp.sv
common/rr_ptr.sv
core/fetch_unit.sv
core/instr_mem.sv
core/decode_unit.sv
core/instr_buffer.sv
core/decode_cluster.sv
core/frontend_cluster.sv
