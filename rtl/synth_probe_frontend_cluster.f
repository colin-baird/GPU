# synth_probe_frontend_cluster (P46: the composed spec 4.1/4.2 front end -
# fetch_unit + instr_mem + decode_cluster - standalone fit probe) - canonical
# file list (packages first, then prim -> common -> core -> probe).
# frontend_cluster.f plus the probe top, deduped.
#
# Unlike the decode-half probe's list this one DOES carry a prim member:
# prim_ram_sdp, because the instruction image is storage and storage lives in
# a wrapper (contract rule 2). The one common member is rr_ptr, the fetch
# scan's pointer; the scan is a registered priority plane read by a two-level
# pick. So this probe's storage gate is an exact POSITIVE number rather than a
# zero rule: at the default 8192 x 32 image it is 32 M10K / 0 MLAB / 0 DSP
# (the M10K's 8K x 1 simple-dual-port mode at 8,192 words slices the array by
# width), every block of it the image, since the address file, the decode
# rank, the pending slot and the buffers are all fabric.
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
synth/probes/frontend_cluster/synth_probe_frontend_cluster.sv
