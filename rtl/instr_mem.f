# instr_mem unit (the spec 4.1 / 5.5 preloaded instruction BRAM and its
# load-time write port) - canonical file list (packages first, then prim ->
# common -> core). No package member: the module speaks only in words and
# widths. One prim member: the image is storage, so it lives in a wrapper
# (contract rule 2), and at the default 8192 x 32 shape this unit is
# 32 M10K / 0 MLAB / 0 DSP (width-sliced, 8K x 1 per block; an estimate until
# a fit agrees).
prim/prim_ram_sdp.sv
core/instr_mem.sv
