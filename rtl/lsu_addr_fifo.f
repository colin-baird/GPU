# lsu_addr_fifo unit (the beat-shaped load/store decoupling FIFO between
# address generation and the coalescer: an M10K-backed beat queue plus a
# flopped meta sideband, spec 5.1) - canonical file list (single source of
# truth for tool file lists; packages first, then prim -> common -> core).
core/lsu_pkg.sv
prim/prim_ram_sdp.sv
common/fifo_ram.sv
common/fifo_reg.sv
core/lsu_addr_fifo.sv
