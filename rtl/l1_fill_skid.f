# l1_fill_skid unit (the L1 data cache's fill staging skid: the in-order,
# M10K-backed beat queue between the transport's fill-beat presentation and the
# data array's install port, spec 5.3.1 / 5.3.4) - canonical file list (single
# source of truth for tool file lists; packages first, then prim -> common ->
# core).
core/lsu_pkg.sv
prim/prim_ram_sdp.sv
common/fifo_ram.sv
core/l1_fill_skid.sv
