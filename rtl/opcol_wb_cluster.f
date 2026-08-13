# opcol_wb_cluster (the composed issue->writeback spine: opcol + gprf_file +
# wb_arbiter, wires only, spec 4.4/4.7/7) - canonical file list (packages
# first, then prim -> common -> core).
core/dispatch_pkg.sv
prim/prim_ram_sdp.sv
core/gprf_file.sv
core/opcol.sv
core/wb_arbiter.sv
core/opcol_wb_cluster.sv
