# lsu_coalescer unit (the coalescing unit: leader-elected minimum-line-request
# grouping between the address-generation FIFO and the L1 data cache, spec 5.2 /
# 5.2.1 / 5.3.3) - canonical file list (single source of truth for tool file
# lists; packages first, then prim -> common -> core).
core/lsu_pkg.sv
prim/prim_ram_mlab.sv
common/prio_lowest_oh.sv
core/lsu_coalescer.sv
