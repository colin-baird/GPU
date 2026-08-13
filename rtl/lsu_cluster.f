# lsu_cluster (the whole load/store unit as one node: lsu_agen +
# lsu_addr_fifo + lsu_coalescer + l1_cluster(+ its seven siblings) +
# lsu_gather_file, spec 5.1 / 5.2 / 5.2.1 / 5.3 and below / 5.6 / 5.6.1) -
# canonical file list. The union of l1_cluster.f, lsu_agen.f, lsu_addr_fifo.f,
# lsu_coalescer.f and lsu_gather_file.f, deduped, in dependency order
# (packages first, then prim -> common -> core).
core/lsu_pkg.sv
prim/prim_ram_mlab.sv
prim/prim_ram_sdp.sv
prim/prim_ram_sdp_be.sv
common/prio_lowest_oh.sv
common/fifo_reg.sv
common/fifo_ram.sv
core/l1_bank_array.sv
core/l1_data_array.sv
core/l1_tag_array.sv
core/l1_pin_file.sv
core/l1_mshr.sv
core/l1_fill_skid.sv
core/lsu_mem_if.sv
core/mem_bus_wrapper.sv
core/lsu_mem_cluster.sv
core/lsu_l1.sv
core/l1_cluster.sv
core/lsu_agen.sv
core/lsu_addr_fifo.sv
core/lsu_coalescer.sv
core/lsu_gather_file.sv
core/lsu_cluster.sv
