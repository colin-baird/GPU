# l1_cluster (the whole L1 data cache as one node: lsu_l1 + l1_tag_array +
# l1_pin_file + l1_mshr + l1_data_array(+l1_bank_array) + l1_fill_skid +
# lsu_mem_cluster, spec 5.3 / 5.3.1 / 5.3.2 / 5.3.3 / 5.3.4 / 5.6 / 5.6.1) -
# canonical file list. The union of lsu_l1.f, l1_tag_array.f, l1_pin_file.f,
# l1_mshr.f, l1_data_array.f, l1_fill_skid.f and lsu_mem_cluster.f, deduped,
# in dependency order (packages first, then prim -> common -> core).
core/lsu_pkg.sv
prim/prim_ram_mlab.sv
prim/prim_ram_sdp.sv
prim/prim_ram_sdp_be.sv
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
