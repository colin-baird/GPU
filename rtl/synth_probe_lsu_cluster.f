# synth_probe_lsu_cluster (composed-LSU fit-assertion probe top) - canonical
# file list: lsu_cluster.f plus the probe wrapper. Hand-synced to
# rtl/synth/probes/lsu_cluster/setup.tcl until the generator lands.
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
synth/probes/lsu_cluster/synth_probe_lsu_cluster.sv
