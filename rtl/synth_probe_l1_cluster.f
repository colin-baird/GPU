# synth_probe_l1_cluster (the composed L1 data cache fit probe, P23) -
# canonical file list. The design half is rtl/l1_cluster.f verbatim, with the
# probe top appended. Hand-synced to rtl/synth/probes/l1_cluster/setup.tcl
# until the generator lands.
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
synth/probes/l1_cluster/synth_probe_l1_cluster.sv
