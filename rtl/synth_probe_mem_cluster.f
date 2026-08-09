# synth_probe_mem_cluster (lsu_mem_cluster fit probe, P17) - canonical file
# list. The design half is rtl/lsu_mem_cluster.f verbatim, with the probe top
# appended. Hand-synced to rtl/synth/probes/mem_cluster/setup.tcl until the
# generator lands.
core/lsu_pkg.sv
prim/prim_ram_mlab.sv
common/fifo_reg.sv
core/lsu_mem_if.sv
core/mem_bus_wrapper.sv
core/lsu_mem_cluster.sv
synth/probes/mem_cluster/synth_probe_mem_cluster.sv
