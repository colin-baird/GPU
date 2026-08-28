# synth_probe_copy_mem_smem_cluster (the composed COPY PATH fit-assertion
# probe top, P31) - canonical file list: copy_mem_smem_cluster.f plus the
# probe wrapper. Hand-synced to
# rtl/synth/probes/copy_mem_smem_cluster/setup.tcl until the generator lands.
core/lsu_pkg.sv
core/smem_pkg.sv
prim/prim_ram_mlab.sv
prim/prim_ram_sdp.sv
prim/prim_ram_sdp_be.sv
common/prio_lowest_oh.sv
common/butterfly_net.sv
common/fifo_mlab.sv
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
core/smem_bank_array.sv
core/smem_route_detect.sv
core/smem_serial_drain.sv
core/smem_unit.sv
core/copy_engine.sv
core/copy_mem_smem_cluster.sv
synth/probes/copy_mem_smem_cluster/synth_probe_copy_mem_smem_cluster.sv
