# synth_probe_tensor_smem_cluster (tensor_smem_cluster default-shape fit
# probe) - canonical file list. The design half is rtl/tensor_smem_cluster.f
# verbatim, with the probe top appended. Hand-synced to
# rtl/synth/probes/tensor_smem_cluster/setup.tcl until the generator lands.
core/tensor_pkg.sv
core/smem_pkg.sv
prim/prim_mult8_s_p2.sv
prim/prim_ram_mlab.sv
prim/prim_ram_sdp.sv
common/pipe_delay.sv
common/fifo_mlab.sv
common/fifo_reg.sv
common/butterfly_net.sv
common/fifo_ram.sv
core/tensor_pe.sv
core/tensor_array.sv
core/tensor_mem.sv
core/tensor_cmd_fe.sv
core/tensor_stage.sv
core/tensor_seq.sv
core/tensor_drain.sv
core/tensor_core_cluster.sv
core/smem_bank_array.sv
core/smem_route_detect.sv
core/smem_serial_drain.sv
core/smem_unit.sv
core/tensor_smem_cluster.sv
synth/probes/tensor_smem_cluster/synth_probe_tensor_smem_cluster.sv
