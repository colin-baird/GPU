# synth_probe_tensor_cluster (tensor_core_cluster default-shape fit probe) -
# canonical file list. The design half is rtl/tensor_core_cluster.f verbatim,
# with the probe top appended. Hand-synced to
# rtl/synth/probes/tensor_cluster/setup.tcl until the generator lands.
core/tensor_pkg.sv
prim/prim_mult8_s_p2.sv
prim/prim_ram_sdp.sv
common/pipe_delay.sv
common/fifo_reg.sv
common/fifo_ram.sv
core/tensor_pe.sv
core/tensor_array.sv
core/tensor_mem.sv
core/tensor_cmd_fe.sv
core/tensor_stage.sv
core/tensor_seq.sv
core/tensor_drain.sv
core/tensor_core_cluster.sv
synth/probes/tensor_cluster/synth_probe_tensor_cluster.sv
