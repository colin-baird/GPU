# tensor_core_cluster (the tensor cluster hierarchy node: the four orchestrator
# sub-units + tensor_array + tensor_mem) - canonical file list (single source of
# truth for tool file lists; packages first, then prim -> common -> core). This
# is the full transitive set: the union of the six units' own lists, deduped and
# kept in dependency order.
core/tensor_pkg.sv
prim/prim_mult8_s_p3.sv
prim/prim_ram_sdp.sv
common/pipe_delay.sv
common/fifo_reg.sv
common/fifo_ram.sv
core/tensor_dpu.sv
core/tensor_array.sv
core/tensor_mem.sv
core/tensor_cmd_fe.sv
core/tensor_stage.sv
core/tensor_seq.sv
core/tensor_drain.sv
core/tensor_core_cluster.sv
