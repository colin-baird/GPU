# tensor_smem_cluster (the tensor cluster wired to the real scratchpad) -
# canonical file list (single source of truth for tool file lists; packages
# first, then prim -> common -> core). This is the deduped union of
# tensor_core_cluster.f and smem_unit.f plus the composition top. Both packages
# appear because this top is the first that legally sees both (the package layer
# is a forest - core/smem_pkg.sv); the geometry equality between them is checked
# at elaboration inside core/tensor_smem_cluster.sv. Hand-synced with any future
# Quartus probe setup.tcl until the generator lands.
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
