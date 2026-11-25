# sm_top (the whole single-SM GPU: sm_outer_cluster + the four dispatch shims +
# copy_mem_smem_cluster + tensor_core_cluster, wires only apart from the three
# folds, spec 2 / 4 / 5 / 6 / 7 / 8) - canonical file list (packages first, then
# prim -> common -> core). The union of the seven members' lists
# (sm_outer_cluster.f, lsu_dispatch.f, smem_front.f, tensor_dispatch.f,
# copy_dispatch.f, copy_mem_smem_cluster.f, tensor_core_cluster.f), deduped,
# plus the node.
#
# This is the whole synthesizable tree that exists: every package, every prim
# wrapper and every common block the SM uses appears exactly once below. The
# prim wrappers are each some member's storage or DSP path - prim_ram_sdp is the
# GPRF's bank replicas, the instruction image, the SFU's table image, the L1's
# arrays and TMEM's slices; prim_ram_sdp_be is the L1 data array's byte-enabled
# banks; prim_ram_mlab is the reconvergence stacks, the MSHR file, the write
# queue and the scratchpad's SIMT decoupling FIFO ring; prim_mult33_s_p3 /
# prim_mult18x2_s_p2 / prim_mult8_s_p3 are the multiply unit's, the SFU's and
# the tensor array's dot-product units' DSP paths.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/lsu_pkg.sv
core/smem_pkg.sv
core/tensor_pkg.sv
core/rv_pkg.sv
prim/prim_ram_sdp.sv
prim/prim_ram_sdp_be.sv
prim/prim_ram_mlab.sv
prim/prim_mult33_s_p3.sv
prim/prim_mult18x2_s_p2.sv
prim/prim_mult8_s_p3.sv
common/prio_lowest_oh.sv
common/pipe_delay.sv
common/butterfly_net.sv
common/fifo_mlab.sv
common/fifo_reg.sv
common/fifo_ram.sv
common/rr_ptr.sv
core/gprf_file.sv
core/opcol.sv
core/wb_arbiter.sv
core/scoreboard.sv
core/warp_scheduler.sv
core/alu_unit.sv
core/divide_unit.sv
core/issue_cluster.sv
core/fetch_unit.sv
core/instr_mem.sv
core/decode_unit.sv
core/instr_buffer.sv
core/decode_cluster.sv
core/frontend_cluster.sv
core/reconv_stack.sv
core/multiply_unit.sv
core/sfu_unit.sv
core/sm_outer_cluster.sv
core/lsu_dispatch.sv
core/smem_front.sv
core/tensor_dispatch.sv
core/copy_dispatch.sv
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
core/tensor_dpu.sv
core/tensor_array.sv
core/tensor_mem.sv
core/tensor_cmd_fe.sv
core/tensor_stage.sv
core/tensor_seq.sv
core/tensor_drain.sv
core/tensor_core_cluster.sv
core/sm_top.sv
