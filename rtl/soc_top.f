# soc_top (the multi-SM machine: NUM_SMS complete sm_top instances, one
# mem_port_splitter each, NUM_CHANNELS external Avalon-MM port planes per SM
# -- no interconnect between SMs; spec 5.6.1 per channel, 6.8 for the port
# widening, 6.4/6.5 for the multi-SM launch model) - canonical file list.
# sm_top.f verbatim, plus the spec 4.9.1 grid-barrier sync node, the per-SM
# port splitter and the top.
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
common/ctrl_pipe.sv
common/fifo_reg.sv
common/fifo_ram.sv
common/skid_reg.sv
common/wrap_counter.sv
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
core/gbar_sync_node.sv
core/mem_port_splitter.sv
core/mem_port_link_far.sv
core/mem_port_link.sv
core/soc_top.sv
