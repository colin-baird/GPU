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
# prim_mult18x2_s_p2 / prim_mult8_s_p2 are the multiply unit's, the SFU's and
# the systolic array's DSP paths.
/workspace/rtl/synth/probes/sm_top/lanes/out32d8/dispatch_pkg.sv
/workspace/rtl/synth/probes/sm_top/lanes/out32d8/issue_pkg.sv
/workspace/rtl/core/lsu_pkg.sv
/workspace/rtl/synth/probes/sm_top/lanes/out32d8/smem_pkg.sv
/workspace/rtl/synth/probes/sm_top/lanes/out32d8/tensor_pkg.sv
/workspace/rtl/prim/prim_ram_sdp.sv
/workspace/rtl/prim/prim_ram_sdp_be.sv
/workspace/rtl/prim/prim_ram_mlab.sv
/workspace/rtl/prim/prim_mult33_s_p3.sv
/workspace/rtl/prim/prim_mult18x2_s_p2.sv
/workspace/rtl/prim/prim_mult8_s_p2.sv
/workspace/rtl/common/prio_lowest_oh.sv
/workspace/rtl/common/pipe_delay.sv
/workspace/rtl/common/butterfly_net.sv
/workspace/rtl/common/fifo_mlab.sv
/workspace/rtl/common/fifo_reg.sv
/workspace/rtl/common/fifo_ram.sv
/workspace/rtl/core/gprf_file.sv
/workspace/rtl/core/opcol.sv
/workspace/rtl/core/wb_arbiter.sv
/workspace/rtl/core/scoreboard.sv
/workspace/rtl/core/warp_scheduler.sv
/workspace/rtl/core/alu_unit.sv
/workspace/rtl/core/divide_unit.sv
/workspace/rtl/core/issue_cluster.sv
/workspace/rtl/core/fetch_unit.sv
/workspace/rtl/core/instr_mem.sv
/workspace/rtl/core/decode_unit.sv
/workspace/rtl/core/instr_buffer.sv
/workspace/rtl/core/decode_cluster.sv
/workspace/rtl/core/frontend_cluster.sv
/workspace/rtl/core/reconv_stack.sv
/workspace/rtl/core/multiply_unit.sv
/workspace/rtl/core/sfu_unit.sv
/workspace/rtl/core/sm_outer_cluster.sv
/workspace/rtl/core/lsu_dispatch.sv
/workspace/rtl/core/smem_front.sv
/workspace/rtl/core/tensor_dispatch.sv
/workspace/rtl/core/copy_dispatch.sv
/workspace/rtl/core/l1_bank_array.sv
/workspace/rtl/core/l1_data_array.sv
/workspace/rtl/core/l1_tag_array.sv
/workspace/rtl/core/l1_pin_file.sv
/workspace/rtl/core/l1_mshr.sv
/workspace/rtl/core/l1_fill_skid.sv
/workspace/rtl/core/lsu_mem_if.sv
/workspace/rtl/core/mem_bus_wrapper.sv
/workspace/rtl/core/lsu_mem_cluster.sv
/workspace/rtl/core/lsu_l1.sv
/workspace/rtl/core/l1_cluster.sv
/workspace/rtl/core/lsu_agen.sv
/workspace/rtl/core/lsu_addr_fifo.sv
/workspace/rtl/core/lsu_coalescer.sv
/workspace/rtl/core/lsu_gather_file.sv
/workspace/rtl/core/lsu_cluster.sv
/workspace/rtl/core/smem_bank_array.sv
/workspace/rtl/core/smem_route_detect.sv
/workspace/rtl/core/smem_serial_drain.sv
/workspace/rtl/core/smem_unit.sv
/workspace/rtl/core/copy_engine.sv
/workspace/rtl/core/copy_mem_smem_cluster.sv
/workspace/rtl/core/tensor_pe.sv
/workspace/rtl/core/tensor_array.sv
/workspace/rtl/core/tensor_mem.sv
/workspace/rtl/core/tensor_cmd_fe.sv
/workspace/rtl/core/tensor_stage.sv
/workspace/rtl/core/tensor_seq.sv
/workspace/rtl/core/tensor_drain.sv
/workspace/rtl/core/tensor_core_cluster.sv
/workspace/rtl/core/sm_top.sv
