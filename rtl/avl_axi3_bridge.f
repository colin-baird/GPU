# avl_axi3_bridge (the per-channel Avalon->AXI3 protocol adapter with clock
# domain crossing below mem_port_splitter's channel planes; spec 5.6.2,
# resources/aws_f2_target.md) - canonical file list.
#
# Storage is its members': five fifo_async crossings, each backed by one
# prim_ram_sdp_dc instance with sync_2ff pointer crossings.
core/lsu_pkg.sv
core/bus_pkg.sv
prim/prim_ram_sdp_dc.sv
common/sync_2ff.sv
common/fifo_async.sv
common/wrap_counter.sv
core/avl_axi3_bridge.sv
