# host_data_bridge (the HBM data window: AXI4-512 host slave in the shell
# domain, AXI3-256 master in the HBM port domain, with the 512-byte burst
# chopper; spec 6.7 as revised for F2, 6.8's shared address space) -
# canonical file list.
#
# Storage is its members': four fifo_async crossings, each backed by one
# prim_ram_sdp_dc instance with sync_2ff pointer crossings.
core/bus_pkg.sv
prim/prim_ram_sdp_dc.sv
common/sync_2ff.sv
common/fifo_async.sv
core/host_data_bridge.sv
