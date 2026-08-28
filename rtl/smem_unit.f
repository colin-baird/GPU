# smem_unit (the SM-facing shared-memory scratchpad: decoupling FIFO, routing
# detector, butterfly networks, word-serial drain, grants, writeback, spec
# 5.7) - canonical file list (single source of truth for tool file lists;
# packages first, then prim -> common -> core). Hand-synced with any future
# Quartus probe setup.tcl until the generator lands.
core/smem_pkg.sv
prim/prim_ram_mlab.sv
prim/prim_ram_sdp.sv
common/fifo_mlab.sv
common/butterfly_net.sv
core/smem_bank_array.sv
core/smem_route_detect.sv
core/smem_serial_drain.sv
core/smem_unit.sv
