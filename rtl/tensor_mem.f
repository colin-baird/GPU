# tensor_mem unit (TMEM: row-parity slices + accumulate RMW + TMEMRD port) -
# canonical file list (single source of truth for tool file lists; packages
# first, then prim -> common -> core). Hand-synced with any future Quartus
# probe setup.tcl until the generator lands.
core/tensor_pkg.sv
prim/prim_ram_sdp.sv
common/pipe_delay.sv
core/tensor_mem.sv
