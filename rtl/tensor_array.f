# tensor_array unit - canonical file list (single source of truth for tool
# file lists; packages first, then prim -> common -> core). The Quartus
# probe setup.tcl (rtl/synth/probes/tensor_array/) is hand-synced to this
# list until the generator lands.
core/tensor_pkg.sv
prim/prim_mult8_s_p2.sv
common/pipe_delay.sv
core/tensor_pe.sv
core/tensor_array.sv
