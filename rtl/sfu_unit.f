# sfu_unit (the PWL special-function unit + its local dispatch controller,
# spec 2.3/4.5/4.6/4.7) - canonical file list (single source of truth for
# tool file lists; packages first, then prim -> common -> core). The Quartus
# probe setup.tcl (rtl/synth/probes/sfu_unit/) is hand-synced to this list
# until the generator lands.
core/dispatch_pkg.sv
prim/prim_ram_sdp.sv
prim/prim_ram_mlab.sv
prim/prim_mult18x2_s_p2.sv
common/pipe_delay.sv
core/sfu_unit.sv
