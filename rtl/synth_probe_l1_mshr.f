# synth_probe_l1_mshr (the composed miss-bookkeeping fit probe, P20: l1_mshr +
# l1_pin_file at their default shapes) - canonical file list. The design half
# is rtl/l1_mshr.f and rtl/l1_pin_file.f merged, with the probe top appended.
# Hand-synced to rtl/synth/probes/l1_mshr/setup.tcl until the generator lands.
core/lsu_pkg.sv
prim/prim_ram_mlab.sv
core/l1_mshr.sv
core/l1_pin_file.sv
synth/probes/l1_mshr/synth_probe_l1_mshr.sv
