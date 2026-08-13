# synth_probe_copy_engine (the standalone `copy_engine` fit-assertion probe
# top, P30) - canonical file list: copy_engine.f plus the probe wrapper.
# Hand-synced to rtl/synth/probes/copy_engine/setup.tcl until the generator
# lands.
core/lsu_pkg.sv
core/smem_pkg.sv
prim/prim_ram_sdp.sv
common/fifo_ram.sv
core/copy_engine.sv
synth/probes/copy_engine/synth_probe_copy_engine.sv
