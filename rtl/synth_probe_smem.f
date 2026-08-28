# synth_probe_smem (smem_unit default-shape fit probe) - canonical file list.
# The design half is rtl/smem_unit.f verbatim, with the probe top appended.
# Hand-synced to rtl/synth/probes/smem/setup.tcl until the generator lands.
core/smem_pkg.sv
prim/prim_ram_mlab.sv
prim/prim_ram_sdp.sv
common/fifo_mlab.sv
common/butterfly_net.sv
core/smem_bank_array.sv
core/smem_route_detect.sv
core/smem_serial_drain.sv
core/smem_unit.sv
synth/probes/smem/synth_probe_smem.sv
