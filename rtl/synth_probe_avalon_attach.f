# synth_probe_avalon_attach (P29, the Avalon attach fit probe) - canonical
# file list. The design half is rtl/mem_bus_wrapper.f verbatim, with the probe
# top appended. This top is ALSO the HDL of a Platform Designer component
# (rtl/synth/probes/avalon_attach/avalon_attach_master_hw.tcl); the component's
# QUARTUS_SYNTH fileset lists the same files in the same order, and the two
# must be changed together.
core/lsu_pkg.sv
common/fifo_reg.sv
core/mem_bus_wrapper.sv
synth/probes/avalon_attach/synth_probe_avalon_attach.sv
