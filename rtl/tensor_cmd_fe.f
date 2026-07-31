# tensor_cmd_fe unit (tensor orchestrator command front-end: arrival queue,
# sequencer handoff, completion serializer) - canonical file list (single
# source of truth for tool file lists; packages first, then prim -> common ->
# core). Hand-synced with rtl/synth/probes/tensor_cmd_fe/setup.tcl until the
# generator lands.
core/tensor_pkg.sv
prim/prim_ram_sdp.sv
common/fifo_ram.sv
common/fifo_reg.sv
core/tensor_cmd_fe.sv
