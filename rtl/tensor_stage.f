# tensor_stage unit (tensor orchestrator operand staging buffer + SMEM
# streamer) - canonical file list (single source of truth for tool file lists;
# packages first, then prim -> common -> core). Hand-synced with
# rtl/synth/probes/tensor_stage/setup.tcl until the generator lands.
core/tensor_pkg.sv
common/fifo_reg.sv
core/tensor_stage.sv
