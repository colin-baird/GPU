# l1_data_array unit (the L1 data cache array and its shared beat-serialized
# lane<->line port: 32 byte-enabled banks, fixed beat sequencer, gather cone
# and store compose, spec 5.2.1 / 5.3 / 5.3.1) - canonical file list (single
# source of truth for tool file lists; packages first, then prim -> common ->
# core). Hand-synced with rtl/synth/probes/l1_data_array/setup.tcl until the
# generator lands.
prim/prim_ram_mlab.sv
prim/prim_ram_sdp_be.sv
core/l1_bank_array.sv
core/l1_data_array.sv
