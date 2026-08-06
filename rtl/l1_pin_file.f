# l1_pin_file unit (the L1 data cache's per-set pin ledger: the chain-pin
# vector, the write-ack pin vector and its in-order outstanding-write queue,
# the global cap and the unconditional write-ack drain, spec
# 5.3.1 / 5.3.2 / 5.3.3) - canonical file list. Hand-synced with rtl/synth/probes/l1_mshr/setup.tcl until the
# generator lands.
core/lsu_pkg.sv
core/l1_pin_file.sv
