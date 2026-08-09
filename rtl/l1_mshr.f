# l1_mshr unit (the L1 data cache's miss-status holding registers: the entry
# file, the same-line merge and its chains, the per-id fill receipt and the
# external read-request slot, spec 5.3.1 / 5.3.4) - canonical
# file list (single source of truth for tool file lists; packages first, then
# prim -> common -> core). Hand-synced with
# rtl/synth/probes/l1_mshr/setup.tcl until the generator lands.
core/lsu_pkg.sv
prim/prim_ram_mlab.sv
core/l1_mshr.sv
