# Quartus project setup for the COALESCING UNIT fit probe (P25 —
# `lsu_coalescer` standalone at LANES 32 / BEAT_LANES 8 / 128-byte lines /
# 8 warps / a 16-bit client tag, with every sibling replaced by registered
# stimulus). Everything in the unit is deliberately fabric except the store
# words, which live in one `prim_ram_mlab`; the headline resource assertions are
# therefore mlab == 13 and m10k == 0, and the live question is whether the
# election cone and the new LUTRAM read leg both hold 150 MHz.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/lsu_coalescer.f (packages first) until the generator lands.
set rev lsu_coalescer
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_lsu_coalescer
# Standard effort, no routability override. The wide structures here are
# BROADCASTS and BIT-SLICES — the leader line fans out to 32 comparators, and
# the 1,248-bit warp-constant face is wiring off the working register — not the
# arbitrary permutation that made P11/P18 a routing problem. A default-effort
# fit is the honest measurement, and if the election cone fails it must fail on
# its own logic depth rather than under an effort knob.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE prio_lowest_oh.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_coalescer.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_lsu_coalescer.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
