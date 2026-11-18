# Quartus project setup for the DECODE-CLUSTER fit probe (P45 —
# `decode_cluster`: the spec 4.2 decode map + pending slot + busy backpressure
# composed with the eight shift-style per-warp instruction buffers that present
# the spec 4.3 two-deep head face; wires only between them).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_decode_cluster.f.
set rev decode_cluster
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_decode_cluster
# Standard effort: the leaf-unit basis every other unit's standalone fit uses,
# so this number is comparable with theirs and with the composed nodes'.
# Round 4 (2026-08-26) tried the P27/P31 raised-effort basis
# (PLACEMENT_EFFORT_MULTIPLIER 4.0 + FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION
# ALWAYS, QUARTUS_PARALLEL=1) on the parked netlist and MEASURED NEGATIVE:
# -0.583 vs the -0.267 standard-effort re-fit, TNS ~8x wider. The residual is
# one fan-out-24 interconnect hop (W4, the push broadcast), which effort does
# not address; the setting is not carried and the recorded number stays on
# this basis.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE issue_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE rv_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE decode_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE instr_buffer.sv
set_global_assignment -name SYSTEMVERILOG_FILE decode_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_decode_cluster.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
