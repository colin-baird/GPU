# Quartus project setup for the prim_mult18x2_s_p2 wrapper fit assertion
# (P41 — one signed sum-of-two-18x18 instance, registered on both sides,
# alone on the device).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_mult18x2.f.
set rev mult18x2
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_mult18x2
# Standard effort: leaf-unit basis (P17-P26 comparability).
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult18x2_s_p2.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_mult18x2.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
