# Quartus project setup for the ISSUE-PAIR fit probe (P43 — `warp_scheduler`
# + `scoreboard` standalone at the spec §4.3/§4.9/§8 shape: the loose
# round-robin scan over 8 warps, the 278-slot binding writeback bitmap, the
# four occupancy gates, the branch shadow and barrier park/release, beside the
# §8 pending plane and the three outstanding-counter families).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_warp_scheduler.f.
set rev warp_scheduler
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_warp_scheduler
# Standard effort: leaf-unit basis (P17-P26 comparability, and the same basis
# every execution unit's gate was judged on).
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE issue_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prio_lowest_oh.sv
set_global_assignment -name SYSTEMVERILOG_FILE rr_ptr.sv
set_global_assignment -name SYSTEMVERILOG_FILE warp_scheduler.sv
set_global_assignment -name SYSTEMVERILOG_FILE scoreboard.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_warp_scheduler.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
