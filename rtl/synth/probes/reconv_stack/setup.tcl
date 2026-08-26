# Quartus project setup for the reconvergence-stack fit probe (P47 —
# `reconv_stack` at the spec 2.6 shape: the per-warp active mask, armed rpc and
# parked-group stack, eight per-warp prim_ram_mlab arrays under a two-deep flop
# cache).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_reconv_stack.f.
set rev reconv_stack
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_reconv_stack
# Standard effort: leaf-unit basis (P17-P26 comparability).
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE prio_lowest_oh.sv
set_global_assignment -name SYSTEMVERILOG_FILE reconv_stack.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_reconv_stack.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
