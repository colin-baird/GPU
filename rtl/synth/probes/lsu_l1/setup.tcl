# Quartus project setup for the L1 cache CONTROLLER fit probe (P22 — `lsu_l1`
# standalone at LANES 32 / BEAT_LANES 8 / 256 sets / 4 MSHRs, with every
# sibling unit replaced by registered stimulus). The controller instantiates
# nothing and is deliberately all-fabric; the headline assertion is m10k == 0.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_lsu_l1.f (packages first) until the generator lands.
set rev lsu_l1
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_lsu_l1
# Standard effort, no routability override. This is control logic plus one wide
# three-source mux; the P11/P18 routing failure class needs a crossbar, which
# this design does not contain. A default-effort fit is the honest measurement.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_l1.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_lsu_l1.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
