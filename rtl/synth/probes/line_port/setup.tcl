# Quartus project setup for the line_port_net fit probe (P15 — the L1's shared
# beat-serialized lane<->line network at BEAT_LANES = 8).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_line_port.f (packages first) until the generator lands.
set rev line_port
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# MANDATORY on this worker: parallel compile's --ipc_mode helpers deadlock under
# Rosetta (quartus_map hangs). See resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_line_port
# This is a crossbar, which is the P11 failure class: the full 32-wide form was
# unroutable at 65% occupancy, not unplaceable. Routing is therefore the
# expected failure mode here too, so the fit runs at full fitter effort with
# aggressive routability optimization, matching the scratchpad probe.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION ALWAYS
set_global_assignment -name SYSTEMVERILOG_FILE line_port_net.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_line_port.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
