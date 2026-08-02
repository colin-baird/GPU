# Quartus project setup for the smem_unit scratchpad fit probe.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_smem.f (packages first) until the generator lands.
set rev smem
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# MANDATORY on this worker: parallel compile's --ipc_mode helpers deadlock under
# Rosetta (quartus_map hangs). See resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_smem
# Routing, not placement, is this unit's known failure mode (peak regional
# interconnect is the number the probe register watches), so the fit runs at
# full fitter effort with aggressive routability optimization — the same
# remedy the composed-cluster probe needs, for the same reason.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION ALWAYS
set_global_assignment -name SYSTEMVERILOG_FILE smem_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_reg.sv
set_global_assignment -name SYSTEMVERILOG_FILE butterfly_net.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_bank_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_route_detect.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_serial_drain.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_smem.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
