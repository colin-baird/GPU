# Quartus project setup for the tensor_stage operand-staging-buffer fit probe.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_tensor_stage.f (packages first) until the generator lands.
set rev tensor_stage
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# MANDATORY on this worker: parallel compile's --ipc_mode helpers deadlock under
# Rosetta (quartus_map hangs). See resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_tensor_stage
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_reg.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_stage.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_tensor_stage.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
