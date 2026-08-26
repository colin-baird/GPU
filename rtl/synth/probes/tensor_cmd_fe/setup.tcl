# Quartus project setup for the tensor_cmd_fe command-front-end fit probe.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_tensor_cmd_fe.f (packages first) until the generator lands.
set rev tensor_cmd_fe
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_tensor_cmd_fe
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_ram.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_reg.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_cmd_fe.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_tensor_cmd_fe.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
