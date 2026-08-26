# Quartus project setup for the tensor_core_cluster fit probe.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_tensor_cluster.f (packages first) until the generator lands.
set rev tensor_cluster
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
# The cluster is routing-congested at Auto Fit's minimum effort (a fit attempt
# aborted in routing with peak regional interconnect at 60%), so this probe
# runs at full fitter effort with aggressive routability optimization. Costs
# runtime, buys a completed route and honest STA numbers.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION ALWAYS
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_tensor_cluster
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult8_s_p2.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE pipe_delay.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_reg.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_ram.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pe.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_mem.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_cmd_fe.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_stage.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_seq.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_drain.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_core_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_tensor_cluster.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
