# Quartus project setup for the lsu_mem_cluster fit probe (P17 — the composed
# external-memory path: lsu_mem_if + mem_bus_wrapper).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_mem_cluster.f (packages first) until the generator lands.
set rev mem_cluster
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_mem_cluster
# This is a thin transport: no crossbar, no DSP, no block RAM, ~12 K flops with
# one-level muxes between them. Routing congestion is not the expected failure
# mode (contrast P11/P15), so the probe runs at the default fitter effort — if
# it needs aggressive routability to close, that is itself the finding.
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_reg.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_mem_if.sv
set_global_assignment -name SYSTEMVERILOG_FILE mem_bus_wrapper.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_mem_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_mem_cluster.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
