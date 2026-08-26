# Quartus project setup for the COMPOSED L1 data cache fit probe (P23 —
# `l1_cluster`: the controller, the tag array, the pin ledger, the MSHR file,
# the data array and its banks, the fill skid, and the external-memory
# transport, at the shipped shape).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_l1_cluster.f (packages first) until the generator lands.
set rev l1_cluster
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_l1_cluster
# Standard effort, matching P18's shipped configuration: the data array is the
# dominant member and its five-round campaign settled at default effort, so a
# composed fit at any other effort would not be comparable to the floor it
# inherits.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp_be.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_reg.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_ram.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_bank_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_data_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_tag_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_pin_file.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_mshr.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_fill_skid.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_mem_if.sv
set_global_assignment -name SYSTEMVERILOG_FILE mem_bus_wrapper.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_mem_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_l1.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_l1_cluster.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
