# Quartus project setup for the tensor_array full-datapath fit probe (P4).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/tensor_array.f (packages first) until the generator lands.
set rev tensor_array
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY tensor_array
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult8_s_p2.sv
set_global_assignment -name SYSTEMVERILOG_FILE pipe_delay.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pe.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_array.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual (they exceed real I/O and would otherwise
# dominate placement); clk stays a real pin for the clock network.
foreach p {rst_n w_row_valid_q a_row_valid_q out_row_valid_q out_row_last_q} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
foreach p {stall w_row_data_q a_row_data_q out_row_data_q out_row_idx_q} {
    set_instance_assignment -name VIRTUAL_PIN ON -to "$p\[*\]"
}
project_close
