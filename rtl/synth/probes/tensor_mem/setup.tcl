# Quartus project setup for the tensor_mem full-unit fit probe (P6).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/tensor_mem.f (packages first) until the generator lands.
set rev tensor_mem
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY tensor_mem
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE pipe_delay.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_mem.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual (they exceed real I/O and would otherwise
# dominate placement); clk stays a real pin for the clock network.
foreach p {rst_n acc_valid_q acc_half_q acc_last_q ovw_valid_q \
           rd_valid_q zero_start rd_data_valid_q acc_commit_valid_q \
           acc_commit_last_q ovw_commit_valid_q zero_busy_q rd_stall} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
foreach p {stall acc_row_q acc_data_q ovw_row_q ovw_data_q rd_row_q rd_data_q} {
    set_instance_assignment -name VIRTUAL_PIN ON -to "$p\[*\]"
}
project_close
