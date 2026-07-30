# Quartus project setup for the pipelined-array timing-recovery fit probe.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_array_pipe.f (packages first) until the generator lands.
set rev array_pipe
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# MANDATORY on this worker: parallel compile's --ipc_mode helpers deadlock under
# Rosetta (quartus_map hangs). See resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
# Default effort: the 2-stage variant measured -0.243 ns here and -0.400 at
# OPTIMIZATION_MODE "HIGH PERFORMANCE EFFORT" (2026-07-30) -- effort does not
# reliably close the DSP->LAB route + skew + 32-bit carry chain stage, which
# is why the probe carries the third (fabric product register) stage.
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_tensor_array_pipe
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult8_s_p2.sv
set_global_assignment -name SYSTEMVERILOG_FILE pipe_delay.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_tensor_pe_pipe.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_tensor_array_pipe.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual (they exceed real I/O and would otherwise
# dominate placement); clk stays a real pin for the clock network.
foreach p {rst_n stall w_row_valid_q a_row_valid_q out_row_valid_q out_row_last_q} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
foreach p {w_row_data_q a_row_data_q out_row_data_q out_row_idx_q} {
    set_instance_assignment -name VIRTUAL_PIN ON -to "$p\[*\]"
}
project_close
