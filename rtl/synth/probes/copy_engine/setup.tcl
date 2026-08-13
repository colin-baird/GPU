# Quartus project setup for the COPY ENGINE standalone fit probe (P30 —
# `copy_engine` at the shipped shape: FIFO_DEPTH 16, SINGLE_PORT 0, the command
# FIFO as a `fifo_ram` at a 131-bit record and the line-buffer file as 16
# `prim_ram_sdp` word lanes of 32 x 16).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_copy_engine.f (packages first, then prim -> common -> core)
# until the generator lands.
set rev copy_engine
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# MANDATORY on this worker: parallel compile's --ipc_mode helpers deadlock under
# Rosetta (quartus_map hangs). See resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_copy_engine
# Standard effort, no routability override -- the leaf-probe default (P24-P26).
# This unit is a few thousand ALM around two wrapper groups; the P11/P18 effort
# escalation exists for permutation networks under placement pressure, and
# raising it here would only make the number incomparable to the other leaf
# probes and to the eventual P31 composition.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_ram.sv
set_global_assignment -name SYSTEMVERILOG_FILE copy_engine.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_copy_engine.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
