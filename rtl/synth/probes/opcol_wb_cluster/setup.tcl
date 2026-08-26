# Quartus project setup for the COMPOSED ISSUE->WRITEBACK SPINE fit probe
# (P34 — `opcol_wb_cluster`: opcol + gprf_file + wb_arbiter, wires only; the
# first fit with the winner mux driving the real GPRF write port and the
# stall wire reaching its real consumer).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_opcol_wb_cluster.f.
set rev opcol_wb_cluster
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_opcol_wb_cluster
# Standard effort — this composed node is three small units with no
# permutation network, so it stays on the default-effort leaf basis
# (comparable to P17-P26, unlike the raised-effort P27/P31 posture).
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE gprf_file.sv
set_global_assignment -name SYSTEMVERILOG_FILE opcol.sv
set_global_assignment -name SYSTEMVERILOG_FILE wb_arbiter.sv
set_global_assignment -name SYSTEMVERILOG_FILE opcol_wb_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_opcol_wb_cluster.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
