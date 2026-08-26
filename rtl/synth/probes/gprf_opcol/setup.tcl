# Quartus project setup for the GPRF + OPERAND COLLECTOR pair fit probe
# (P32 — `gprf_file` under `opcol` at the spec 7 shape: 32 lanes x 2
# read-port replicas of prim_ram_sdp 256x32 at OUTPUT_REG 0, {warp, reg}
# RAM addressing, opcol's 129-bit sideband rank beside it).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_gprf_opcol.f.
set rev gprf_opcol
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_gprf_opcol
# Standard effort: no permutation network exists in this pair — the only wide
# structures are the 1->32 bank address broadcast and the blocks' own read
# paths, so an effort escalation would only obscure the measurement.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE gprf_file.sv
set_global_assignment -name SYSTEMVERILOG_FILE opcol.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_gprf_opcol.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
