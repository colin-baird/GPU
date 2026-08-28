# Quartus project setup for the WRITEBACK ARBITER fit probe (P33 —
# `wb_arbiter` at the spec 4.7 shape: six client faces, the TWO-LEVEL one-hot
# AND-OR winner mux into the GPRF write drive (four fixed-class faces merged
# into the kept fc_* bundle, then three arms), the registered stall bank, the
# 42-bit cmt rank).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_wb_arbiter.f.
set rev wb_arbiter
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_wb_arbiter
# Standard effort: the winner mux is wide but shallow (one-hot AND-OR), and
# the harness keeps every client face an independent registered source.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE wb_arbiter.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_wb_arbiter.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
