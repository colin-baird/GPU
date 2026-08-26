# Quartus project setup for the L1 miss/write-bookkeeping fit probe (P20 —
# l1_mshr at 4 entries with a columned metadata plane (one 275-bit control
# column, replicated per reader, and four 256-bit store-word columns) and no
# data plane, beside l1_pin_file at 256 sets with one chain-pin bit each). The
# metadata columns are the only asked-for storage; everything else is
# deliberately fabric, so the headline assertions are mlab == 80 and m10k == 0.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_l1_mshr.f (packages first) until the generator lands.
set rev l1_mshr
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_l1_mshr
# Standard effort, no routability override. This design is register-dominated
# with a handful of wide-but-shallow muxes and no crossbar anywhere, so the
# P11/P18 routing failure class does not apply. A default-effort fit is the
# honest measurement — if it needs help to close, that is the finding.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_mshr.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_pin_file.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_l1_mshr.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
