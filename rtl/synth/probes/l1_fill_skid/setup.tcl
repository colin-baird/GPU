# Quartus project setup for the l1_fill_skid fit probe (P21 — the L1 fill
# staging skid at the shipped shape: a 16-deep fifo_ram of 260-bit records
# {beat data 256, beat index 2, MSHR index 2} behind the transport's
# fill-beat presentation, expected to width-slice into 7 M10K).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_l1_fill_skid.f (packages first) until the generator lands.
set rev l1_fill_skid
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_l1_fill_skid
# Standard effort, no routability override: one FIFO and a 2-bit compare. The
# only wide structure is the 260-bit RAM read path, which is block-internal
# until the head register; if a default-effort fit cannot close 150 MHz
# standalone, that is the finding.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_ram.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_fill_skid.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_l1_fill_skid.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
