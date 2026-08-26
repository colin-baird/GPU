# Quartus project setup for the l1_tag_array fit probe (P19 — the L1 data
# cache's tag store and lookup pipeline at 256 sets over a 32-bit address
# space with 128-byte lines, so a 17-bit tag: one prim_ram_sdp of 256 x 17
# plus a 256-bit fabric valid vector and the compare).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_l1_tag_array.f (packages first) until the generator lands.
set rev l1_tag_array
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_l1_tag_array
# Standard effort, no routability override: this is the shallowest unit in the
# LSU tree (one RAM read, one 17-bit equality, narrow control) and it carries
# no wide select fabric, so the P11/P18 routing failure class does not apply.
# A default-effort fit is the honest measurement here — if it needs help to
# close, that is the finding.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_tag_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_l1_tag_array.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
