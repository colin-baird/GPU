# Quartus project setup for the COMPOSED ISSUE-LOOP fit probe (P44 —
# `issue_cluster`: warp_scheduler + scoreboard + the spine (opcol +
# gprf_file + wb_arbiter) + alu_unit + divide_unit, wires only; the first
# closed-loop DUT — issue, collect, execute, arbitrate, write back, clear).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_issue_cluster.f.
set rev issue_cluster
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_issue_cluster
# Standard effort — the same basis as P43 and every member's standalone fit,
# so the composed number is comparable with the sum it is measured against.
# Timing is INFORMATIONAL at this scale (the ratified plan decision, P23/P27/
# P34 precedent), so raised effort would buy a number no gate reads.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE issue_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE prio_lowest_oh.sv
set_global_assignment -name SYSTEMVERILOG_FILE rr_ptr.sv
set_global_assignment -name SYSTEMVERILOG_FILE pipe_delay.sv
set_global_assignment -name SYSTEMVERILOG_FILE gprf_file.sv
set_global_assignment -name SYSTEMVERILOG_FILE opcol.sv
set_global_assignment -name SYSTEMVERILOG_FILE wb_arbiter.sv
set_global_assignment -name SYSTEMVERILOG_FILE scoreboard.sv
set_global_assignment -name SYSTEMVERILOG_FILE warp_scheduler.sv
set_global_assignment -name SYSTEMVERILOG_FILE alu_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE divide_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE issue_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_issue_cluster.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
