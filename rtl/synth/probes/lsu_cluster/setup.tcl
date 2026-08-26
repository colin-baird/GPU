# Quartus project setup for the COMPOSED LOAD/STORE UNIT fit probe (P27 —
# `lsu_cluster`: address generation, the decoupling FIFO, the coalescing unit,
# the whole L1 data cache and its transport, and the load gather buffer file,
# at the shipped shape).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/lsu_cluster.f (packages first) until the generator lands.
set rev lsu_cluster
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_lsu_cluster
# Standard effort, matching P23's composed L1 fit and P18's array campaign: the
# L1 is by far the dominant member of this composition, and a fit at any other
# effort would not be comparable to the numbers this probe is read against.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
# ROUTABILITY DIVERGENCE FROM THE OTHER PROBES (user decision 2026-08-09): the
# default-config fit of this composition terminates in routing congestion
# (peak 62% interconnect in one region at placement effort 1) with every
# resource gate passing, so this probe alone raises placement effort and
# enables aggressive routability optimization. Resource equalities are
# unaffected; the informational slack is read knowing it sits on a different
# effort basis than P17-P26, and expected.json's prose records the same.
set_global_assignment -name PLACEMENT_EFFORT_MULTIPLIER 4.0
set_global_assignment -name FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION ALWAYS
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp_be.sv
set_global_assignment -name SYSTEMVERILOG_FILE prio_lowest_oh.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_reg.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_ram.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_bank_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_data_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_tag_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_pin_file.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_mshr.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_fill_skid.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_mem_if.sv
set_global_assignment -name SYSTEMVERILOG_FILE mem_bus_wrapper.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_mem_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_l1.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_agen.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_addr_fifo.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_coalescer.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_gather_file.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_lsu_cluster.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
