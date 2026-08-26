# Quartus project setup for the address-generation FRONT END fit probe (P24 —
# `lsu_agen` wired to `lsu_addr_fifo` at the global push face, at the shipped
# shape: LANES 32, BEAT_LANES 8 so BEATS 4, ENTRIES 4 — a 512-bit beat record
# through a 16 x 512 fifo_ram, and a 44-bit meta record through a 4-entry
# fifo_reg). The two are measured as a pair because the entry gate
# (entry_free_q -> the AGEN's pre-walk check) and the entry accounting (first
# beat push -> the count) are the only cones either half has that the other
# does not terminate.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/lsu_agen.f + rtl/lsu_addr_fifo.f (packages first, then prim -> common ->
# core) until the generator lands.
set rev lsu_agen_fifo
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_lsu_agen_fifo
# Standard effort, no routability override. This is an 8-wide adder bank behind
# a 4:1 beat mux plus FIFO control; the P11/P18 routing failure class needs a
# crossbar, which this design does not contain. A default-effort fit is the
# honest measurement.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_ram.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_reg.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_agen.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_addr_fifo.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_lsu_agen_fifo.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
