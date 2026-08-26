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
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_copy_engine
# EFFORT DIVERGENCE FROM THE OTHER LEAF PROBES (user decision, round 6). Rounds
# 1-5 ran the P24-P26 leaf default -- standard effort, no routability override --
# on the reasoning that a few thousand ALM around two wrapper groups does not
# need the P11/P18 escalation. Five rounds of structural work have since taken
# this unit from -5.943 to -0.550 and left TWO sub-nanosecond families that are
# almost pure INTERCONNECT rather than logic depth: the rank-1 source select's
# fan-out (banded in RTL this round) and the line-buffer M10K's flow-through
# launch into the record bus -- the latter being P18's exact family, on the same
# wrapper in the same bypassed configuration. Raised effort is what recovered
# P27's equivalent, and it targets the M10K family WITHOUT touching
# `OUTPUT_REG`, which would cost a priming cycle and change the presentation
# cadence.
#
# THE COST OF THE CHOICE, STATED SO IT IS NOT FORGOTTEN: this probe's slack is
# now on P27's/P31's effort basis and is NOT comparable to the default-effort
# leaf probes P17-P26, nor to this unit's own rounds 1-5. The RESOURCE
# equalities are unaffected -- they are the hard gate and they held exact
# through every round. expected.json's prose and the probe register carry the
# same caveat.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name PLACEMENT_EFFORT_MULTIPLIER 4.0
set_global_assignment -name FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION ALWAYS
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
