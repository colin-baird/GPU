# Quartus project setup for the FRONT-END fit probe -- RAISED-EFFORT VARIANT (P46 —
# `frontend_cluster`: the spec 4.2 fetch stage (PC file, round-robin scan,
# static predictor, redirect apply, fetch→decode sideband) + the spec 4.1/5.5
# instruction image and its load port + the landed decode half (decode map,
# pending slot, the eight per-warp buffers and the two-deep head face); wires
# only between them).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_frontend_cluster.f.
set rev frontend_cluster
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_frontend_cluster
# Standard effort: the leaf-unit basis every other unit's standalone fit uses,
# and specifically the basis the decode half was measured on — the two numbers
# are only comparable if the effort matches.
# RAISED-EFFORT VARIANT (the placement datapoint, not the gate's basis): the
# front end's worst paths are four-level cones whose data delay is mostly
# single-net hops between the pick, the buffer's write array and the image
# column, so this variant asks the fitter for maximum placement effort,
# maximum router timing effort and combinational physical synthesis with
# register duplication -- the explicit knobs, since this install rejects the
# OPTIMIZATION_MODE presets -- and NO register retiming, so the netlist keeps
# the shape the standard fit measured and the delta is attributable to
# placement alone.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name PLACEMENT_EFFORT_MULTIPLIER 4.0
set_global_assignment -name ROUTER_TIMING_OPTIMIZATION_LEVEL MAXIMUM
set_global_assignment -name PHYSICAL_SYNTHESIS_COMBO_LOGIC ON
set_global_assignment -name PHYSICAL_SYNTHESIS_REGISTER_DUPLICATION ON
set_global_assignment -name PHYSICAL_SYNTHESIS_REGISTER_RETIMING OFF
set_global_assignment -name PHYSICAL_SYNTHESIS_EFFORT EXTRA
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE issue_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE rv_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE rr_ptr.sv
set_global_assignment -name SYSTEMVERILOG_FILE fetch_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE instr_mem.sv
set_global_assignment -name SYSTEMVERILOG_FILE decode_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE instr_buffer.sv
set_global_assignment -name SYSTEMVERILOG_FILE decode_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE frontend_cluster.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_frontend_cluster.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
