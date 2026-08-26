# Quartus project setup for the composed DSP-pressure fit probe (P37 —
# tensor_array + multiply_unit side by side: does the fitter re-pack the
# array's 8x8 multiplies denser when the multiply unit's 33x33 lanes also
# demand DSP blocks?).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_mul_dsp_pressure.f.
set rev mul_dsp_pressure
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_mul_dsp_pressure
# Standard effort: the composed-probe basis (P23/P27/P31/P34 comparability).
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult8_s_p2.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult33_s_p3.sv
set_global_assignment -name SYSTEMVERILOG_FILE pipe_delay.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pe.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE multiply_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_mul_dsp_pressure.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
