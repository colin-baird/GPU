# Quartus project setup for the three-consumer composed DSP-pressure fit
# probe (P42 — tensor_array + multiply_unit + sfu_unit side by side: with
# every real DSP consumer present at once, does the fitter re-pack the
# array's 8x8 multiplies far enough toward its 86-block floor to absorb the
# multiply unit's 12 and the SFU's 2?).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat; the file set is hand-synced to
# rtl/synth_probe_dsp_pressure3.f.
set rev dsp_pressure3
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_dsp_pressure3
# Standard effort: the composed-probe basis (P23/P27/P31/P34), and the same
# effort P37 used — the two DSP-pressure probes' numbers must be comparable.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE dispatch_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult8_s_p2.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult33_s_p3.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult18x2_s_p2.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE pipe_delay.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_pe.sv
set_global_assignment -name SYSTEMVERILOG_FILE tensor_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE multiply_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE sfu_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_dsp_pressure3.sv
set_global_assignment -name SDC_FILE clocks.sdc
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
