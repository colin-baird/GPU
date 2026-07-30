# synth_probe_array_pipe (pipelined-array timing-recovery probe) - canonical
# file list. The Quartus job setup.tcl (rtl/synth/probes/array_pipe/) is
# hand-synced to this list until the generator lands.
core/tensor_pkg.sv
prim/prim_mult8_s_p2.sv
common/pipe_delay.sv
synth/probes/array_pipe/synth_probe_tensor_pe_pipe.sv
synth/probes/array_pipe/synth_probe_tensor_array_pipe.sv
