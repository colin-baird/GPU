# synth_probe_mul_dsp_pressure (P37: the composed tensor_array +
# multiply_unit DSP-pressure fit probe) - canonical file list (packages
# first, then prim -> common -> core -> probe).
core/dispatch_pkg.sv
core/tensor_pkg.sv
prim/prim_mult8_s_p3.sv
prim/prim_mult33_s_p3.sv
common/pipe_delay.sv
core/tensor_dpu.sv
core/tensor_array.sv
core/multiply_unit.sv
synth/probes/mul_dsp_pressure/synth_probe_mul_dsp_pressure.sv
