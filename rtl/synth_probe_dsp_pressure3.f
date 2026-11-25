# synth_probe_dsp_pressure3 (P42: the three-consumer composed DSP-pressure
# fit probe - tensor_array + multiply_unit + sfu_unit) - canonical file list
# (packages first, then prim -> common -> core -> probe). The merge of
# tensor_array.f + multiply_unit.f + sfu_unit.f with the shared entries
# (core/dispatch_pkg.sv, common/pipe_delay.sv) deduped; the three DUTs share
# no wire in the probe top.
core/dispatch_pkg.sv
core/tensor_pkg.sv
prim/prim_mult8_s_p3.sv
prim/prim_mult33_s_p3.sv
prim/prim_mult18x2_s_p2.sv
prim/prim_ram_sdp.sv
prim/prim_ram_mlab.sv
common/pipe_delay.sv
core/tensor_dpu.sv
core/tensor_array.sv
core/multiply_unit.sv
core/sfu_unit.sv
synth/probes/dsp_pressure3/synth_probe_dsp_pressure3.sv
