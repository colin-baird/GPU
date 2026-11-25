# tensor_seq unit (tensor orchestrator stream sequencer: start scheduling and
# the array's activation beat run) - canonical file list (single source of truth
# for tool file lists; packages first, then prim -> common -> core). The unit
# holds no storage beyond a slot delay line, so it carries no fit probe of its
# own: its one timing question is the cross-module index leg, measured at the
# cluster fit.
core/tensor_pkg.sv
common/pipe_delay.sv
core/tensor_seq.sv
