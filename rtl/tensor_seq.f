# tensor_seq unit (tensor orchestrator stream sequencer: start scheduling and
# the array beat runs) - canonical file list (single source of truth for tool
# file lists; packages first, then prim -> common -> core). The unit holds no
# storage and instantiates nothing, so it carries no fit probe of its own: its
# one timing question is the cross-module index leg, measured at the cluster
# fit.
core/tensor_pkg.sv
core/tensor_seq.sv
