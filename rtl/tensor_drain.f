# tensor_drain unit (tensor orchestrator drain tracker: the TMEM accumulate
# walk, the overwrite write, completion serialization and the spec 4.3
# two-cycles-ahead drain-read parity status) - canonical file list (single
# source of truth for tool file lists; packages first, then prim -> common ->
# core). The unit's only storage is one shallow fifo_reg of descriptors, so it
# carries no fit probe of its own: its cost and its one cross-module path are
# measured at the cluster fit.
core/tensor_pkg.sv
common/fifo_reg.sv
core/tensor_drain.sv
