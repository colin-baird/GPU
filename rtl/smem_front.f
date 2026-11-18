# smem_front (the shared-memory front end: lsu_cluster's AGU beat/meta push
# face assembled into one smem_pkg::smem_fifo_entry_t on the meta cycle, plus
# the first-beat entry gate, spec 2.4 / 5.1 / 5.7) - canonical file list
# (single source of truth for tool file lists; packages first, then
# prim -> common -> core).
core/lsu_pkg.sv
core/smem_pkg.sv
common/pipe_delay.sv
core/smem_front.sv
