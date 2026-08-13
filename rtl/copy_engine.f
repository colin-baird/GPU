# copy_engine (the asynchronous global->SMEM copy engine: command FIFO, row
# walker, line-buffer file, SMEM write formatter, grant and completion, spec
# 2.7 / 4.6.2 / 5.3.4 / 5.7) - canonical file list (single source of truth for
# tool file lists; packages first, then prim -> common -> core).
core/lsu_pkg.sv
core/smem_pkg.sv
prim/prim_ram_sdp.sv
common/fifo_ram.sv
core/copy_engine.sv
