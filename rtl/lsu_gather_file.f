# lsu_gather_file unit (the per-warp load gather buffer file: the assembly
# point for load data between the L1's line-extraction writeback and the
# writeback arbiter, spec 5.2.1) - canonical file list (single source of truth
# for tool file lists; packages first, then prim -> common -> core).
core/lsu_pkg.sv
prim/prim_ram_sdp_be.sv
common/prio_lowest_oh.sv
core/lsu_gather_file.sv
