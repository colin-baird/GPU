# gprf_file unit (the general-purpose register file: 32 per-lane banks at
# {warp, reg} RAM addressing, 2R+1W via prim_ram_sdp replication, spec 7) -
# canonical file list (packages first, then prim -> common -> core).
core/dispatch_pkg.sv
prim/prim_ram_sdp.sv
core/gprf_file.sv
