# copy_dispatch (the COPY dispatch shim: the per-warp copy shape file written
# off the CPSHAPE marker sideband, and copy_engine's descriptor accept face
# built by snapshotting it at CPASYNC, spec 2.7 / 4.4 / 4.5 / 4.6.2) -
# canonical file list (single source of truth for tool file lists; packages
# first, then prim -> common -> core).
core/dispatch_pkg.sv
common/pipe_delay.sv
core/copy_dispatch.sv
