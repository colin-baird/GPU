# mem_port_link unit (the per-SM pipelined Avalon-MM link at soc_top's port
# seam: STAGES register ranks in each direction between the SM's master face
# and its port splitter, one per die boundary, a registered stop stale by
# the round trip and the far end's command FIFO absorbing it; spec 6.8,
# 5.6.1) - canonical file list.
#
# Storage is its member's: the far end's command FIFO is a fifo_mlab, whose
# ring is one prim_ram_mlab instance.
core/lsu_pkg.sv
prim/prim_ram_mlab.sv
common/fifo_mlab.sv
common/skid_reg.sv
core/mem_port_link_far.sv
core/mem_port_link.sv
