# mem_port_splitter unit (the per-SM 1:C external-memory port splitter at
# soc_top's port seam: address-decoded burst routing across C Avalon-MM
# channel planes plus the issue-order reorder core; spec 6.8, 5.6.1) -
# canonical file list.
#
# Storage is its members': the ticket FIFO is fifo_reg (flops), and each
# channel's beat FIFO is a fifo_ram, whose bulk is one prim_ram_sdp instance.
core/lsu_pkg.sv
prim/prim_ram_sdp.sv
common/fifo_reg.sv
common/fifo_ram.sv
common/wrap_counter.sv
core/mem_port_splitter.sv
