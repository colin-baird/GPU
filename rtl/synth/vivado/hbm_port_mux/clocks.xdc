# `hbm_port_mux` lives ENTIRELY in the HBM port's fast domain, so its whole
# constraint is one clock: `axi_clk` at 2.222 ns = 450 MHz, the F2 deployment
# period for the AXI3 pseudo-channel ports (resources/aws_f2_target.md).
#
# There is no `clk` port to constrain and no clock group to declare. The
# node's two asynchronous inputs -- `bridge_idle` and `host_port_idle`, both
# SM/shell-domain registered levels -- are by design the only cross-domain
# signals it sees, and the `sync_2ff` pair inside the module IS their timing
# contract. Under out-of-context synthesis they are unconstrained boundary
# ports (no buffers, no clock reaching them), so they are already out of WNS
# and no false-path exception is needed to keep them there; in the composed
# `cl_core` fit they become real crossings and `common/clocks_f2.xdc`'s
# asynchronous group covers them.
#
# 450 MHz on a unit this small is not expected to be news. What the row is
# for is the census beside it: a 2:1 AXI3 owner mux is muxes, one owner
# register and two synchronizers, so nothing should infer.
create_clock -name axi_clk -period 2.222 [get_ports axi_clk]
