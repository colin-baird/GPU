# `prim_ram_sdp_dc` names its clock ports `wr_clk` and `rd_clk`, not
# `clk`/`axi_clk`, so it cannot read `common/clocks_f2.xdc` -- a create_clock
# whose get_ports matches nothing leaves the domain unclocked, and an
# unclocked domain does not fail, it silently drops out of WNS.
#
# BOTH PORTS AT THE FAST PERIOD (2.222 ns = 450 MHz), deliberately. The
# wrapper is instantiated in BOTH crossing directions by `common/fifo_async`:
# in a command crossing the write port is the SM domain and the read port is
# the AXI domain; in a response crossing they swap. Rather than pick one
# direction and leave the other unmeasured, the probe constrains both ports
# at the tighter of the two deployment periods -- whichever port lands in the
# 450 MHz domain in a given instantiation, this run has already asked the
# harder question of it. The SM-domain side at 4.000 ns is strictly easier
# and needs no separate round.
#
# The asynchronous group is the same statement `clocks_f2.xdc` makes: the two
# ports have no phase relationship, and the wrapper's own cross-domain access
# contract (a read is defined only once the covering write pointer has
# crossed a 2-flop synchronizer) is what orders them -- not timing. Without
# the group, every mem_q bit would show as a cross-domain path that is false
# by construction.
create_clock -name wr_clk -period 2.222 [get_ports wr_clk]
create_clock -name rd_clk -period 2.222 [get_ports rd_clk]
set_clock_groups -asynchronous -group [get_clocks wr_clk] -group [get_clocks rd_clk]
