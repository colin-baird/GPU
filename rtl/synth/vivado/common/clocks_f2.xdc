# The F2 DEPLOYMENT constraint set: the two clocks the AWS F2 shell actually
# gives the custom logic (resources/aws_f2_target.md), and the asynchronous
# relationship between them.
#
# THE CLOCK-NAME -> PORT ASSUMPTION. This file constrains ports literally
# named `clk` and `axi_clk`. Every top that reads it must carry exactly those
# two clock port names: `avl_axi3_bridge`, `host_data_bridge` and `cl_core`
# all do. A top with different clock port names needs its own XDC beside its
# probe directory (`hbm_port_mux/clocks.xdc` and `ram_sdp_dc/clocks.xdc` are
# the two that do), because a create_clock whose get_ports matches nothing
# leaves that domain unclocked -- and an unclocked domain does not fail, it
# silently vanishes from WNS.
#
#   clk      4.000 ns = 250 MHz -- the shell's clk_main_a0, the SM/shell
#                       domain. NOT the 150 MHz Cyclone V figure: these units
#                       never enter the DE-10 Nano build, so the honest
#                       question for them is the deployment clock, not the A6
#                       one. Quartus/A6 authority (rtl/CLAUDE.md rule 7) is
#                       untouched by that -- it simply does not reach here.
#   axi_clk  2.222 ns = 450 MHz -- the HBM pseudo-channel AXI3 port domain.
#
# WHY THE ASYNCHRONOUS GROUP IS LOAD-BEARING. The two domains meet only
# through `common/fifo_async` (Gray-coded pointers) and `common/sync_2ff`
# (single-bit levels) -- that is the whole crossing inventory, by the
# rtl_coding_standard.md clocking rule. Timing those crossings as synchronous
# would put every Gray-pointer bit and every synchronizer input on a
# cross-domain path with no defined phase relationship: WNS would be flooded
# with paths that are false by construction, and the real intra-domain
# families would be buried under them. Grouping the two clocks asynchronous
# is the statement that the synchronizers are the timing contract, and it is
# what makes the per-domain WNS rows readable.
#
# READING THE RESULT. `<rev>.metrics.txt` records ONE clock (build.tcl takes
# get_clocks' first) and its `worst_setup_slack_ns` is the worst path across
# BOTH domains, so the per-domain numbers come from the clock summary and
# intra-clock tables in `<rev>.timing.rpt`. Quote the domain with the
# constraint that produced it.
create_clock -name clk     -period 4.000 [get_ports clk]
create_clock -name axi_clk -period 2.222 [get_ports axi_clk]
set_clock_groups -asynchronous -group [get_clocks clk] -group [get_clocks axi_clk]
