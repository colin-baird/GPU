# The Fmax campaign's second constraint point for the whole-SM probe: 2.9 ns
# (345 MHz), an
# OVER-constraint chosen so the placer and router work the design and the
# timing reports rank the genuinely logic-bound paths. At the project's
# 150 MHz constraint (common/clocks.xdc) -- and at 250 MHz -- the clean SM
# meets timing and every "worst" path is 90-96 % route delay: the placer
# spending its slack, not a critical path. Not the project's timing gate
# (rtl/CLAUDE.md rule 7); Quartus on the A6 remains the physical authority.
# Use: VV_XDC=sm_top/fmax_2p9.xdc SM_JOB=vv-sm-top-<round> ./submit_sm_top.sh
create_clock -name clk -period 2.900 [get_ports clk]
