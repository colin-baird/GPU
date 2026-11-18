# The Fmax campaign's second constraint point for the whole-SM probe: 2.9 ns
# (345 MHz), an
# OVER-constraint chosen so the placer and router work the design and the
# timing reports rank the genuinely logic-bound paths. At the 4.000 ns gate
# period -- and at common/clocks.xdc's 6.667 ns -- the clean SM
# meets timing and every "worst" path is 90-96 % route delay: the placer
# spending its slack, not a critical path. An over-constraint, not the
# gate period (rtl/CLAUDE.md rule 7).
# Use: VV_XDC=sm_top/fmax_2p9.xdc VV_JOB=vv-sm-top-<round> ./submit.sh sm_top
create_clock -name clk -period 2.900 [get_ports clk]
