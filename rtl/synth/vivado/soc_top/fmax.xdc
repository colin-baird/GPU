# The multi-SM probe's clock: the single-SM Fmax campaign's 3.2 ns
# over-constraint unchanged (its closed worst path was ~3.23 ns ≈ 309 MHz),
# so the two probes' path rankings are comparable and the report ranks the
# genuinely logic-bound families rather than the placer spending slack.
# Timing on this job is INFORMATIONAL by decision: the question is the route
# and the census at 2x the SM (~78 % of the xcku5p's LUTs), and a WNS
# regression against the single-SM number is read by family + count, never
# adopted or "closed" here. Not the project's timing gate (rtl/CLAUDE.md
# rule 7 as amended for this top: Vivado/xcku5p is the multi-SM tree's
# declared physical home, and Quartus/A6 authority does not extend to it).
# Use: VV_XDC=soc_top/fmax.xdc ./submit_soc_top.sh
create_clock -name clk -period 3.200 [get_ports clk]
