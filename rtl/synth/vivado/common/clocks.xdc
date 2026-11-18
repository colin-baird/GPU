# The fallback constraint for a probe whose probes.tsv row selects no other:
# 6.667 ns (150 MHz), the same period the shelved Quartus flow's clocks.sdc
# carries.
#
# This is NOT the project's gate period. The gate is the F2's clocks
# (clocks_shell.xdc / clocks_f2.xdc; rtl/CLAUDE.md rule 7), and this part
# meets 150 MHz with room to spare, so a green slack against this file is not
# news. What the
# constraint buys here is a defined clock -- with no XDC, Vivado reports WNS
# 1e+30 and the placer prints "Timing had been disabled during Placer", which
# is a meaningless number, not a passing one.
#
# The probe tops' non-clock ports are deliberately left unconstrained: under
# out-of-context synthesis they carry no buffers and their paths stay out of
# WNS, which is what the Quartus flow's VIRTUAL_PIN assignments achieve.
create_clock -name clk -period 6.667 [get_ports clk]
