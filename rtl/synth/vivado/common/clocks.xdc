# 150 MHz SM clock target, the same constraint the Quartus flow's clocks.sdc
# carries -- kept identical so a Vivado round and a Quartus round are answering
# the same question, not two differently-constrained ones.
#
# The 150 MHz figure is the DE-10 Nano (Cyclone V SE) target and is NOT a
# Kintex UltraScale+ target: this part will meet it with room to spare, so a
# green Vivado slack number is not news and is not the project's timing gate.
# Quartus on the A6 remains the physical authority (rtl/CLAUDE.md). What the
# constraint buys here is a defined clock -- with no XDC, Vivado reports WNS
# 1e+30 and the placer prints "Timing had been disabled during Placer", which
# is a meaningless number, not a passing one.
#
# The probe tops' non-clock ports are deliberately left unconstrained: under
# out-of-context synthesis they carry no buffers and their paths stay out of
# WNS, which is what the Quartus flow's VIRTUAL_PIN assignments achieve.
create_clock -name clk -period 6.667 [get_ports clk]
