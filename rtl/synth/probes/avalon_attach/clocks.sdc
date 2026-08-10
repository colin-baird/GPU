# Clock constraint for the Avalon attach probe (P29). This file, not
# ../common/clocks.sdc, is what the job ships: the clock enters through the
# generated system's exported port, whose name is `clk_clk` rather than the
# bare `clk` every hand-written probe top uses.
#
# CONSTRAINED AND GATED AT 150 MHz. Unlike the cluster probes there is no
# two-tier floor here: the attach is small, it sits between the SM and the only
# path to external memory, and it cannot be floorplanned around later. If it
# will not close 150 MHz standing alone with nothing else on the device, that
# is the finding this probe exists to surface -- see expected.json.
create_clock -name clk -period 6.667 [get_ports clk_clk]
