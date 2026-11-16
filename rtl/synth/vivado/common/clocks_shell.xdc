# The F2 deployment SHELL clock alone: `clk` at 250 MHz (clk_main_a0), for the
# soc-scope units that live entirely in that one domain -- `soc_csr`,
# `load_bridge`, `load_router`.
#
# 250 MHz is the gate period for the SM/shell domain (rtl/CLAUDE.md rule 7):
# the deployment clock the shell supplies. `common/clocks.xdc`'s 150 MHz is
# the shelved Cyclone V target's period and would be measuring nothing anyone
# will run these units at.
#
# The clock-name -> port assumption is the same as `clocks_f2.xdc`: the port
# must be literally `clk`. A create_clock matching no port leaves the design
# unclocked, which reads as WNS 1e+30 and "Timing had been disabled during
# Placer" -- a red flag, never a pass.
#
# Non-clock ports stay unconstrained: out-of-context synthesis inserts no
# buffers and their paths stay out of WNS, the Quartus VIRTUAL_PIN analogue.
create_clock -name clk -period 4.000 [get_ports clk]
