# The F2 deployment SHELL clock alone: `clk` at 250 MHz (clk_main_a0), for the
# soc-scope units that live entirely in that one domain -- `soc_csr`,
# `load_bridge`, `load_router`.
#
# 250 MHz, NOT the 150 MHz of `common/clocks.xdc`. That file exists so a
# Vivado round and a Quartus round ask the same question about a unit that is
# in both builds. These units are in neither Cyclone V build: they are
# F2/Vivado-home, so the honest question is the deployment clock the shell
# supplies, and 150 MHz would be measuring nothing anyone will run them at.
# Quartus on the A6 remains the physical authority (rtl/CLAUDE.md rule 7) for
# everything that does enter that build; it simply does not reach these.
#
# The clock-name -> port assumption is the same as `clocks_f2.xdc`: the port
# must be literally `clk`. A create_clock matching no port leaves the design
# unclocked, which reads as WNS 1e+30 and "Timing had been disabled during
# Placer" -- a red flag, never a pass.
#
# Non-clock ports stay unconstrained: out-of-context synthesis inserts no
# buffers and their paths stay out of WNS, the Quartus VIRTUAL_PIN analogue.
create_clock -name clk -period 4.000 [get_ports clk]
