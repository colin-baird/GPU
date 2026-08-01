# Clock constraint for the tensor_core_cluster probe. This file, not
# ../common/clocks.sdc, is what the cluster job ships (the submit script rsyncs
# it under the same flat name), so the cluster's constraint can move
# independently of the per-unit probes.
#
# CONSTRAINED AT 150 MHz, GATED AT 133 MHz. The constraint is deliberately
# tighter than the gate (overconstrain methodology): this fitter converges
# just-short of whatever period it is asked for, so relaxing the constraint to
# the gate surrenders more than the relaxation — measured directly on this
# netlist: constrained at 6.667 ns it achieves 7.33 ns (passes the 7.5 ns gate
# with margin); constrained at 7.5 ns it achieves only ~7.79 ns (fails its own
# target). The 133 MHz gate is therefore encoded in expected.json as a slack
# floor (worst_setup_slack_ns >= -0.833, i.e. achieved period <= 7.5 ns), not
# by relaxing this clock. The 150 MHz campaign itself (slack >= 0 here) re-opens
# at full-SM floorplanning on the global stall broadcast; decision trail in
# resources/fpga_resource_budget.md (P10 row) and resources/project_status.md.
create_clock -name clk -period 6.667 [get_ports clk]
