# Clock constraint for the tensor_smem_cluster probe. This file, not
# ../common/clocks.sdc, is what the composed-cluster job ships (the submit
# script rsyncs it under the same flat name), so the cluster's constraint can
# move independently of the per-unit probes.
#
# CONSTRAINED AT 150 MHz, GATED AT 133 MHz — the mechanism the tensor cluster
# established, carried over unchanged. The constraint is deliberately tighter
# than the gate (overconstrain methodology): this fitter converges just-short of
# whatever period it is asked for, so relaxing the constraint to the gate
# surrenders more than the relaxation — measured directly on the tensor-only
# netlist, which achieved 7.33 ns when constrained at 6.667 ns but only ~7.79 ns
# when constrained at 7.5 ns. The 133 MHz gate is therefore encoded in
# expected.json as a slack floor (worst_setup_slack_ns >= -0.833, i.e. achieved
# period <= 7.5 ns), not by relaxing this clock. The 150 MHz campaign itself
# (slack >= 0 here) re-opens at full-SM floorplanning on the global stall
# broadcast; decision trail in resources/fpga_resource_budget.md and
# resources/project_status.md.
create_clock -name clk -period 6.667 [get_ports clk]
