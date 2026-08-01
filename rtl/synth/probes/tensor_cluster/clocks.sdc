# Clock constraint for the tensor_core_cluster probe. This file, not
# ../common/clocks.sdc, is what the cluster job ships (the submit script rsyncs
# it under the same flat name), so the cluster's gate can move independently of
# the per-unit probes, which always hold the shared 150 MHz constraint.
#
# The cluster is GATED AT 133 MHz (7.5 ns) — a two-tier timing policy: units
# close 150 MHz standalone (the shallow-cone design discipline); the composed
# cluster's integration gate is 133 MHz for bring-up. The measured 150 MHz
# residual is the global `stall` CE broadcast (~36k loads, combinational by the
# freeze contract) plus two sub-0.3 ns fanout tails; the stall distribution is
# an SM-level design question deferred to full-SM floorplanning, where the
# 150 MHz campaign resumes. Decision and fit history:
# resources/fpga_resource_budget.md (P10 row) and resources/project_status.md.
create_clock -name clk -period 7.5 [get_ports clk]
