# synth_probe_issue_cluster (P44: the composed issue->execute->writeback loop
# fit probe) - canonical file list (packages first, then prim -> common ->
# core -> probe). issue_cluster.f plus the probe top; the only prim is
# gprf_file's prim_ram_sdp (64 bank replicas = the cluster's whole storage,
# the m10k == 64 gate), the commons the scheduler's prio_lowest_oh and rr_ptr
# and the pipe_delay on the cluster's TMEM row sideband.
core/dispatch_pkg.sv
core/issue_pkg.sv
prim/prim_ram_sdp.sv
common/prio_lowest_oh.sv
common/pipe_delay.sv
common/rr_ptr.sv
core/gprf_file.sv
core/opcol.sv
core/wb_arbiter.sv
core/scoreboard.sv
core/warp_scheduler.sv
core/alu_unit.sv
core/divide_unit.sv
core/issue_cluster.sv
synth/probes/issue_cluster/synth_probe_issue_cluster.sv
