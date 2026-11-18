# issue_cluster (the composed issue->execute->writeback loop: warp_scheduler +
# scoreboard + the spine (opcol + gprf_file + wb_arbiter) + alu_unit +
# divide_unit, wires only, spec 4.3-4.7 / 8) - canonical file list (packages
# first, then prim -> common -> core). The union of the seven members' lists
# (warp_scheduler.f, scoreboard.f, opcol.f, gprf_file.f, wb_arbiter.f,
# alu_unit.f, divide_unit.f), deduped, plus the node. The only prim is
# gprf_file's prim_ram_sdp (64 bank replicas = the cluster's whole storage);
# the commons are the scheduler's prio_lowest_oh and rr_ptr and the pipe_delay
# this node puts on the TMEM row sideband.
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
