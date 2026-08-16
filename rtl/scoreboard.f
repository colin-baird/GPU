# scoreboard unit (the spec 8 state block: the per-(warp,reg) GPRF pending
# plane and the three per-warp outstanding-counter families, un-gated by the
# writeback stall) - canonical file list (packages first, then prim ->
# common -> core). dispatch_pkg rides along so the two issue-side packages
# stay parse-checked together as the pair the scheduler will consume.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/scoreboard.sv
