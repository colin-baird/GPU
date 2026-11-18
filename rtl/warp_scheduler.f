# warp_scheduler unit (the spec 4.3 issue stage: the loose round-robin scan,
# the issue bookkeeping, the branch shadow, the spec 4.9 barrier park/release,
# the spec 4.9.1 grid-barrier plane and the per-warp side state) - canonical
# file list (packages first, then prim -> common -> core). dispatch_pkg then
# issue_pkg, the two issue-side packages; common/prio_lowest_oh is the
# round-robin scan's first-eligible encode (the rtl/common reuse rule - a
# private prefix-zero network would be a review-blocking defect), and
# common/rr_ptr is the scan's pointer. No prim: this unit instantiates no
# storage wrapper, so its cost is 0 M10K / 0 MLAB / 0 DSP by construction.
core/dispatch_pkg.sv
core/issue_pkg.sv
common/prio_lowest_oh.sv
common/rr_ptr.sv
core/warp_scheduler.sv
