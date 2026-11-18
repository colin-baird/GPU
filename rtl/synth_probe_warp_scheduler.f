# synth_probe_warp_scheduler (P43: the issue PAIR — warp_scheduler +
# scoreboard — standalone fit probe) - canonical file list (packages first,
# then prim -> common -> core -> probe). The union of warp_scheduler.f and
# scoreboard.f (deduped) plus the probe top; no prim, because neither unit
# instantiates a storage wrapper (0 M10K / 0 MLAB / 0 DSP by construction).
core/dispatch_pkg.sv
core/issue_pkg.sv
common/prio_lowest_oh.sv
common/rr_ptr.sv
core/warp_scheduler.sv
core/scoreboard.sv
synth/probes/warp_scheduler/synth_probe_warp_scheduler.sv
