# Quartus project setup for the WHOLE-SM fit probe -- VARIANT: flop-then-global stall (see the tail) (P48 -- `sm_top`: the full
# single-SM GPU, every unit in the synthesizable tree composed as one node).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
#
# THE DEVICE IS NOT THE PROJECT TARGET. This probe fits on the LARGEST Cyclone V
# -- the E-series A9 (5CEBA9F31C7: 113,560 ALM / 342 DSP / 1,220 M10K), not the
# DE-10 Nano's SE A6 (41,910 / 112 / 557). The whole SM does not fit the A6
# before area optimization -- the members' own harvests alone sum past 41,910
# ALM and past 112 DSP -- so the A6 cannot answer the questions this probe
# exists for (does the composition fit AT ALL, what is its real composed ALM /
# storage / DSP total, and where does timing land at full scale). The A9 is the
# same 28 nm family, the same M10K / MLAB / variable-precision DSP primitives
# behind every `rtl/prim/` wrapper, the same synthesis front end, and the same
# speed grade (7), so every resource figure and every path family it reports is
# a direct statement about the shipped RTL; only the routing distances differ.
# Speed-grade caveat: the A6 is an I7 (100 C slow corner), the A9 ships in C7
# (85 C) -- the slow-corner models differ by the temperature range only, so
# read this probe's slack as very slightly OPTIMISTIC against the I7 basis.
#
# Sources are rsync'd flat into the job dir together with rtl/sm_top.f, the
# canonical file list, and the project is populated FROM THAT LIST at setup
# time (basename of each non-comment line) rather than from a hand-synced
# copy: this is the one probe whose file set is the whole tree, and a hand
# copy of a 69-line list would drift on the first module rename.
set rev sm_top
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CEBA9F31C7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY sm_top
set fh [open sm_top.f r]
while {[gets $fh line] >= 0} {
    set line [string trim $line]
    if {$line eq "" || [string index $line 0] eq "#"} { continue }
    set_global_assignment -name SYSTEMVERILOG_FILE [file tail $line]
}
close $fh
# Standard effort with the P27/P31 routability posture (placement effort 4.0,
# aggressive routability ALWAYS): this design is a strict SUPERSET of P31's,
# which inherited the posture because P27's composition terminates in routing
# congestion at default effort. The resource totals are unaffected by it; the
# slack is read on the P27/P31 basis and not on the leaf units' default-effort
# basis.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name PLACEMENT_EFFORT_MULTIPLIER 4.0
set_global_assignment -name FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION ALWAYS
set_global_assignment -name SDC_FILE clocks.sdc
# Every port but clk is virtual: sm_top has no pin-out (its host control plane
# is a harness or a runner backend), and its Avalon + host + observability faces
# together exceed the package's I/O anyway. clk stays a real pin so the clock
# network is the global one the SDC constrains.
foreach p {
    rst_n lch_valid lch_pc lch_warps im_we im_waddr im_wdata pl_we pl_warp
    pl_reg pl_data tl_wen tl_addr tl_data zero_start panic_issue_inhibit
    fl_flush avl_read avl_write avl_address avl_burstcount avl_writedata
    avl_byteenable avl_waitrequest avl_readdatavalid avl_readdata active_q
    all_inactive lsu_idle lsu_busy_q smem_store_quiescent_q copy_busy_q
    tensor_empty tmem_zero_busy_q any_outstanding_tensor any_outstanding_copy
    any_outstanding_lsu pending_q outstanding_tensor_q outstanding_copy_q
    outstanding_lsu_q pf_valid_q pf_warp_q pf_cause_q pn_valid pn_warp pn_pc
    pn_cause dp_valid_q dp_op_a_q dp_op_b_q hd0_valid_q hd1_valid_q
    hd_pop ib_full_q diag_q mask_q rdr_valid rdr_warp rdr_target rdr_alu_valid
    rdr_walk_valid fx_valid fx_take dv_valid_q dv_due_q dv_take
    dv_busy_q gwb_valid_q gwb_accept swb_valid_q swb_take cmt_valid_q
    cmt_warp_q cmt_dest_q cmt_mask_q wb_stall_q obs_tmemrd_stall
    obs_tmemrd_data_valid_q obs_strm_req
} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
# dp_bundle_q is a packed-struct port (dispatch_pkg::dispatch_bundle_t), and a
# bare-name VIRTUAL_PIN on a struct port is IGNORED by the assignment engine
# (its 128 bits come out as real output pins -- harmless on this package, but
# noise in the pin and STA reports), so it is absent from the list above; the
# wildcard form is what reaches the elaborated bits.
set_instance_assignment -name VIRTUAL_PIN ON -to dp_bundle_q*
# ROUTABILITY ASSIGNMENT (physical, no RTL change). This node's routing failure
# mode is a single congestion hot-spot with device-wide routing nearly empty
# and almost every global line idle, so its highest-fan-out control nets belong
# on globals: promoting one removes tens of thousands of local/C4 segments from
# exactly the class of region that congests. `rst_n` is such a net (~5.4 K
# endpoints), and a global's ~2-3 ns insertion delay is free on a synchronous
# reset.
#
# The writeback stall carries NO global-network assignment. It leaves
# `wb_arbiter` as a REGISTERED, per-consumer-replicated flop bank (`STALL_REPL`
# copies, one per freeze-domain consumer, kept distinct by `dont_merge`), so
# the broadcast is already split at its source: each replica drives a small
# fan-out over ordinary fabric routing, and a global would only add insertion
# delay to a net that no longer needs the reach.
set_instance_assignment -name GLOBAL_SIGNAL ON -to rst_n
# VARIANT: FLOP-THEN-GLOBAL. The replica bank collapses to ONE flop beside the
# stall equation (top-level STALL_REPL = 1) and that flop's output rides a
# single global network to every consumer: the insertion delay lands on the
# consumer side of the register, the equation's cone ends at the flop with no
# global in it. Exactly one net is promoted -- the flop is a stable RTL name,
# not a synthesis duplicate, so nothing can chain a second insertion in
# series with it.
set_parameter -name STALL_REPL 1
set_instance_assignment -name GLOBAL_SIGNAL ON -to "sm_outer_cluster:u_outer|issue_cluster:u_issue|wb_arbiter:u_wb_arbiter|wb_stall_bank_q[0]"
project_close
