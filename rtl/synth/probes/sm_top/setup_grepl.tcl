# Quartus project setup for the WHOLE-SM fit probe (P48 -- `sm_top`: the full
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
# The writeback stall's distribution (spec §4.7). `wb_arbiter` computes the
# stall equation into a kept node (`wb_stall_d`) and registers it into a
# per-consumer, per-≤2K-clock-enable-group replica bank (`STALL_REPL`, 39
# `dont_merge` flops, the tensor array one per PE row). The EQUATION rides a
# single global network into that bank -- equation -> global -> local flops
# in one cycle: the insertion delay lands on the flop-to-flop path that ends
# at the bank, where there is slack, and every consumer sees only fabric
# routing from a flop placed beside it. Exactly one net is promoted; the kept
# node cannot be duplicated behind the assignment, so no second insertion can
# chain in series with it. The alternative (STALL_REPL 1 and the one flop on
# the global, `setup_flop_global.tcl`) routes too but leaves the stall flop at
# the head of the frontend family, the insertion sitting in front of the
# reconv -> fetch tail.
# `rst_n` (5.4K endpoints, a synchronous reset) rides its own global: a
# registered level whose insertion delay costs nothing on any data path.
set_instance_assignment -name GLOBAL_SIGNAL ON -to rst_n
set_instance_assignment -name GLOBAL_SIGNAL ON -to "sm_outer_cluster:u_outer|issue_cluster:u_issue|wb_arbiter:u_wb_arbiter|wb_stall_d"
# THE REPLICA-PROMOTION DATAPOINT (this file only; setup.tcl is the default).
# The two bank replicas still carrying >= 2K fabric fan-out after the
# equation's promotion -- wb_stall_bank_q[13] (4,479 endpoints) and [7]
# (2,483) -- ride global lines of their own, three networks used of sixteen.
# This is a ROUTING datapoint on the write-port neighbourhood, not a timing
# proposal: a replica on a global puts the insertion delay on the consumer
# side of the flop, in front of the logic it enables (the setup_flop_global
# reading), so the number to read is whether the router clears the region,
# and the slack only after that.
set_instance_assignment -name GLOBAL_SIGNAL ON -to "sm_outer_cluster:u_outer|issue_cluster:u_issue|wb_arbiter:u_wb_arbiter|wb_stall_bank_q[13]"
set_instance_assignment -name GLOBAL_SIGNAL ON -to "sm_outer_cluster:u_outer|issue_cluster:u_issue|wb_arbiter:u_wb_arbiter|wb_stall_bank_q[7]"
project_close
