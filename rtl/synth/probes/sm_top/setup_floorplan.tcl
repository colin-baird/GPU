# setup_floorplan.tcl -- setup_noobs.tcl plus a BANK FLOORPLAN: the 64 GPRF bank
# M10Ks pinned by plain location assignments (not LogicLock, which the Lite
# license strips) as lane-quads, eight blocks per column over seven M10K
# columns -- lanes 0-3 X40, 4-7 X52, 8-11 X57, 12-15 X72, 16-19 X87, 20-23 X94,
# 24-27 X103 (rows Y50-57, bank a/b of a lane on adjacent rows), lanes 28-31
# X57 rows Y58-65. WHY: every failed sm_top round saturates the VERTICAL
# channels (92-102 % V against <= 77 % H) with the banks stacked 12-22 deep in
# three or four columns and the lane-sliced write drive, read faces and the
# narrow units' funnels running along the stacks; spreading the stacks trades
# V traffic for H, where the headroom is. The paths are the back-annotated
# `ram_block1a0` nodes of the round-13 fit. Run with:
#   JOB=<job> SETUP_TCL=setup_floorplan.tcl EXTRA_FILES=sm_top_synth.sv ./submit_sm_top.sh
#
# setup_noobs.tcl -- the P48 flow with `sm_top_synth` as the synthesis top:
# `sm_top` with its observability-only outputs (the 2 x 1,024-b dispatch operand
# face, the dispatch bundle, the arbiter/redirect/head observables) left
# unconnected, so their ~3,900 virtual-pin logic cells leave the write-port
# neighbourhood. Everything else is setup.tcl verbatim (the GLOBAL_SIGNAL path
# re-rooted under `sm_top:u_sm|`). Run with:
#   JOB=<job> SETUP_TCL=setup_noobs.tcl EXTRA_FILES=sm_top_synth.sv ./submit_sm_top.sh
#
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
set_global_assignment -name TOP_LEVEL_ENTITY sm_top_synth
set_global_assignment -name SYSTEMVERILOG_FILE sm_top_synth.sv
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
    pn_cause
} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
# dp_bundle_q is a packed-struct port (dispatch_pkg::dispatch_bundle_t), and a
# bare-name VIRTUAL_PIN on a struct port is IGNORED by the assignment engine
# (its 128 bits come out as real output pins -- harmless on this package, but
# noise in the pin and STA reports), so it is absent from the list above; the
# wildcard form is what reaches the elaborated bits.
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
set_instance_assignment -name GLOBAL_SIGNAL ON -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|wb_arbiter:u_wb_arbiter|wb_stall_d"
set_location_assignment M10K_X40_Y50_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[0].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X40_Y51_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[0].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X40_Y52_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[1].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X40_Y53_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[1].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X40_Y54_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[2].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X40_Y55_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[2].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X40_Y56_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[3].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X40_Y57_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[3].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X52_Y50_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[4].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X52_Y51_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[4].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X52_Y52_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[5].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X52_Y53_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[5].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X52_Y54_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[6].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X52_Y55_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[6].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X52_Y56_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[7].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X52_Y57_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[7].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y50_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[8].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y51_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[8].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y52_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[9].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y53_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[9].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y54_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[10].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y55_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[10].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y56_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[11].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y57_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[11].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X72_Y50_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[12].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X72_Y51_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[12].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X72_Y52_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[13].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X72_Y53_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[13].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X72_Y54_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[14].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X72_Y55_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[14].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X72_Y56_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[15].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X72_Y57_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[15].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X87_Y50_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[16].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X87_Y51_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[16].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X87_Y52_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[17].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X87_Y53_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[17].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X87_Y54_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[18].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X87_Y55_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[18].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X87_Y56_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[19].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X87_Y57_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[19].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X94_Y50_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[20].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X94_Y51_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[20].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X94_Y52_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[21].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X94_Y53_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[21].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X94_Y54_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[22].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X94_Y55_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[22].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X94_Y56_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[23].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X94_Y57_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[23].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X103_Y50_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[24].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X103_Y51_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[24].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X103_Y52_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[25].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X103_Y53_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[25].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X103_Y54_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[26].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X103_Y55_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[26].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X103_Y56_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[27].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X103_Y57_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[27].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y58_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[28].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y59_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[28].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y60_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[29].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y61_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[29].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y62_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[30].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y63_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[30].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y64_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[31].u_bank_a|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
set_location_assignment M10K_X57_Y65_N0 -to "sm_top:u_sm|sm_outer_cluster:u_outer|issue_cluster:u_issue|gprf_file:u_gprf|prim_ram_sdp:g_lane[31].u_bank_b|altsyncram:mem_q_rtl_0|altsyncram_fv02:auto_generated|ram_block1a0"
project_close
