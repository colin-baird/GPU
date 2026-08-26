# report_paths_c7.tcl -- the sm_top probe's variant of common/report_paths.tcl
# for the LARGEST-CYCLONE-V device this probe fits (5CEBA9F31C7). A C-grade
# device models the slow 1100 mV corner at 85 C and 0 C; the shared script's
# I7 corners (100 C / -40 C) are rejected by set_operating_conditions outright,
# so this copy reports the same pair of report classes at the C7 corners. The
# corner-in-the-filename discipline and both-corners rationale are the shared
# script's, which remains canonical for every probe on the project target.
# Usage (on the worker, after quartus_sta <rev>): quartus_sta -t report_paths.tcl <rev>
# Emits FOUR text reports into the job dir, one pair per SLOW CORNER:
#   <rev>.paths_full_m40c.rpt    top 100 worst setup paths at slow 1100 mV -40 C,
#   <rev>.paths_full_100c.rpt    full node-by-node detail
#   <rev>.paths_pairs_m40c.rpt   worst path per register pair, 5000 pairs,
#   <rev>.paths_pairs_100c.rpt   one-line summaries (for histogramming endpoints
#                                and startpoints)
#
# BOTH SLOW CORNERS ARE REPORTED BECAUSE NEITHER IS ALWAYS THE WORST. This
# script previously reported -40 C alone, on the premise that the cold corner
# binds on this I7-grade device. That premise is refuted: the P22 and P26 snipe
# rounds both bound at slow 1100 mV **100 C**, so a -40 C-only report can put
# the analysis on a family that is not the one failing. The summary STA
# (`<rev>.sta.summary`, which `parse_fit.py` reads for `worst_setup_slack_ns`)
# is already multi-corner and remains the authority on WHICH corner binds; these
# reports say WHERE, at each corner, and the file name carries the corner so the
# two can never be confused again.
set rev [lindex $quartus(args) 0]
project_open $rev
create_timing_netlist
read_sdc
update_timing_netlist
foreach {temp tag} {0 0c 85 85c} {
    set_operating_conditions -model slow -temperature $temp -voltage 1100
    update_timing_netlist
    report_timing -setup -npaths 100 -detail full_path \
        -file "${rev}.paths_full_${tag}.rpt"
    report_timing -setup -npaths 5000 -pairs_only -detail summary \
        -file "${rev}.paths_pairs_${tag}.rpt"
    # The registered writeback stall's own paths, which the worst-N reports
    # need not contain: the equation cone INTO the replica bank (the launch
    # is a client face or a replica, the latch a bank flop) and the fan-out
    # OUT of the bank to every frozen consumer. Written as full paths so a
    # global-network insertion, a kept select level or a long fabric route
    # can be read off the segment list without the fit database.
    set stall_bank [get_keepers {*wb_arbiter:u_wb_arbiter|wb_stall_bank_q*}]
    report_timing -setup -npaths 20 -detail full_path -to $stall_bank \
        -file "${rev}.paths_stall_in_${tag}.rpt"
    report_timing -setup -npaths 40 -detail full_path -from $stall_bank \
        -file "${rev}.paths_stall_out_${tag}.rpt"
}
delete_timing_netlist
project_close
