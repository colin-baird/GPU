# report_paths.tcl -- detailed setup-path reports for hot-spot analysis.
# Usage (on the worker, after quartus_sta <rev>): quartus_sta -t report_paths.tcl <rev>
# Emits two text reports into the job dir:
#   <rev>.paths_full.rpt    top 100 worst setup paths, full node-by-node detail
#   <rev>.paths_pairs.rpt   worst path per register pair, 5000 pairs, one-line
#                           summaries (for histogramming endpoints/startpoints)
# Both are analyzed at the slow 1100mV -40C corner (the worst setup corner in
# every harvested run on this I7-grade device).
set rev [lindex $quartus(args) 0]
project_open $rev
create_timing_netlist
read_sdc
update_timing_netlist
set_operating_conditions -model slow -temperature -40 -voltage 1100
update_timing_netlist
report_timing -setup -npaths 100 -detail full_path -file "${rev}.paths_full.rpt"
report_timing -setup -npaths 5000 -pairs_only -detail summary -file "${rev}.paths_pairs.rpt"
delete_timing_netlist
project_close
