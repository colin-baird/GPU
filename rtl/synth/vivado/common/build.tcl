# build.tcl -- the non-project Vivado fit/STA flow for one RTL probe.
#
# Runs ON THE WORKER, with the job directory as the working directory, from
# common/flow.sh:
#   vivado -mode batch -source build.tcl -nojournal -log <rev>.vivado.log \
#          -tclargs <rev> <top> <part> <mode> <threads> [physopt]
#
# It is the analogue of a probe's Quartus setup.tcl PLUS the map/fit/sta chain:
# Vivado has no per-stage executables, so one Tcl script calls every stage
# in-process (synth -> opt -> place -> route) and emits the report set the
# harvest pulls. The stage split lives in the log, not in the process list.
#
# PATHS ARE ABSOLUTE THROUGHOUT. Vivado's Tcl does not expand `~`, and a
# relative output path is resolved against a working directory the tool is free
# to change; [pwd] at load time is the job dir and is absolute, so every read
# and every -file goes through $jd.
#
# MODE `ooc` IS THE PROBE DEFAULT and is the analogue of Quartus VIRTUAL_PIN:
# out-of-context synthesis inserts no I/O buffers, so a probe top's handful of
# ports cost no pins and impose no IOSTANDARD/PACKAGE_PIN obligation (the
# NSTD-1 / UCIO-1 DRC pair that a bitstream write would otherwise fail on).
# Port paths are left unconstrained by clocks.xdc and so stay out of WNS,
# exactly as a virtual pin does. Mode `top` is for a real design with a real
# XDC; nothing here writes a bitstream, which no fit/STA probe needs.

set rev  [lindex $argv 0]
set top  [lindex $argv 1]
set part [lindex $argv 2]
set mode [lindex $argv 3]
set thr  [lindex $argv 4]
# Optional sixth argument (launcher knob VV_PHYSOPT): 1 runs phys_opt_design
# after placement and again after routing. Off by default so a probe's
# numbers stay comparable with the rounds already harvested; the Fmax rounds
# turn it on. Cycle-neutral by construction -- it replicates, retimes across
# nothing, and re-places high-fanout drivers; the netlist's behaviour is the
# RTL's.
set physopt [expr {[llength $argv] > 5 ? [lindex $argv 5] : 0}]
set jd   [pwd]

# Thread cap chosen at launch by common/admit.sh from the worker's occupancy
# and free RAM (worker doc rule V1). Vivado's own multithreading is safe here
# -- there is no analogue of the quartus_map helper-process deadlock -- so
# unlike the Quartus flow, every stage runs at this value.
set_param general.maxThreads $thr

# The file list is the job dir's sources.f: basenames in compile order, since
# the sources are rsync'd flat. Package files must precede their users.
set files {}
set fh [open $jd/sources.f r]
foreach line [split [read $fh] "\n"] {
    set line [string trim $line]
    if {$line eq "" || [string index $line 0] eq "#"} { continue }
    lappend files $jd/$line
}
close $fh
read_verilog -sv $files

foreach x [glob -nocomplain $jd/*.xdc] { read_xdc $x }

set syn_mode [expr {$mode eq "ooc" ? "out_of_context" : "default"}]
# -flatten_hierarchy rebuilt is Vivado's default and is named here on purpose:
# it is what keeps the hierarchical utilization report (the analogue of the
# Quartus fit report's per-entity table) populated.
synth_design -top $top -part $part -mode $syn_mode -flatten_hierarchy rebuilt

opt_design
place_design
if {$physopt} { phys_opt_design }
route_design
if {$physopt} { phys_opt_design }
# The routed checkpoint, so a later session can open the design and query
# paths the fixed report set does not carry (a family below the worst 100,
# a fan-out census, a placement query) without re-running the flow. Not
# harvested -- it stays on the worker beside the reports.
write_checkpoint -force $jd/$rev.routed.dcp

report_utilization                       -file $jd/$rev.util.rpt
report_utilization -hierarchical -hierarchical_depth 6 \
                                         -file $jd/$rev.util_hier.rpt
report_route_status                      -file $jd/$rev.route.rpt
report_timing_summary -delay_type min_max -max_paths 10 \
                                         -file $jd/$rev.timing.rpt

# The path reports, the analogue of the Quartus flow's report_paths.tcl pass.
# ONE SET, NOT ONE PER CORNER: Vivado's timing engine analyses the slow and
# fast process corners together off the speed file, so `report_timing_summary`
# above already spans both and there is no -40 C / 100 C sweep to run. What
# these two add is WHERE: the top 100 setup paths node by node, and one worst
# path per endpoint for the family census.
report_timing -setup -max_paths 300  -path_type full_clock_expanded \
                                         -file $jd/$rev.paths_full.rpt
report_timing -setup -max_paths 5000 -nworst 1 -path_type summary \
                                         -file $jd/$rev.paths_pairs.rpt

# Machine-readable headline numbers taken from the timing engine directly
# rather than scraped back out of a report: slack is the one number a gate
# turns on, and a report-format change must not be able to move it silently.
# The resource counts have no such Tcl-property form and are parsed from
# util.rpt by common/parse_vivado.py.
set fh [open $jd/$rev.metrics.txt w]
puts $fh "rev=$rev"
puts $fh "top=$top"
puts $fh "part=$part"
puts $fh "mode=$mode"
puts $fh "threads=$thr"
puts $fh "vivado_version=[version -short]"
foreach {key type} {worst_setup_slack_ns max worst_hold_slack_ns min} {
    set p [get_timing_paths -delay_type $type -max_paths 1 -nworst 1 -quiet]
    if {[llength $p]} { puts $fh "$key=[get_property SLACK $p]" }
}
set clks [get_clocks -quiet]
if {[llength $clks]} {
    puts $fh "clock=[get_property NAME [lindex $clks 0]]"
    puts $fh "clock_period_ns=[get_property PERIOD [lindex $clks 0]]"
}
close $fh
