# Quartus project setup for the smem_unit scratchpad fit probes (P14a/P14b —
# the 16-bank phased scratchpad; the retired 32-bank campaign's reports live
# under results/rtl-smem-p13*).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl <a|b>
#   a: ENG_WRITE_CLIENT = 0 (dedicated engine write ports), rev smem_n16a
#   b: ENG_WRITE_CLIENT = 1 (engine as a write-network client), rev smem_n16b
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_smem.f (packages first) until the generator lands.
set variant [lindex $quartus(args) 0]
if {$variant eq "a"} {
    set eng_client 0
} elseif {$variant eq "b"} {
    set eng_client 1
} else {
    puts "ERROR: pass the probe variant (quartus_sh -t setup.tcl a|b)"
    exit 1
}
set rev smem_n16$variant
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_smem
# Routing, not placement, is this unit's known failure mode (peak regional
# interconnect is the number the probe register watches), so the fit runs at
# full fitter effort with aggressive routability optimization — the same
# remedy the composed-cluster probe needs, for the same reason.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION ALWAYS
set_global_assignment -name SYSTEMVERILOG_FILE smem_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE fifo_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE butterfly_net.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_bank_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_route_detect.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_serial_drain.sv
set_global_assignment -name SYSTEMVERILOG_FILE smem_unit.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_smem.sv
set_global_assignment -name SDC_FILE clocks.sdc
set_parameter -name ENG_WRITE_CLIENT $eng_client
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
