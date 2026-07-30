# Quartus project setup for the pe_pack DSP-packing bisection probe.
# Usage: quartus_sh -t setup.tcl <N_MULT> <MUX_B> <ADD_OUT>
# Revision: pe_pack_n<N>m<MUX_B>a<ADD_OUT>.
set n [lindex $quartus(args) 0]
set muxb [lindex $quartus(args) 1]
set addout [lindex $quartus(args) 2]
if {$n eq "" || $muxb eq "" || $addout eq ""} {
    puts "ERROR: usage quartus_sh -t setup.tcl <N_MULT> <MUX_B> <ADD_OUT>"
    exit 1
}
set rev pe_pack_n${n}m${muxb}a${addout}
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# MANDATORY on this worker: parallel compile's --ipc_mode helpers deadlock under
# Rosetta (quartus_map hangs). See resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_pe_pack
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult8_s.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_pe_pack.sv
set_global_assignment -name SDC_FILE clocks.sdc
set_parameter -name N_MULT $n
set_parameter -name MUX_B $muxb
set_parameter -name ADD_OUT $addout
set_instance_assignment -name VIRTUAL_PIN ON -to din
set_instance_assignment -name VIRTUAL_PIN ON -to dout
project_close
