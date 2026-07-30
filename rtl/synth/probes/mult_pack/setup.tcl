# Quartus project setup for the prim_mult8_s DSP-packing probe.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl <N_MULT>
# Revision name: mult_pack_n<N_MULT>. Sources are rsync'd flat into the job
# dir (file set hand-synced to rtl/synth_probe_mult_pack.f until the
# generator lands).
set n [lindex $quartus(args) 0]
if {$n eq ""} {
    puts "ERROR: pass N_MULT (e.g. quartus_sh -t setup.tcl 3)"
    exit 1
}
set rev mult_pack_n$n
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_mult_pack
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult8_s.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_mult_pack.sv
set_global_assignment -name SDC_FILE clocks.sdc
set_parameter -name N_MULT $n
set_instance_assignment -name VIRTUAL_PIN ON -to din
set_instance_assignment -name VIRTUAL_PIN ON -to dout
project_close
