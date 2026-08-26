# Quartus project setup for the prim_mult8_s DSP-packing probe.
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl <N_MULT>
# Revision name: mult_pack_n<N_MULT>. Sources are rsync'd flat into the job
# dir (file set hand-synced to rtl/synth_probe_mult_pack.f until the
# generator lands).
set n [lindex $quartus(args) 0]
if {$n eq ""} {
    puts "ERROR: pass N_MULT (e.g. quartus_sh -t setup.tcl 3), optional 2nd arg = MAX_BALANCING_DSP_BLOCKS cap"
    exit 1
}
set cap [lindex $quartus(args) 1]
set rev mult_pack_n$n
if {$cap ne ""} {
    set rev mult_pack_n${n}c${cap}
}
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_mult_pack
set_global_assignment -name SYSTEMVERILOG_FILE prim_mult8_s.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_mult_pack.sv
set_global_assignment -name SDC_FILE clocks.sdc
set_parameter -name N_MULT $n
# Optional synthesis-stage DSP cap: forces the balancer to pack tighter
# (3x 9x9 per block) instead of the lazy 2-per-block pairing.
if {$cap ne ""} {
    set_global_assignment -name MAX_BALANCING_DSP_BLOCKS $cap
}
set_instance_assignment -name VIRTUAL_PIN ON -to din
set_instance_assignment -name VIRTUAL_PIN ON -to dout
project_close
