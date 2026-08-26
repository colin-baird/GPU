# Quartus project setup for the prim_ram_sdp M10K fit probes.
# Usage (on the worker, inside the job dir):
#   quartus_sh -t setup.tcl          -> 256x32, OUTPUT_REG 1, rev ram_sdp
#   quartus_sh -t setup.tcl smem     -> 512x32, OUTPUT_REG 0, rev ram_sdp_smem
# The default configuration is the per-instance unit fpga_resource_budget.md
# multiplies; the smem variant is the scratchpad bank shape, which the block can
# only serve by depth-cascading a pair (assertions in expected_smem.json).
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_ram_sdp.f until the generator lands.
set variant [lindex $quartus(args) 0]
if {$variant eq ""} {
    set rev ram_sdp
    set ram_depth 256
    set ram_out_reg 1
} elseif {$variant eq "smem"} {
    set rev ram_sdp_smem
    set ram_depth 512
    set ram_out_reg 0
} else {
    puts "ERROR: unknown variant '$variant' (expected none or 'smem')"
    exit 1
}
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_ram_sdp
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_ram_sdp.sv
set_global_assignment -name SDC_FILE clocks.sdc
set_parameter -name DEPTH $ram_depth
set_parameter -name OUTPUT_REG $ram_out_reg
# All data/control ports virtual; clk stays a real pin for the clock network.
set_instance_assignment -name VIRTUAL_PIN ON -to din
set_instance_assignment -name VIRTUAL_PIN ON -to dout
project_close
