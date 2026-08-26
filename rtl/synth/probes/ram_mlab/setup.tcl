# Quartus project setup for the prim_ram_mlab LUTRAM fit probe.
# Usage (on the worker, inside the job dir):
#   quartus_sh -t setup.tcl          -> 640x4, rev ram_mlab
# The shape is the wide-shallow one the wrapper exists for: 640 bits is
# exactly 32 x 20, so ceil(WIDTH/20) = 32 MLABs is an equality and any other
# number is a mapping failure with its own signature (see the probe's header
# and expected.json).
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_ram_mlab.f until the generator lands.
set rev ram_mlab
set ram_width 640
set ram_depth 4
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_ram_mlab
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_ram_mlab.sv
set_global_assignment -name SDC_FILE clocks.sdc
# The stimulus shift register is 640 stages of one bit -- the exact shape
# Quartus's shift-register recognition pulls into memory (altshift_taps). That
# would put PROBE SCAFFOLDING into the resource being asserted on and turn a
# harness artifact into the finding (the P9 lesson). Recognition is therefore
# off for this project; it affects nothing in the DUT, which holds no shift
# register.
set_global_assignment -name AUTO_SHIFT_REGISTER_RECOGNITION OFF
# Deliberately NOT set: ALLOW_ANY_RAM_SIZE_FOR_RECOGNITION. A 4-deep array is
# below Quartus's default RAM-inference size threshold, and whether the
# wrapper's `ramstyle` attribute overrides that on its own IS the question this
# probe asks. Setting the global override here would answer a different
# question than the one a consumer project will pose.
set_parameter -name WIDTH $ram_width
set_parameter -name DEPTH $ram_depth
# All data ports virtual; clk stays a real pin for the clock network.
set_instance_assignment -name VIRTUAL_PIN ON -to din
set_instance_assignment -name VIRTUAL_PIN ON -to dout
project_close
