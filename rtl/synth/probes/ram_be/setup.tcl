# Quartus project setup for the prim_ram_sdp_be M10K byte-enable fit probe.
# Usage (on the worker, inside the job dir):
#   quartus_sh -t setup.tcl          -> 256x32, OUTPUT_REG 1, rev ram_be
# This is P5's default shape with per-byte write enables added, so the two fits
# subtract: any block-count or slack difference is the price of the byte
# enables (assertions in expected.json).
# The wrapper carries two implementations of one contract (see its MAPPING
# RATIONALE): a behavioral model for Verilator/yosys and an explicit altsyncram
# with byteena_a for Quartus. VERILOG_MACRO below selects the altsyncram branch
# explicitly, so the mapping does not depend on Quartus's own
# ALTERA_RESERVED_QIS being defined for SystemVerilog inputs. If the model
# branch were ever taken here, the map report would show FOUR 256x8 DUAL_PORT
# altsyncrams (Info 276029 per byte lane) and m10k == 1 would fail -- the exact
# signature of the refuted inference route.
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_ram_sdp_be.f until the generator lands.
set rev ram_be
set ram_depth 256
set ram_out_reg 1
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_ram_sdp_be
set_global_assignment -name VERILOG_MACRO "PRIM_RAM_SDP_BE_ALTSYNCRAM=1"
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp_be.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_ram_sdp_be.sv
set_global_assignment -name SDC_FILE clocks.sdc
set_parameter -name DEPTH $ram_depth
set_parameter -name OUTPUT_REG $ram_out_reg
# All data/control ports virtual; clk stays a real pin for the clock network.
set_instance_assignment -name VIRTUAL_PIN ON -to din
set_instance_assignment -name VIRTUAL_PIN ON -to dout
project_close
