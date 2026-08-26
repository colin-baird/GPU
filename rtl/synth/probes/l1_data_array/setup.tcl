# Quartus project setup for the l1_data_array fit probe (P18 — the L1 data
# cache array and its shared beat-serialized lane<->line port at BEAT_LANES = 8,
# 256 lines of 128 bytes as 32 byte-enabled banks).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/synth_probe_l1_data_array.f (packages first) until the generator lands.
set rev l1_data_array
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_l1_data_array
# prim_ram_sdp_be carries two implementations of one contract (see its MAPPING
# RATIONALE): a behavioral model for Verilator/yosys and an explicit altsyncram
# with byteena_a for Quartus. This macro selects the altsyncram branch
# explicitly, so the mapping does not depend on Quartus's own
# ALTERA_RESERVED_QIS being defined for SystemVerilog inputs. If the model
# branch were taken here the map report would show FOUR 256x8 DUAL_PORT
# altsyncrams per bank (Info 276029 per byte lane) and m10k would read 128
# instead of 32 -- the signature of the refuted inference route, at 32x scale.
set_global_assignment -name VERILOG_MACRO "PRIM_RAM_SDP_BE_ALTSYNCRAM=1"
# The store compose is the P11 failure class (a byte-granular select over a
# 128-byte line), so routing is the expected failure mode here as it was for the
# fabric-only form: full fitter effort with aggressive routability optimization,
# matching the scratchpad probes.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name FITTER_AGGRESSIVE_ROUTABILITY_OPTIMIZATION ALWAYS
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_mlab.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp_be.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_bank_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE l1_data_array.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_l1_data_array.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
