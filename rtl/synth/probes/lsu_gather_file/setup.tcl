# Quartus project setup for the per-warp LOAD GATHER BUFFER FILE fit probe
# (P26 — `lsu_gather_file` at the shipped shape: 8 buffers of 32 lanes x 32
# bits, values in one `prim_ram_sdp_be` of 8 x 1,024 at OUTPUT_REG 1 with 128
# byte enables, control state in fabric flops).
# Usage (on the worker, inside the job dir): quartus_sh -t setup.tcl
# Sources are rsync'd flat into the job dir; the file set is hand-synced to
# rtl/lsu_gather_file.f (packages first, then prim -> core) until the generator
# lands.
set rev lsu_gather_file
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY synth_probe_lsu_gather_file
# prim_ram_sdp_be carries two implementations of one contract (see its MAPPING
# RATIONALE): a behavioral model for Verilator/yosys and an explicit altsyncram
# with byteena_a for Quartus. This macro selects the altsyncram branch
# explicitly, so the mapping does not depend on Quartus's own
# ALTERA_RESERVED_QIS being defined for SystemVerilog inputs. If the model
# branch were taken here the map report would show 128 separate 8x8 DUAL_PORT
# altsyncrams (Info 276029 per byte lane) and m10k would read 128 instead of
# 32 -- the signature of the refuted inference route, at this width.
set_global_assignment -name VERILOG_MACRO "PRIM_RAM_SDP_BE_ALTSYNCRAM=1"
# Standard effort, no routability override. The only wide structure is the
# 1,024-bit read group out of 32 width-sliced blocks, which is a block-internal
# path to a block-internal output register; there is no permutation network
# here, so the P11/P18 effort escalation would only obscure the measurement.
set_global_assignment -name FITTER_EFFORT "STANDARD FIT"
set_global_assignment -name SYSTEMVERILOG_FILE lsu_pkg.sv
set_global_assignment -name SYSTEMVERILOG_FILE prim_ram_sdp_be.sv
set_global_assignment -name SYSTEMVERILOG_FILE prio_lowest_oh.sv
set_global_assignment -name SYSTEMVERILOG_FILE lsu_gather_file.sv
set_global_assignment -name SYSTEMVERILOG_FILE synth_probe_lsu_gather_file.sv
set_global_assignment -name SDC_FILE clocks.sdc
# All data/control ports virtual; clk stays a real pin for the clock network.
foreach p {rst_n din dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
