#!/usr/bin/env bash
# Submit the ALU-unit probe (`synth_probe_alu_unit`) to the VIVADO flow on the
# worker VM. Usage: submit_alu_unit.sh [timeout-secs]   (default 7200)
#
# THIS IS THE FLOW'S REFERENCE JOB, and the unit was chosen for what it does
# NOT contain: no `rtl/prim/` wrapper, no inferred RAM, no multiply -- the
# Quartus gate for it is 0 M10K / 0 MLAB / 0 DSP, pure logic and flops. So it
# exercises the whole Vivado path (source reading, out-of-context synthesis,
# place, route, the report set, the assertion) WITHOUT depending on any of the
# device-primitive mapping work that a Xilinx port still owes. A unit with a
# `prim_ram_sdp` in it would be measuring the absent port, not the flow.
#
# THE PROBE TOP AND ITS RTL ARE SHARED WITH THE QUARTUS PROBE, deliberately
# unforked: `synth/probes/alu_unit/synth_probe_alu_unit.sv` is read by both
# flows. The harness idiom it implements (parallel input re-rank, direct output
# capture rank, shift-chain stimulus) is a physical-measurement idiom, not a
# Quartus one, and a forked copy would drift.
#
# WHAT THE NUMBERS MEAN. The 150 MHz clock is the DE-10 Nano target and this
# part will meet it easily -- a green slack here is not a project gate and does
# not close anything (rtl/CLAUDE.md: Quartus on the A6 is the physical
# authority). What this job answers is portability and mapping: does the RTL
# read, synthesize and route under Vivado at all, what does the lane datapath
# cost in CLB LUTs and registers, and does anything land in a BRAM or a DSP
# that has no business being there -- the same behind-the-back-inference
# question the Quartus probe asks, asked of a second toolchain.
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-alu-unit/run.log'
# Job dir: quartus-vm:~/builds/vv-alu-unit/. Harvest with:
#   ./harvest.sh vv-alu-unit alu_unit alu_unit/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${ALU_JOB:-vv-alu-unit}
REV=alu_unit
TOP=synth_probe_alu_unit
TIMEOUT=${1:-7200}

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# Compile order is the staging order: the package first.
vv_stage "${JOB}" \
    "${RTL_DIR}/core/dispatch_pkg.sv" \
    "${RTL_DIR}/core/alu_unit.sv" \
    "${RTL_DIR}/synth/probes/alu_unit/synth_probe_alu_unit.sv"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
