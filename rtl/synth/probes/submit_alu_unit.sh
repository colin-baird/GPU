#!/usr/bin/env bash
# Submit the P35 ALU-unit fit probe (synth_probe_alu_unit) to the Quartus
# worker. THE QUESTION: does the 32-lane 1-cycle integer datapath + the
# combinational branch/jump/JOIN resolve cones close 150 MHz standalone at
# 0 M10K / 0 MLAB / 0 DSP — and what does the lane datapath actually cost in
# ALM? (If red: schedule-free cuts first; the user-authorized fallback is a
# pipeline rank, offset 3 -> 4, full pipelining preserved — a registered
# divergence, never a silent landing.)
# Round history: round 1 pending.
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-alu-unit/run.log'
# Job dir: quartus-vm:~/builds/rtl-alu-unit/. Source set hand-synced to
# rtl/synth_probe_alu_unit.f. Harvest with:
#   ./harvest.sh rtl-alu-unit alu_unit alu_unit/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
# ALU_JOB=<job> overrides the job dir (round variants fit beside the baseline
# in distinct dirs; the rev name and expected.json are unchanged).
JOB=${ALU_JOB:-rtl-alu-unit}
REV=alu_unit
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/alu_unit.sv" \
         "${RTL_DIR}/synth/probes/alu_unit/synth_probe_alu_unit.sv" \
         "${RTL_DIR}/synth/probes/alu_unit/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
