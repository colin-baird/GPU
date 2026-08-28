#!/usr/bin/env bash
# Submit the P36 multiply-unit fit probe (synth_probe_multiply_unit) to the
# Quartus worker. THE QUESTION: what does a signed 33x33 lane actually cost
# in Cyclone V variable-precision DSP blocks (expect 2/lane, 8 total for 4
# lanes), does the group-drain datapath hold 0 M10K / 0 MLAB, and does the
# unit close 150 MHz standalone with the wrapper registers absorbed into
# the DSP banks? (If red on the DSP-internal path: a third wrapper pipeline
# stage is a registered divergence, offset 12 -> 13 — user authorization
# required, never a silent landing.)
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-multiply-unit/run.log'
# Job dir: quartus-vm:~/builds/rtl-multiply-unit/. Source set hand-synced to
# rtl/synth_probe_multiply_unit.f. Harvest with:
#   ./harvest.sh rtl-multiply-unit multiply_unit multiply_unit/expected.json
set -euo pipefail
# RTL_DIR and JOB may be overridden from the environment so a second tree
# (a worktree at another commit — the same-tree A/B baseline the area
# playbook requires) fits IN PARALLEL in its own job directory.
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${JOB:-rtl-multiply-unit}
REV=multiply_unit
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/prim/prim_mult33_s_p3.sv" \
         "${RTL_DIR}/core/multiply_unit.sv" \
         "${RTL_DIR}/synth/probes/multiply_unit/synth_probe_multiply_unit.sv" \
         "${RTL_DIR}/synth/probes/multiply_unit/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
