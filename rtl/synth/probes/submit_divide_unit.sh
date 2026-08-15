#!/usr/bin/env bash
# Submit the P39 divide-unit fit probe (synth_probe_divide_unit) to the
# Quartus worker. THE QUESTION: what does the NARROW time-multiplexed
# datapath cost in fabric — 4 restoring-divider lanes serving 8 sequential
# lane-groups, ~2 Kb of operand capture, the 1,064-bit drain rank — against
# the wide shape's measured 8,713 ALM; does the storage stay pure flops
# (0 M10K / 0 MLAB / 0 DSP — the single completion slot instantiates no
# wrapper); and does the deepest cone (INIT's registered-pointer 8:1 select
# -> sign/magnitude negate -> per-bit msb reductions -> cursor_q) close
# 150 MHz standalone? (Schedule-free remedies pre-named in expected.json; a
# red that survives them is a schedule question — user authorization
# required, never a silent landing.)
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-divide-unit/run.log'
# Job dir: quartus-vm:~/builds/rtl-divide-unit/. Source set hand-synced to
# rtl/synth_probe_divide_unit.f. Harvest with:
#   ./harvest.sh rtl-divide-unit divide_unit divide_unit/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-divide-unit
REV=divide_unit
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/divide_unit.sv" \
         "${RTL_DIR}/synth/probes/divide_unit/synth_probe_divide_unit.sv" \
         "${RTL_DIR}/synth/probes/divide_unit/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
