#!/usr/bin/env bash
# Submit the P33 writeback-arbiter fit probe (synth_probe_wb_arbiter) to the
# Quartus worker. THE QUESTION: what does the sec 4.7 six-source x 1,024-bit
# two-level one-hot winner mux actually cost in ALMs, and does it still close
# 150 MHz standalone now that the write-port path carries the level-1/level-2
# split (a routing lever: three arms, not six, reach the bank columns)? Resources are design rules (0 M10K / 0 MLAB / 0 DSP). Remedies
# if the mux cone is red are pre-sketched in expected.json and are
# schedule-free only — a mux RANK moves the sec 4.7 offset table and is a
# user decision. Round history: round 1 pending.
# Asynchrony is LOCAL: run as a background task; poll with ./worker_status.sh
# or: ssh quartus-vm 'tail -2 builds/rtl-wb-arbiter/run.log'
# Job dir: quartus-vm:~/builds/rtl-wb-arbiter/. Source set hand-synced to
# rtl/synth_probe_wb_arbiter.f. Harvest with:
#   ./harvest.sh rtl-wb-arbiter wb_arbiter wb_arbiter/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
# WB_JOB=<job> overrides the job dir (round variants fit beside the baseline
# in distinct dirs; the rev name and expected.json are unchanged).
JOB=${WB_JOB:-rtl-wb-arbiter}
REV=wb_arbiter
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/wb_arbiter.sv" \
         "${RTL_DIR}/synth/probes/wb_arbiter/synth_probe_wb_arbiter.sv" \
         "${RTL_DIR}/synth/probes/wb_arbiter/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
