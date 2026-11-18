#!/usr/bin/env bash
# Submit the P44 COMPOSED ISSUE-LOOP fit probe (synth_probe_issue_cluster:
# warp_scheduler + scoreboard + the spine (opcol + gprf_file + wb_arbiter) +
# alu_unit + divide_unit, wires only) to the Quartus worker. THE QUESTION:
# what does the first CLOSED LOOP in the tree cost — issue, collect, execute,
# arbitrate, write back, clear, and scan again — with resources as the HARD
# gate (m10k == 64 EXACTLY, the GPRF's own and nothing else's; mlab == 0;
# dsp == 0) and TIMING INFORMATIONAL at cluster scale per the ratified plan
# decision (the P23/P27/P34 precedent — 150 MHz at this scale re-opens at
# full-SM floorplanning). The composition-only cones this probe exists to
# NAME rather than gate are pre-registered in expected.json: the arbiter's
# wb_stall_q replica bank reaching the scheduler's whole freeze, the ALU's
# bs_clear closing the branch shadow, and the cmt_* clear feeding the next
# cycle's scan.
# Asynchrony is LOCAL: run as a background task; poll with ./worker_status.sh
# or: ssh quartus-vm 'tail -2 builds/rtl-issue-cluster/run.log'
# Job dir: quartus-vm:~/builds/rtl-issue-cluster/. Source set hand-synced to
# rtl/synth_probe_issue_cluster.f. Harvest with:
#   ./harvest.sh rtl-issue-cluster issue_cluster issue_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-issue-cluster
REV=issue_cluster
TIMEOUT=${1:-10800}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/issue_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/prio_lowest_oh.sv" \
         "${RTL_DIR}/common/rr_ptr.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/core/gprf_file.sv" \
         "${RTL_DIR}/core/opcol.sv" \
         "${RTL_DIR}/core/wb_arbiter.sv" \
         "${RTL_DIR}/core/scoreboard.sv" \
         "${RTL_DIR}/core/warp_scheduler.sv" \
         "${RTL_DIR}/core/alu_unit.sv" \
         "${RTL_DIR}/core/divide_unit.sv" \
         "${RTL_DIR}/core/issue_cluster.sv" \
         "${RTL_DIR}/synth/probes/issue_cluster/synth_probe_issue_cluster.sv" \
         "${RTL_DIR}/synth/probes/issue_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
