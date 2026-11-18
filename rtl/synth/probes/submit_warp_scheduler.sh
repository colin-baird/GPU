#!/usr/bin/env bash
# Submit the P43 issue-PAIR fit probe (synth_probe_warp_scheduler:
# `warp_scheduler` + `scoreboard`, wired as the composed machine wires them)
# to the Quartus worker. THE QUESTION: does the §4.3 issue stage cost nothing
# but fabric and close 150 MHz standalone — is the pair's storage EXACTLY
# 0 M10K / 0 MLAB / 0 DSP (it instantiates no rtl/prim/ wrapper, so a single
# block or LUTRAM is a rule-2 inference, not a fit surprise), and does the
# widest non-datapath cone in the tree — eight warps' full gate conjunction,
# the round-robin first-eligible encode and the 128-bit bundle mux, all in the
# one cycle the §4.7 offset set is anchored to — make the leaf gate? (Watch
# classes W1-W5 and the ordered remedies are pre-registered in expected.json;
# every remedy above the line is SCHEDULE-FREE. The one below it — C3, a
# decide/act split of the scan — moves every §4.7 anchor and is a USER
# DECISION, never a silent landing.)
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-warp-scheduler/run.log'
# Job dir: quartus-vm:~/builds/rtl-warp-scheduler/ (or $P43_JOB). Source set hand-synced to
# rtl/synth_probe_warp_scheduler.f. Harvest with:
#   ./harvest.sh rtl-warp-scheduler warp_scheduler warp_scheduler/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
# P43_JOB overrides the job dir for a VARIANT fit of the same probe (a
# candidate shape fit beside the standing tree's baseline, so the two run in
# distinct job dirs and harvest into distinct results/ dirs):
#   P43_JOB=rtl-warp-scheduler-r10 ./submit_warp_scheduler.sh
# SETUP_TCL picks a variant project setup from warp_scheduler/ (the raised-
# effort and clustering datapoints); it is staged into the job dir under the
# flow's fixed name `setup.tcl` whatever its local name is:
#   P43_JOB=rtl-warp-scheduler-r18e SETUP_TCL=setup_effort.tcl ./submit_warp_scheduler.sh
JOB=${P43_JOB:-rtl-warp-scheduler}
SETUP_TCL=${SETUP_TCL:-setup.tcl}
REV=warp_scheduler
TIMEOUT=${1:-7200}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/issue_pkg.sv" \
         "${RTL_DIR}/common/prio_lowest_oh.sv" \
         "${RTL_DIR}/common/rr_ptr.sv" \
         "${RTL_DIR}/core/warp_scheduler.sv" \
         "${RTL_DIR}/core/scoreboard.sv" \
         "${RTL_DIR}/synth/probes/warp_scheduler/synth_probe_warp_scheduler.sv" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
rsync -a "${RTL_DIR}/synth/probes/warp_scheduler/${SETUP_TCL}" quartus-vm:builds/${JOB}/setup.tcl
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
