#!/usr/bin/env bash
# Submit the P46 FRONT-END fit probe (synth_probe_frontend_cluster:
# fetch_unit + instr_mem + decode_cluster, wires only) to the Quartus worker.
# THE QUESTION, in three parts: (a) STORAGE as an exact RULE — m10k == 8,
# mlab == 0, dsp == 0 — where the eight blocks are the instruction image ALONE
# (2048 x 32 = 65,536 bits at the M10K's 256-deep x32 simple-dual-port mode =
# 8 x 8,192, 100% filled, the prim_ram_sdp pinned shape), so fewer than eight
# means the image did not map and more than eight means something else
# inferred memory behind the design's back — the PC file, the buffers and the
# pending slot are all fabric by construction — either way a rule-2 violation
# and a RED gate; (b) TIMING as a HARD gate — worst_setup_slack_ns >= 0 at
# 150 MHz on the leaf-unit policy — where the honest prediction is NOT
# positive, because the decode half inside this DUT is the shape parked at
# -0.616 with its violating family unchanged, so the question this probe
# actually decides is comparative: among the paths the composition ADDS, is
# the next-PC bypass (imem rdata_q -> predecode -> +imm -> address mux -> RAM
# address setup) the lead family, and does it displace the inherited decode
# chain as the worst; (c) the FABRIC PRICE of the composed front end, read PER
# ENTITY so the fetch half and the decode half separate. Predictions, the
# flop-count arithmetic and the watch list with a remedy named for every entry
# are pre-registered in expected.json BEFORE the run so the harvest can
# falsify them.
# Round history: round 1 pending.
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-frontend-cluster/run.log'
# Poll AND harvest from within a SINGLE ssh session (the worker's observed
# session-consistency anomaly: a second session can report a flow complete
# while the fit is still writing db/, and harvesting on that reading destroys
# the run).
# Job dir: quartus-vm:~/builds/rtl-frontend-cluster/. Source set hand-synced
# to rtl/synth_probe_frontend_cluster.f. Harvest with:
#   ./harvest.sh rtl-frontend-cluster frontend_cluster frontend_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-frontend-cluster
REV=frontend_cluster
TIMEOUT=${1:-5400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/issue_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/prio_lowest_oh.sv" \
         "${RTL_DIR}/core/fetch_unit.sv" \
         "${RTL_DIR}/core/instr_mem.sv" \
         "${RTL_DIR}/core/decode_unit.sv" \
         "${RTL_DIR}/core/instr_buffer.sv" \
         "${RTL_DIR}/core/decode_cluster.sv" \
         "${RTL_DIR}/core/frontend_cluster.sv" \
         "${RTL_DIR}/synth/probes/frontend_cluster/synth_probe_frontend_cluster.sv" \
         "${RTL_DIR}/synth/probes/frontend_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
