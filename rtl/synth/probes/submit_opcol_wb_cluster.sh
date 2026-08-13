#!/usr/bin/env bash
# Submit the P34 composed issue->writeback spine fit probe
# (synth_probe_opcol_wb_cluster) to the Quartus worker. THE QUESTION: the
# spine's whole resource cost as exact member sums (64 M10K / 0 MLAB /
# 0 DSP), and 150 MHz as a HARD gate with the winner mux driving the real
# GPRF write port and the stall wire reaching its real consumer — the
# composed-informational posture is NOT claimed for this three-unit node.
# Round history: round 1 pending.
# Asynchrony is LOCAL: run as a background task; poll with ./worker_status.sh
# or: ssh quartus-vm 'tail -2 builds/rtl-opcol-wb-cluster/run.log'
# Job dir: quartus-vm:~/builds/rtl-opcol-wb-cluster/. Source set hand-synced
# to rtl/synth_probe_opcol_wb_cluster.f. Harvest with:
#   ./harvest.sh rtl-opcol-wb-cluster opcol_wb_cluster opcol_wb_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-opcol-wb-cluster
REV=opcol_wb_cluster
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/core/gprf_file.sv" \
         "${RTL_DIR}/core/opcol.sv" \
         "${RTL_DIR}/core/wb_arbiter.sv" \
         "${RTL_DIR}/core/opcol_wb_cluster.sv" \
         "${RTL_DIR}/synth/probes/opcol_wb_cluster/synth_probe_opcol_wb_cluster.sv" \
         "${RTL_DIR}/synth/probes/opcol_wb_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
