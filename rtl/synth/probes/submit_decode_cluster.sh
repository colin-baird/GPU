#!/usr/bin/env bash
# Submit the P45 DECODE-CLUSTER fit probe (synth_probe_decode_cluster:
# decode_unit + instr_buffer, wires only) to the Quartus worker. THE QUESTION,
# in three parts: (a) STORAGE as a RULE — m10k == 0, mlab == 0, dsp == 0
# EXACTLY, since the cluster instantiates no rtl/prim/ wrapper and the buffer's
# 2,640 entry flops are fabric BY CONSTRUCTION (the two-deep head face is read
# combinationally for all eight warps every cycle, which no RAM can serve), so
# any block is behind-the-back inference and a rule-2 violation; (b) TIMING as
# a HARD gate — worst_setup_slack_ns >= 0 at 150 MHz on the leaf-unit policy,
# with comfortable positive slack the honest prediction, because the decode map
# is ~2 LUT levels off a registered instruction word and the head face is
# assign-only fan-out off flops; (c) the FABRIC PRICE of the decode half with
# no bracket, read per entity so the decode map's own ALM can be separated from
# the buffer's write-mux array. Predictions and the watch list are pre-
# registered in expected.json BEFORE the run so the harvest can falsify them.
# Round history: round 1 -1.428 (W1 leads); round 2 -0.616 (masked-OR
# immediates, flattened write mux; PARKED shape); recheck -1.002 and the
# 110-bit re-fit -0.267 bracket a ~+/-0.4 ns placement spread; round 4 (the
# parked netlist at the P27/P31 raised-effort basis, QUARTUS_PARALLEL=1)
# -0.583 with TNS ~8x wider, NEGATIVE and not carried -- the residual is the
# W4 push-broadcast hop, next move = keep'd per-warp push_bits copies.
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-decode-cluster/run.log'
# Poll AND harvest from within a SINGLE ssh session (the worker's observed
# session-consistency anomaly: a second session can report a flow complete
# while the fit is still writing db/, and harvesting on that reading destroys
# the run).
# Job dir: quartus-vm:~/builds/rtl-decode-cluster/. Source set hand-synced to
# rtl/synth_probe_decode_cluster.f. Harvest with:
#   ./harvest.sh rtl-decode-cluster decode_cluster decode_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-decode-cluster
REV=decode_cluster
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/issue_pkg.sv" \
         "${RTL_DIR}/core/rv_pkg.sv" \
         "${RTL_DIR}/core/decode_unit.sv" \
         "${RTL_DIR}/core/instr_buffer.sv" \
         "${RTL_DIR}/core/decode_cluster.sv" \
         "${RTL_DIR}/synth/probes/decode_cluster/synth_probe_decode_cluster.sv" \
         "${RTL_DIR}/synth/probes/decode_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
