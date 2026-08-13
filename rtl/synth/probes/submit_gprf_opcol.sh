#!/usr/bin/env bash
# Submit the P32 GPRF + operand-collector pair fit probe (synth_probe_gprf_opcol)
# to the Quartus worker. THE QUESTION: does the spec 7 2R+1W-by-replication
# register file land at exactly 64 M10K / 0 MLAB / 0 DSP with 150 MHz closed
# standalone — and does the fitter pair same-control replicas (a count of 32
# would be the P6 packing class, a finding for the budget row, not a failure)?
# Round history: round 1 pending.
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-gprf-opcol/run.log'
# Job dir: quartus-vm:~/builds/rtl-gprf-opcol/. Source set hand-synced to
# rtl/synth_probe_gprf_opcol.f. Harvest with:
#   ./harvest.sh rtl-gprf-opcol gprf_opcol gprf_opcol/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-gprf-opcol
REV=gprf_opcol
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/core/gprf_file.sv" \
         "${RTL_DIR}/core/opcol.sv" \
         "${RTL_DIR}/synth/probes/gprf_opcol/synth_probe_gprf_opcol.sv" \
         "${RTL_DIR}/synth/probes/gprf_opcol/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
