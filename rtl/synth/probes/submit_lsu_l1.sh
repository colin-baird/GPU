#!/usr/bin/env bash
# Run the L1 cache CONTROLLER fit probe (P22 -- `lsu_l1` standalone at LANES 32
# / BEAT_LANES 8 / 256 sets / 4 MSHRs, every sibling replaced by registered
# stimulus) on the Quartus worker.
# Usage: submit_lsu_l1.sh [timeout-secs]   (default 2400)
# The unit is deliberately all-fabric and instantiates nothing; the headline
# assertion is m10k == 0 and the timing gate is slack >= 0.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-lsu-l1/run.log'
# Job dir: quartus-vm:~/builds/rtl-lsu-l1/. Source set is hand-synced to
# rtl/synth_probe_lsu_l1.f. Harvest with:
#   ./harvest.sh rtl-lsu-l1 lsu_l1 lsu_l1/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-lsu-l1
REV=lsu_l1
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/core/lsu_l1.sv" \
         "${RTL_DIR}/synth/probes/lsu_l1/synth_probe_lsu_l1.sv" \
         "${RTL_DIR}/synth/probes/lsu_l1/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
