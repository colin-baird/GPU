#!/usr/bin/env bash
# Run the prim_ram_mlab LUTRAM fit probe (P28) on the Quartus worker.
# Usage: submit_ram_mlab.sh [timeout-secs]   (default 3600)
#   640x4: ceil(640/20) = 32 MLABs as an equality, 0 M10K, 0 DSP.
#   Job rtl-ram-mlab, rev ram_mlab, ram_mlab/expected.json
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-ram-mlab/run.log'
# Source set is hand-synced to rtl/synth_probe_ram_mlab.f. Harvest with:
#   ./harvest.sh rtl-ram-mlab ram_mlab ram_mlab/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-ram-mlab
REV=ram_mlab
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/synth/probes/ram_mlab/synth_probe_ram_mlab.sv" \
         "${RTL_DIR}/synth/probes/ram_mlab/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}" --no-paths
