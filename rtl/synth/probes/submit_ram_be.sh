#!/usr/bin/env bash
# Run the prim_ram_sdp_be byte-enable M10K fit probe (P16) on the Quartus
# worker.
# Usage: submit_ram_be.sh [timeout-secs]   (default 3600)
#   256x32, OUTPUT_REG 1: P5's shape with per-byte write enables, so the two
#   results subtract. Job rtl-ram-be, rev ram_be, ram_be/expected.json
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-ram-be/run.log'
# Source set is hand-synced to rtl/synth_probe_ram_sdp_be.f. Harvest with:
#   ./harvest.sh rtl-ram-be ram_be ram_be/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-ram-be
REV=ram_be
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/prim/prim_ram_sdp_be.sv" \
         "${RTL_DIR}/synth/probes/ram_be/synth_probe_ram_sdp_be.sv" \
         "${RTL_DIR}/synth/probes/ram_be/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}" --no-paths
