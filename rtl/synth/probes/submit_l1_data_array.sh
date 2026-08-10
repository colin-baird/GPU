#!/usr/bin/env bash
# Run the l1_data_array fit probe (P18 -- the L1 data cache array and its shared
# beat-serialized lane<->line port at BEAT_LANES = 8) on the Quartus worker.
# Usage: submit_l1_data_array.sh [timeout-secs]   (default 3600)
# The default matches the other single-unit probes. Unlike the fabric-only
# probes this one carries real storage: 32 prim_ram_sdp_be banks, asserted at
# exactly 32 M10K, plus ~4K fabric registers of routing state.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-l1-data-array/run.log'
# Job dir: quartus-vm:~/builds/rtl-l1-data-array/. Source set is hand-synced to
# rtl/synth_probe_l1_data_array.f. Harvest with:
#   ./harvest.sh rtl-l1-data-array l1_data_array l1_data_array/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-l1-data-array
REV=l1_data_array
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/prim/prim_ram_sdp_be.sv" \
         "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/core/l1_bank_array.sv" \
         "${RTL_DIR}/core/l1_data_array.sv" \
         "${RTL_DIR}/synth/probes/l1_data_array/synth_probe_l1_data_array.sv" \
         "${RTL_DIR}/synth/probes/l1_data_array/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
