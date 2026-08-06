#!/usr/bin/env bash
# Run the l1_tag_array fit probe (P19 -- the L1 data cache's tag store and
# lookup pipeline: one 256 x 17 prim_ram_sdp, a 256-bit fabric valid vector,
# the 17-bit compare and the fill-priority refusal) on the Quartus worker.
# Usage: submit_l1_tag_array.sh [timeout-secs]   (default 1800)
# Half the single-unit default: this is the smallest synthesizable unit in the
# tree so far -- one RAM instance and a few hundred fabric flops.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-l1-tag-array/run.log'
# Job dir: quartus-vm:~/builds/rtl-l1-tag-array/. Source set is hand-synced to
# rtl/synth_probe_l1_tag_array.f. Harvest with:
#   ./harvest.sh rtl-l1-tag-array l1_tag_array l1_tag_array/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-l1-tag-array
REV=l1_tag_array
TIMEOUT=${1:-1800}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/core/l1_tag_array.sv" \
         "${RTL_DIR}/synth/probes/l1_tag_array/synth_probe_l1_tag_array.sv" \
         "${RTL_DIR}/synth/probes/l1_tag_array/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
