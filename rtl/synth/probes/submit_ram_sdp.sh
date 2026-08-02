#!/usr/bin/env bash
# Run a prim_ram_sdp M10K fit probe (P5) on the Quartus worker.
# Usage: submit_ram_sdp.sh [variant] [timeout-secs]   (default 3600)
#   (no variant) -> 256x32, OUTPUT_REG 1: the per-instance unit
#                  fpga_resource_budget.md multiplies.
#                  Job rtl-ram-sdp, rev ram_sdp, ram_sdp/expected.json
#   smem         -> 512x32, OUTPUT_REG 0: the scratchpad bank shape, served by
#                  depth-cascading a pair of blocks.
#                  Job rtl-ram-sdp-smem, rev ram_sdp_smem,
#                  ram_sdp/expected_smem.json
# Distinct job dirs, so both configurations can run concurrently and their
# reports coexist. This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/<job>/run.log'
# Source set is hand-synced to rtl/synth_probe_ram_sdp.f. Harvest with:
#   ./harvest.sh rtl-ram-sdp ram_sdp ram_sdp/expected.json
#   ./harvest.sh rtl-ram-sdp-smem ram_sdp_smem ram_sdp/expected_smem.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
VARIANT=${1:-}
if [ -z "${VARIANT}" ]; then
    JOB=rtl-ram-sdp
    REV=ram_sdp
elif [ "${VARIANT}" = "smem" ]; then
    JOB=rtl-ram-sdp-smem
    REV=ram_sdp_smem
else
    echo "usage: $0 [smem] [timeout-secs]" >&2
    exit 1
fi
TIMEOUT=${2:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/synth/probes/ram_sdp/synth_probe_ram_sdp.sv" \
         "${RTL_DIR}/synth/probes/ram_sdp/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}" --no-paths ${VARIANT:+${VARIANT}}
