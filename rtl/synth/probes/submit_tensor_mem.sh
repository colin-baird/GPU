#!/usr/bin/env bash
# Run the tensor_mem full-unit fit probe (P6) on the Quartus worker.
# Usage: submit_tensor_mem.sh [timeout-secs]   (default 7200)
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-tensor-mem/run.log'
# Job dir: quartus-vm:~/builds/rtl-tensor-mem/. Source set is hand-synced to
# rtl/tensor_mem.f.
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-tensor-mem
REV=tensor_mem
TIMEOUT=${1:-7200}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/core/tensor_mem.sv" \
         "${RTL_DIR}/synth/probes/tensor_mem/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
