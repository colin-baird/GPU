#!/usr/bin/env bash
# Run the smem_unit scratchpad fit probe on the Quartus worker.
# Usage: submit_smem.sh [timeout-secs]   (default 7200)
# The default timeout matches tensor_mem's: this is the tree's other storage
# unit (32 M10K banks) plus ~11.5 K FF of decoupling FIFO and drain state.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-smem/run.log'
# Job dir: quartus-vm:~/builds/rtl-smem/. Source set is hand-synced to
# rtl/synth_probe_smem.f. Harvest with:
#   ./harvest.sh rtl-smem smem smem/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-smem
REV=smem
TIMEOUT=${1:-7200}
. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/smem_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/fifo_reg.sv" \
         "${RTL_DIR}/common/butterfly_net.sv" \
         "${RTL_DIR}/core/smem_bank_array.sv" \
         "${RTL_DIR}/core/smem_route_detect.sv" \
         "${RTL_DIR}/core/smem_serial_drain.sv" \
         "${RTL_DIR}/core/smem_unit.sv" \
         "${RTL_DIR}/synth/probes/smem/synth_probe_smem.sv" \
         "${RTL_DIR}/synth/probes/smem/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
