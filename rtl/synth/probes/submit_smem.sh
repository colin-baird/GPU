#!/usr/bin/env bash
# Run one smem_unit scratchpad fit probe (P13a or P13b) on the Quartus worker.
# Usage: submit_smem.sh <a|b> [timeout-secs]   (default 7200)
#   a: ENG_WRITE_CLIENT = 0 (dedicated engine write ports)  -> rtl-smem-p13a
#   b: ENG_WRITE_CLIENT = 1 (engine as write-network client) -> rtl-smem-p13b
# The two variants use DISTINCT job dirs so their reports coexist for the
# consolidation-delta reading, and so both can run concurrently (each flow is
# single-core; parallelism across job dirs is the worker's intended use).
# The default timeout matches tensor_mem's: this is the tree's other storage
# unit (32 M10K banks) plus ~11.6 K FF of decoupling FIFO and pending state.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-smem-p13<v>/run.log'
# Job dir: quartus-vm:~/builds/rtl-smem-p13<v>/. Source set is hand-synced to
# rtl/synth_probe_smem.f. Harvest with:
#   ./harvest.sh rtl-smem-p13a smem_p13a smem/expected.json
#   ./harvest.sh rtl-smem-p13b smem_p13b smem/expected.json
set -euo pipefail
VARIANT=${1:?usage: submit_smem.sh <a|b> [timeout-secs]}
case "${VARIANT}" in
    a|b) ;;
    *) echo "usage: submit_smem.sh <a|b> [timeout-secs]"; exit 1 ;;
esac
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-smem-p13${VARIANT}
REV=smem_p13${VARIANT}
TIMEOUT=${2:-7200}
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
probe_launch "${JOB}" "${REV}" "${TIMEOUT}" "${VARIANT}"
