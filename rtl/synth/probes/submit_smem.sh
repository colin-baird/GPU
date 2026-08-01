#!/usr/bin/env bash
# Run the smem_unit scratchpad fit probe on the Quartus worker.
# Usage: submit_smem.sh [timeout-secs]   (default 7200)
# The default timeout matches tensor_mem's: this is the tree's other storage
# unit (32 M10K banks) plus ~11.5 K FF of decoupling FIFO and drain state.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2: foreground ssh + remote timeout, never
# nohup-and-poll). Make it asynchronous LOCALLY -- run it as a background Bash
# task -- and poll with:
#   ssh quartus-vm 'tail -2 builds/rtl-smem/run.log'
# Job dir: quartus-vm:~/builds/rtl-smem/. Source set is hand-synced to
# rtl/synth_probe_smem.f. Harvest with:
#   ./harvest.sh rtl-smem smem smem/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-smem
REV=smem
TIMEOUT=${1:-7200}

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version' >/dev/null \
    || { echo "worker unavailable - log SYNTH-PENDING and move on"; exit 2; }

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/smem_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/fifo_reg.sv" \
         "${RTL_DIR}/core/smem_bank_array.sv" \
         "${RTL_DIR}/core/smem_conflict_drain.sv" \
         "${RTL_DIR}/core/smem_unit.sv" \
         "${RTL_DIR}/synth/probes/smem/synth_probe_smem.sv" \
         "${RTL_DIR}/synth/probes/smem/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
echo "job ${JOB} started (rev ${REV}, timeout ${TIMEOUT}s)"
ssh quartus-vm "cd builds/${JOB} && timeout -k 30 ${TIMEOUT} sh -c \
    'quartus_sh -t setup.tcl && quartus_map ${REV} && quartus_fit ${REV} && quartus_sta ${REV} \
     && quartus_sta -t report_paths.tcl ${REV}' \
    > run.log 2>&1"
echo "job ${JOB} finished (rev ${REV}) - harvest with harvest.sh"
