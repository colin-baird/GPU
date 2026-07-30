#!/usr/bin/env bash
# Run the tensor_array full-datapath fit probe (P4) on the Quartus worker.
# Usage: submit_tensor_array.sh [timeout-secs]   (default 7200)
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2: foreground ssh + remote timeout, never
# nohup-and-poll). Make it asynchronous LOCALLY -- run it as a background Bash
# task -- and poll with:
#   ssh quartus-vm 'tail -2 builds/rtl-tensor-array/run.log'
# Job dir: quartus-vm:~/builds/rtl-tensor-array/. Source set is hand-synced to
# rtl/tensor_array.f.
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-tensor-array
REV=tensor_array
TIMEOUT=${1:-7200}

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version' >/dev/null \
    || { echo "worker unavailable - log SYNTH-PENDING and move on"; exit 2; }

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/prim/prim_mult8_s_p2.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/core/tensor_pe.sv" \
         "${RTL_DIR}/core/tensor_array.sv" \
         "${RTL_DIR}/synth/probes/tensor_array/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
echo "job ${JOB} started (rev ${REV}, timeout ${TIMEOUT}s)"
ssh quartus-vm "cd builds/${JOB} && timeout -k 30 ${TIMEOUT} sh -c \
    'quartus_sh -t setup.tcl && quartus_map ${REV} && quartus_fit ${REV} && quartus_sta ${REV} \
     && quartus_sta -t report_paths.tcl ${REV}' \
    > run.log 2>&1"
echo "job ${JOB} finished (rev ${REV}) - harvest with harvest.sh"
