#!/usr/bin/env bash
# Submit the tensor_array full-datapath fit probe (P4) to the Quartus worker.
# Usage: submit_tensor_array.sh          (async submit)
# Job dir: quartus-vm:~/builds/rtl-tensor-array/ per
# resources/quartus_synthesis_worker.md. Source set is hand-synced to
# rtl/tensor_array.f. Poll with:
#   ssh quartus-vm 'tail -2 builds/rtl-tensor-array/run.log'
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-tensor-array
REV=tensor_array

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version' >/dev/null \
    || { echo "worker unavailable - log SYNTH-PENDING and move on"; exit 2; }

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/prim/prim_mult8_s.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/core/tensor_pe.sv" \
         "${RTL_DIR}/core/tensor_array.sv" \
         "${RTL_DIR}/synth/probes/tensor_array/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         quartus-vm:builds/${JOB}/
ssh quartus-vm "cd builds/${JOB} && nohup sh -c \
    'quartus_sh -t setup.tcl && quartus_map ${REV} && quartus_fit ${REV} && quartus_sta ${REV}' \
    > run.log 2>&1 & echo submitted"
echo "job ${JOB} submitted (rev ${REV})"
