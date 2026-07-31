#!/usr/bin/env bash
# Run the tensor_cmd_fe command-front-end fit probe on the Quartus worker.
# Usage: submit_tensor_cmd_fe.sh [timeout-secs]   (default 3600)
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2: foreground ssh + remote timeout, never
# nohup-and-poll). Make it asynchronous LOCALLY -- run it as a background Bash
# task -- and poll with:
#   ssh quartus-vm 'tail -2 builds/rtl-tensor-cmd-fe/run.log'
# Job dir: quartus-vm:~/builds/rtl-tensor-cmd-fe/. Source set is hand-synced to
# rtl/synth_probe_tensor_cmd_fe.f. Harvest with:
#   ./harvest.sh rtl-tensor-cmd-fe tensor_cmd_fe tensor_cmd_fe/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-tensor-cmd-fe
REV=tensor_cmd_fe
TIMEOUT=${1:-3600}

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version' >/dev/null \
    || { echo "worker unavailable - log SYNTH-PENDING and move on"; exit 2; }

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/fifo_ram.sv" \
         "${RTL_DIR}/common/fifo_reg.sv" \
         "${RTL_DIR}/core/tensor_cmd_fe.sv" \
         "${RTL_DIR}/synth/probes/tensor_cmd_fe/synth_probe_tensor_cmd_fe.sv" \
         "${RTL_DIR}/synth/probes/tensor_cmd_fe/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
echo "job ${JOB} started (rev ${REV}, timeout ${TIMEOUT}s)"
ssh quartus-vm "cd builds/${JOB} && timeout -k 30 ${TIMEOUT} sh -c \
    'quartus_sh -t setup.tcl && quartus_map ${REV} && quartus_fit ${REV} && quartus_sta ${REV} \
     && quartus_sta -t report_paths.tcl ${REV}' \
    > run.log 2>&1"
echo "job ${JOB} finished (rev ${REV}) - harvest with harvest.sh"
