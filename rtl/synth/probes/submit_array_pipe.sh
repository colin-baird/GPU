#!/usr/bin/env bash
# Run the pipelined-array timing-recovery fit probe on the Quartus worker.
# Usage: submit_array_pipe.sh [timeout-secs]   (default 7200)
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2: foreground ssh + remote timeout, never
# nohup-and-poll). Make it asynchronous LOCALLY -- run it as a background Bash
# task -- and poll with:
#   ssh quartus-vm 'tail -2 builds/rtl-array-pipe/run.log'
# Job dir: quartus-vm:~/builds/rtl-array-pipe/. Source set is hand-synced to
# rtl/synth_probe_array_pipe.f.
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-array-pipe
REV=array_pipe
TIMEOUT=${1:-7200}

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version' >/dev/null \
    || { echo "worker unavailable - log SYNTH-PENDING and move on"; exit 2; }

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/prim/prim_mult8_s_p2.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/synth/probes/array_pipe/synth_probe_tensor_pe_pipe.sv" \
         "${RTL_DIR}/synth/probes/array_pipe/synth_probe_tensor_array_pipe.sv" \
         "${RTL_DIR}/synth/probes/array_pipe/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
echo "job ${JOB} started (rev ${REV}, timeout ${TIMEOUT}s)"
ssh quartus-vm "cd builds/${JOB} && timeout -k 30 ${TIMEOUT} sh -c \
    'quartus_sh -t setup.tcl && quartus_map ${REV} && quartus_fit ${REV} && quartus_sta ${REV} \
     && quartus_sta -t report_paths.tcl ${REV}' \
    > run.log 2>&1"
echo "job ${JOB} finished (rev ${REV}) - harvest with harvest.sh"
