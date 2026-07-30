#!/usr/bin/env bash
# Run one mult_pack DSP-packing probe (P1/P2/P3) on the Quartus worker.
# Usage: submit_mult_pack.sh <N_MULT> [dsp-cap] [timeout-secs]   (default 3600)
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2: foreground ssh + remote timeout, never
# nohup-and-poll). Make it asynchronous LOCALLY -- run it as a background Bash
# task -- and poll with:
#   ssh quartus-vm 'tail -2 builds/rtl-mult-pack-n<N>/run.log'
# Job dir: quartus-vm:~/builds/rtl-mult-pack-n<N>/. Harvest with harvest.sh.
set -euo pipefail
N=${1:?usage: submit_mult_pack.sh <N_MULT> [dsp-cap] [timeout-secs]}
CAP=${2:-}
TIMEOUT=${3:-3600}
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-mult-pack-n${N}${CAP:+c$CAP}
REV=mult_pack_n${N}${CAP:+c$CAP}

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version' >/dev/null \
    || { echo "worker unavailable - log SYNTH-PENDING and move on"; exit 2; }

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/prim/prim_mult8_s.sv" \
         "${RTL_DIR}/synth/probes/mult_pack/synth_probe_mult_pack.sv" \
         "${RTL_DIR}/synth/probes/mult_pack/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         quartus-vm:builds/${JOB}/
echo "job ${JOB} started (rev ${REV}, timeout ${TIMEOUT}s)"
ssh quartus-vm "cd builds/${JOB} && timeout -k 30 ${TIMEOUT} sh -c \
    'quartus_sh -t setup.tcl ${N} ${CAP} && quartus_map ${REV} && quartus_fit ${REV} && quartus_sta ${REV}' \
    > run.log 2>&1"
echo "job ${JOB} finished (rev ${REV}) - harvest with harvest.sh"
