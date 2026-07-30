#!/usr/bin/env bash
# Submit one mult_pack DSP-packing probe (P1/P2/P3) to the Quartus worker.
# Usage: submit_mult_pack.sh <N_MULT>          (from anywhere; async submit)
# Job dir: quartus-vm:~/builds/rtl-mult-pack-n<N>/ per
# resources/quartus_synthesis_worker.md. Poll with:
#   ssh quartus-vm 'tail -2 builds/rtl-mult-pack-n<N>/run.log'
# Harvest with harvest.sh.
set -euo pipefail
N=${1:?usage: submit_mult_pack.sh <N_MULT> [dsp-cap]}
CAP=${2:-}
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
ssh quartus-vm "cd builds/${JOB} && nohup sh -c \
    'quartus_sh -t setup.tcl ${N} ${CAP} && quartus_map ${REV} && quartus_fit ${REV} && quartus_sta ${REV}' \
    > run.log 2>&1 & echo submitted"
echo "job ${JOB} submitted (rev ${REV})"
