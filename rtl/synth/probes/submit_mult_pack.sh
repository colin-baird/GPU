#!/usr/bin/env bash
# Run one mult_pack DSP-packing probe (P1/P2/P3) on the Quartus worker.
# Usage: submit_mult_pack.sh <N_MULT> [dsp-cap] [timeout-secs]   (default 3600)
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-mult-pack-n<N>/run.log'
# Job dir: quartus-vm:~/builds/rtl-mult-pack-n<N>/. Harvest with harvest.sh.
set -euo pipefail
N=${1:?usage: submit_mult_pack.sh <N_MULT> [dsp-cap] [timeout-secs]}
CAP=${2:-}
TIMEOUT=${3:-3600}
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-mult-pack-n${N}${CAP:+c$CAP}
REV=mult_pack_n${N}${CAP:+c$CAP}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/prim/prim_mult8_s.sv" \
         "${RTL_DIR}/synth/probes/mult_pack/synth_probe_mult_pack.sv" \
         "${RTL_DIR}/synth/probes/mult_pack/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}" --no-paths ${N} ${CAP}
