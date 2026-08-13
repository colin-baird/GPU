#!/usr/bin/env bash
# Run the COALESCING UNIT fit probe (P25 -- `lsu_coalescer` standalone at
# LANES 32 / BEAT_LANES 8 / 128-byte lines / 8 warps / a 16-bit client tag,
# every sibling replaced by registered stimulus) on the Quartus worker.
# Usage: submit_lsu_coalescer.sh [timeout-secs]   (default 2400)
# The unit instantiates nothing and is deliberately all-fabric: the headline
# resource assertion is m10k == 0 (the ~2.1 K working register is the P13
# variable-index inference class), and the live question is whether the
# one-cycle election cone -- priority encode -> leader line select -> 32
# parallel compares -> presentation registers -- closes 150 MHz. If it does
# not, the pre-sketched registered-leader split is the answer; see
# lsu_coalescer/expected.json.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-lsu-coalescer/run.log'
# Job dir: quartus-vm:~/builds/rtl-lsu-coalescer/. Source set is hand-synced to
# rtl/lsu_coalescer.f. Harvest with:
#   ./harvest.sh rtl-lsu-coalescer lsu_coalescer lsu_coalescer/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-lsu-coalescer
REV=lsu_coalescer
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/common/prio_lowest_oh.sv" \
         "${RTL_DIR}/core/lsu_coalescer.sv" \
         "${RTL_DIR}/synth/probes/lsu_coalescer/synth_probe_lsu_coalescer.sv" \
         "${RTL_DIR}/synth/probes/lsu_coalescer/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
