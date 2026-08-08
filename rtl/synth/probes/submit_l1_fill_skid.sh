#!/usr/bin/env bash
# Run the l1_fill_skid fit probe (P21 -- the L1 fill staging skid: one
# 16 x 260 fifo_ram behind the transport's fill-beat presentation, expected
# to width-slice into exactly 7 M10K) on the Quartus worker.
# Usage: submit_l1_fill_skid.sh [timeout-secs]   (default 1800)
# Half the single-unit default: one FIFO, one 2-bit compare, ~600 fabric
# flops -- the smallest RAM-bearing unit in the LSU tree.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-l1-fill-skid/run.log'
# Job dir: quartus-vm:~/builds/rtl-l1-fill-skid/. Source set is hand-synced to
# rtl/synth_probe_l1_fill_skid.f. Harvest with:
#   ./harvest.sh rtl-l1-fill-skid l1_fill_skid l1_fill_skid/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-l1-fill-skid
REV=l1_fill_skid
TIMEOUT=${1:-1800}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/fifo_ram.sv" \
         "${RTL_DIR}/core/l1_fill_skid.sv" \
         "${RTL_DIR}/synth/probes/l1_fill_skid/synth_probe_l1_fill_skid.sv" \
         "${RTL_DIR}/synth/probes/l1_fill_skid/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
