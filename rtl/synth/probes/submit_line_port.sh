#!/usr/bin/env bash
# Run the line_port_net fit probe (P15 — the L1's shared beat-serialized
# lane<->line network at BEAT_LANES = 8) on the Quartus worker.
# Usage: submit_line_port.sh [timeout-secs]   (default 3600)
# The default matches the other single-unit fabric probes: no block RAM, no
# DSP, ~5K ALM of pure logic and ~4.8K registers.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-line-port/run.log'
# Job dir: quartus-vm:~/builds/rtl-line-port/. Source set is hand-synced to
# rtl/synth_probe_line_port.f. Harvest with:
#   ./harvest.sh rtl-line-port line_port line_port/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-line-port
REV=line_port
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/line_port_net.sv" \
         "${RTL_DIR}/synth/probes/line_port/synth_probe_line_port.sv" \
         "${RTL_DIR}/synth/probes/line_port/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
