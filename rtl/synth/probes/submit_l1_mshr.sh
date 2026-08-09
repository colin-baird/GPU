#!/usr/bin/env bash
# Run the L1 miss/write-bookkeeping fit probe (P20 -- l1_mshr at 4 entries with
# 1,299-bit request metadata and 1,024-bit fill buffers, beside l1_pin_file at
# 256 sets with a 32-deep in-order outstanding-write queue) on the Quartus worker.
# Usage: submit_l1_mshr.sh [timeout-secs]   (default 2400)
# Both units are deliberately all-fabric; the headline assertion is m10k == 0.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-l1-mshr/run.log'
# Job dir: quartus-vm:~/builds/rtl-l1-mshr/. Source set is hand-synced to
# rtl/synth_probe_l1_mshr.f. Harvest with:
#   ./harvest.sh rtl-l1-mshr l1_mshr l1_mshr/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-l1-mshr
REV=l1_mshr
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/core/l1_mshr.sv" \
         "${RTL_DIR}/core/l1_pin_file.sv" \
         "${RTL_DIR}/synth/probes/l1_mshr/synth_probe_l1_mshr.sv" \
         "${RTL_DIR}/synth/probes/l1_mshr/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
