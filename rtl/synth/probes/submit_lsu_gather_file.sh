#!/usr/bin/env bash
# Run the per-warp LOAD GATHER BUFFER FILE fit probe (P26 --
# `lsu_gather_file` at the shipped shape: 8 buffers of 32 lanes x 32 bits,
# values in one prim_ram_sdp_be of 8 x 1,024 at OUTPUT_REG 1 with 128 byte
# enables, control state in fabric flops) on the Quartus worker.
# Usage: submit_lsu_gather_file.sh [timeout-secs]   (default 2400)
# The headline assertion is m10k == 32 -- ceil(1024/32), because the wrapper
# pins byte size 8 and the x40/x20 parity modes are unreachable through it by
# construction. The plan's 26 assumed x40; lsu_gather_file/expected.json maps
# every plausible count back to its packing so a deviation is diagnosable.
# The register count is the second gate in spirit: ~606 is control only, and a
# count near 8.8 K means the 8,192 value bits landed in fabric.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-lsu-gather-file/run.log'
# Job dir: quartus-vm:~/builds/rtl-lsu-gather-file/. Source set is hand-synced
# to rtl/lsu_gather_file.f. Harvest with:
#   ./harvest.sh rtl-lsu-gather-file lsu_gather_file lsu_gather_file/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-lsu-gather-file
REV=lsu_gather_file
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp_be.sv" \
         "${RTL_DIR}/common/prio_lowest_oh.sv" \
         "${RTL_DIR}/core/lsu_gather_file.sv" \
         "${RTL_DIR}/synth/probes/lsu_gather_file/synth_probe_lsu_gather_file.sv" \
         "${RTL_DIR}/synth/probes/lsu_gather_file/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
