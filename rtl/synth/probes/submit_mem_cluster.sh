#!/usr/bin/env bash
# Run the lsu_mem_cluster fit probe (P17 -- the composed external-memory path,
# lsu_mem_if + mem_bus_wrapper) on the Quartus worker.
# Usage: submit_mem_cluster.sh [timeout-secs]   (default 3600)
# The default matches the other single-unit fabric probes: no block RAM, no
# DSP, ~3-5K ALM of mux and ~12K registers, at default fitter effort.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-mem-cluster/run.log'
# Job dir: quartus-vm:~/builds/rtl-mem-cluster/. Source set is hand-synced to
# rtl/synth_probe_mem_cluster.f. Harvest with:
#   ./harvest.sh rtl-mem-cluster mem_cluster mem_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-mem-cluster
REV=mem_cluster
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/common/fifo_reg.sv" \
         "${RTL_DIR}/core/lsu_mem_if.sv" \
         "${RTL_DIR}/core/mem_bus_wrapper.sv" \
         "${RTL_DIR}/core/lsu_mem_cluster.sv" \
         "${RTL_DIR}/synth/probes/mem_cluster/synth_probe_mem_cluster.sv" \
         "${RTL_DIR}/synth/probes/mem_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
