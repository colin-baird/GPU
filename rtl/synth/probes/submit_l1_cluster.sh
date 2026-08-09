#!/usr/bin/env bash
# Run the COMPOSED L1 data cache fit probe (P23 -- `l1_cluster`: the
# controller, tag array, pin ledger, MSHR file, data array + banks, fill skid
# and the external-memory transport) on the Quartus worker.
# Usage: submit_l1_cluster.sh [timeout-secs]   (default 7200)
# The longest default in the family: this is the largest composition probed so
# far outside the tensor+scratchpad cluster, and it carries 40 M10K.
# ASSERTION CAVEAT: the resource assertions are fit-confirmed (round 1 measured
# 40 M10K / 0 DSP exactly). The SLACK assertion is PROVISIONAL at >= -2.0, the
# floor INHERITED from the data array's user-signed P18 gate rather than set for
# this cluster -- a pass is not a claim that the L1 closes at 150 MHz, and a
# user-set cluster gate must replace it before anything is concluded from one.
# Round 1 FAILED it at -5.086 on the controller's pass-through cone; round 2
# (the registered array-command rank) is what this job re-measures. Full round
# records: l1_cluster/expected.json and README.md's P23 row.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-l1-cluster/run.log'
# Job dir: quartus-vm:~/builds/rtl-l1-cluster/. Source set is hand-synced to
# rtl/synth_probe_l1_cluster.f. Harvest with:
#   ./harvest.sh rtl-l1-cluster l1_cluster l1_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-l1-cluster
REV=l1_cluster
TIMEOUT=${1:-7200}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp_be.sv" \
         "${RTL_DIR}/common/fifo_reg.sv" \
         "${RTL_DIR}/common/fifo_ram.sv" \
         "${RTL_DIR}/core/l1_bank_array.sv" \
         "${RTL_DIR}/core/l1_data_array.sv" \
         "${RTL_DIR}/core/l1_tag_array.sv" \
         "${RTL_DIR}/core/l1_pin_file.sv" \
         "${RTL_DIR}/core/l1_mshr.sv" \
         "${RTL_DIR}/core/l1_fill_skid.sv" \
         "${RTL_DIR}/core/lsu_mem_if.sv" \
         "${RTL_DIR}/core/mem_bus_wrapper.sv" \
         "${RTL_DIR}/core/lsu_mem_cluster.sv" \
         "${RTL_DIR}/core/lsu_l1.sv" \
         "${RTL_DIR}/core/l1_cluster.sv" \
         "${RTL_DIR}/synth/probes/l1_cluster/synth_probe_l1_cluster.sv" \
         "${RTL_DIR}/synth/probes/l1_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
