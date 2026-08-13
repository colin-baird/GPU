#!/usr/bin/env bash
# Run the COMPOSED LOAD/STORE UNIT fit probe (P27 -- `lsu_cluster`: address
# generation, the decoupling FIFO, the coalescing unit, the whole L1 data cache
# and its transport, and the load gather buffer file) on the Quartus worker.
# Usage: submit_lsu_cluster_lsu.sh [timeout-secs]   (default 9000)
# The longest default in the family, and the largest composition probed outside
# the tensor+scratchpad cluster: it carries 85 M10K and is a strict superset of
# P23's design.
#
# NAMING: the job is `rtl-lsu-cluster`, distinct from `rtl-l1-cluster` (P23,
# the L1-only composition, driven by submit_l1_cluster.sh). The two are separate
# job dirs and separate result dirs; do not conflate them.
#
# ASSERTION CAVEAT: the RESOURCE assertions are the HARD GATE here -- m10k == 85
# (40 L1 + 13 addr-FIFO beat queue + 32 gather values, each fit-confirmed at
# P23/P24/P26), dsp == 0, fitter Successful. `worst_setup_slack_ns` is
# INFORMATIONAL, no gate: cluster-scale timing defers to full-SM integration
# under the P10/P12/P23 composed-fit posture. Read the number against the
# violator families named in lsu_cluster/expected.json -- the l1_data_array band
# and the two front-end cones still owed a round are expected; an `lsu_agen`
# family, a coalescer MATCH family, a gather metadata-mux family, or anything
# launching from an outcome pin is a regression.
#
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-lsu-cluster/run.log'
# Job dir: quartus-vm:~/builds/rtl-lsu-cluster/. Source set is hand-synced to
# rtl/lsu_cluster.f. Harvest with:
#   ./harvest.sh rtl-lsu-cluster lsu_cluster lsu_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-lsu-cluster
REV=lsu_cluster
TIMEOUT=${1:-9000}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp_be.sv" \
         "${RTL_DIR}/common/prio_lowest_oh.sv" \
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
         "${RTL_DIR}/core/lsu_agen.sv" \
         "${RTL_DIR}/core/lsu_addr_fifo.sv" \
         "${RTL_DIR}/core/lsu_coalescer.sv" \
         "${RTL_DIR}/core/lsu_gather_file.sv" \
         "${RTL_DIR}/core/lsu_cluster.sv" \
         "${RTL_DIR}/synth/probes/lsu_cluster/synth_probe_lsu_cluster.sv" \
         "${RTL_DIR}/synth/probes/lsu_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
