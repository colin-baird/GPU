#!/usr/bin/env bash
# Run the COMPOSED COPY PATH fit probe (P31 -- `copy_mem_smem_cluster`: the copy
# engine, the whole load/store unit and the L1 and transport inside it, and the
# scratchpad at ENG_WRITE_CLIENT = 1) on the Quartus worker.
# Usage: submit_copy_mem_smem_cluster.sh [timeout-secs]   (default 12000)
# The longest default in the family, and the largest composition probed to
# date: it is a strict superset of P27's design (85 M10K) plus the scratchpad
# (32) and the copy engine (20).
#
# PREREQUISITE: harvest P30 (`copy_engine` standalone) FIRST. Until the
# engine's 20 M10K is fit-confirmed, this probe's `m10k == 137` equality rests
# on a geometry estimate for one of its three terms and a miss cannot be
# attributed to a member.
#
# NAMING: the job is `rtl-copy-cluster`, distinct from `rtl-lsu-cluster` (P27)
# and `rtl-smem` (P14). Separate job dirs, separate result dirs; do not
# conflate them.
#
# ASSERTION CAVEAT: the RESOURCE assertions are the HARD GATE here -- m10k ==
# 137 (20 copy engine + 85 LSU + 32 scratchpad), dsp == 0, fitter Successful.
# `worst_setup_slack_ns` is INFORMATIONAL, no gate: cluster-scale timing defers
# to full-SM integration under the P10/P12/P23/P27 composed-fit posture. Read
# the number against the violator families in
# copy_mem_smem_cluster/expected.json -- the two CROSS-BOUNDARY cones this
# probe exists for (the formatter's rotator/record bus into the write network's
# input rank, and the record-bus enable cone) are the findings; the members'
# own known bands are not.
#
# EFFORT BASIS: this probe inherits P27's routability divergence (placement
# effort 4.0, aggressive routability ALWAYS), because its design is a strict
# superset of P27's. Its slack is comparable to P27's and NOT to P17-P26's.
#
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-copy-cluster/run.log'
# Job dir: quartus-vm:~/builds/rtl-copy-cluster/. Source set is hand-synced to
# rtl/synth_probe_copy_mem_smem_cluster.f. Harvest with:
#   ./harvest.sh rtl-copy-cluster copy_mem_smem_cluster \
#       copy_mem_smem_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-copy-cluster
REV=copy_mem_smem_cluster
TIMEOUT=${1:-12000}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a $(grep -v '^#' "${RTL_DIR}/synth_probe_copy_mem_smem_cluster.f" \
             | sed "s|^|${RTL_DIR}/|" | tr '\n' ' ') \
         "${RTL_DIR}/synth/probes/copy_mem_smem_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
