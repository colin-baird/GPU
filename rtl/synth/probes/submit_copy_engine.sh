#!/usr/bin/env bash
# Run the COPY ENGINE standalone fit probe (P30 -- `copy_engine` at the shipped
# shape: FIFO_DEPTH 16, SINGLE_PORT 0, the command FIFO as a `fifo_ram` at a
# 131-bit record and the line-buffer file as 16 `prim_ram_sdp` word lanes of
# 32 x 16) on the Quartus worker.
# Usage: submit_copy_engine.sh [timeout-secs]   (default 3600)
#
# THE UNIT'S FIRST FIT, and the PREREQUISITE OF P31: until the engine's 20 M10K
# and its ALM are measured here, the composed copy path's `m10k == 137` rests
# on a geometry estimate for one of its three terms and a miss there cannot be
# attributed to a member. Harvest this one first.
#
# ASSERTION POSTURE: everything in copy_engine/expected.json is a GATE except
# the ALM/register/MLAB rows. `m10k == 20` (16 line-buffer word lanes + 4 for
# the 131-bit command FIFO) -- FEWER is a cross-instance packing finding worth
# recording, MORE is a rule-2 inference. `dsp == 0` is a HARD DESIGN RULE for
# this unit (all 112 blocks belong to the tensor array; every address step here
# is an incremental add or a shift). `worst_setup_slack_ns >= 0` is a HARD GATE
# under the leaf-unit policy -- 150 MHz standalone, unlike the composed-cluster
# probes. The two pre-registered watch cones are the formatter's 0-15-word row
# rotate over 2 x 512 b and the 672-bit record-bus enable cone; the pre-sketched
# remedy for either is the registered formatter output rank (+1 engine-internal
# cycle, a registered-divergence decision rather than a probe iteration).
# The ALM and register numbers are FIRST MEASUREMENTS -- they become the
# fit-confirmed values of the fpga_resource_budget.md copy-engine row.
#
# NAMING: the job is `rtl-copy-engine`, distinct from `rtl-copy-cluster` (P31).
# Separate job dirs, separate result dirs; do not conflate them.
#
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-copy-engine/run.log'
# Job dir: quartus-vm:~/builds/rtl-copy-engine/. Source set is hand-synced to
# rtl/synth_probe_copy_engine.f. Harvest with:
#   ./harvest.sh rtl-copy-engine copy_engine copy_engine/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-copy-engine
REV=copy_engine
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a $(grep -v '^#' "${RTL_DIR}/synth_probe_copy_engine.f" \
             | sed "s|^|${RTL_DIR}/|" | tr '\n' ' ') \
         "${RTL_DIR}/synth/probes/copy_engine/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
