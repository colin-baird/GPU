#!/usr/bin/env bash
# Run the COPY ENGINE standalone fit probe (P30 -- `copy_engine` at the shipped
# shape: FIFO_DEPTH 16, SINGLE_PORT 0, the command FIFO as a `fifo_ram` at a
# 131-bit record and the line-buffer file as 16 `prim_ram_sdp` word lanes of
# 32 x 16) on the Quartus worker.
# Usage: submit_copy_engine.sh [timeout-secs]   (default 3600)
#
# THE PREREQUISITE OF P31, NOW DISCHARGED ON RESOURCES: round 1 measured the
# engine's blocks, so the composed copy path's `m10k == 135` rests on three
# fit-measured terms and a miss there CAN be attributed to a member.
#
# ROUND 1 HARVESTED 2026-08-12: 18 M10K / 0 DSP / 0 Memory LABs / 8,808 ALM /
# 2,309 regs, `worst_setup_slack_ns` -5.943 -- RESOURCES PASS (as a budget
# finding), TIMING FAILS. The line-buffer file WIDTH-PACKED into 14 blocks
# rather than 16 (lanes 0-7 into 7, 8-14 into 6, lane 15 alone in 1 with its
# output register absorbed), the P6/P12 same-control class, so the equality is
# re-pinned at 14 + 4 = 18. ROUND 2 is the timing round.
#
# ASSERTION POSTURE: everything in copy_engine/expected.json is a GATE except
# the ALM/register/MLAB rows. `m10k == 18` -- FEWER is more packing (a finding
# to record and re-pin), 19-20 is the packing regrouping (a re-pin DECISION to
# bring back, not a rule-2 call), ABOVE 20 is a rule-2 inference. `dsp == 0` is
# a HARD DESIGN RULE for this unit (all 112 blocks belong to the tensor array;
# every address step here is an incremental add or a shift).
# `worst_setup_slack_ns >= 0` is a HARD GATE under the leaf-unit policy -- 150
# MHz standalone, unlike the composed-cluster probes.
#
# WHAT ROUND 2 CHANGED, AND WHAT TO READ. Round 1's violators were NOT the
# pre-registered rotate cone: 97 of the 100 worst launched from `fmt_dstw_q`
# into the capture rank, opening on a 30-bit per-record carry chain -- the
# destination arithmetic done 16 times over in the presentation cycle. The
# pre-sketched output-rank remedy was REFUTED by that shape (the cone already
# terminates at the record bus) and was not taken. Round 2 STAGES the per-record
# {bank, row, valid} one cycle ahead and NARROWS the arithmetic to a 9-bit low
# field plus a 4-bit upper, leaving the presentation cone as one 31:1 word
# select at a registered index. It is schedule-invariant -- cadence, grant
# protocol, WNET_LAT and completion timing all unchanged, no divergence entry --
# and touches neither wrapper instantiation, so the 18 should hold. Expect the
# residual to launch from the line-buffer read bus or `pl_src_q`; a family
# launching from `fmt_dstw_q` again means the narrowing did not take.
# The ALM and register numbers are MEASUREMENTS -- the round-2 harvest is what
# fixes the fpga_resource_budget.md copy-engine row (round 1's 8,808 / 2,309
# were taken on the shape that failed the gate).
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
