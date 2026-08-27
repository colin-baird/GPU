#!/usr/bin/env bash
# Submit the P47 reconvergence-stack fit probe (synth_probe_reconv_stack) to
# the Quartus worker. THE QUESTION, in three parts. (1) Do the EIGHT PER-WARP
# `prim_ram_mlab` arrays map as eight independent 7-block files — mlab == 56
# exact, m10k == 0 — or does the fitter CONSOLIDATE them? The per-warp split
# is not a preference: it is what lets one warp's multi-entry drain walk and
# another warp's JOIN resolve proceed in the same cycle without an arbiter, so
# a count below 56, or any block RAM, is a rule-2 finding rather than a cost
# surprise. (2) What does the two-deep flop cache over them actually cost in
# fabric? No ALM prediction is recorded — nothing in this tree has priced a
# structure of this shape. (3) Does the combinational JOIN answer close 150 MHz
# standalone — the 8:1 select on the resolving warp over 2,144 bits of cache,
# into two rpc compares, the outcome select and the jn_next_pc mux, all landing
# on alu_unit's EX3 rank? The pre-named schedule-free remedy is per-warp
# precomputation of the match/live/take predicates, leaving only a narrow 8:1
# select; spend that before raising any schedule question — a stage insertion
# is a user decision, never a silent landing.
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-reconv-stack/run.log'
# Job dir: quartus-vm:~/builds/${P47_JOB:-rtl-reconv-stack}/. Source set hand-synced to
# rtl/synth_probe_reconv_stack.f. Harvest with:
#   ./harvest.sh rtl-reconv-stack reconv_stack reconv_stack/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
# P47_JOB overrides the job dir for a variant round (rtl-reconv-stack-rN), so
# a round never overwrites the harvest it is compared against.
JOB=${P47_JOB:-rtl-reconv-stack}
REV=reconv_stack
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/common/prio_lowest_oh.sv" \
         "${RTL_DIR}/core/reconv_stack.sv" \
         "${RTL_DIR}/synth/probes/reconv_stack/synth_probe_reconv_stack.sv" \
         "${RTL_DIR}/synth/probes/reconv_stack/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
