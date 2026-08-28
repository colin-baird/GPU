#!/usr/bin/env bash
# Submit the P40 SFU-unit fit probe (synth_probe_sfu_unit) to the Quartus
# worker. THE QUESTION: does the unified-funnel evaluator map and close —
# do the 2 per-lane 1024x32 segment-table copies land as exactly 8 M10K with
# no LUTRAM anywhere (the 16 descriptors are a deliberate flop file, and the
# spec's shared true-dual-port BRAM cannot map at this width), does each
# lane's interpolation take exactly ONE variable-precision DSP block via the
# sum-of-two wrapper, and does the deepest cone — the S1 normalize funnel
# (64-bit variable shift -> masks -> half-index OR -> table-base add -> raw
# mux) with the unregistered M10K read path behind it — close 150 MHz
# standalone at the D1-D3 baseline shape? (Watch classes W1-W8 and the
# ordered remedies are pre-registered in expected.json; schedule-free
# remedies come first, and the stage insertions beyond them are
# pre-authorized under the campaign's standing decision — each one lands in
# the unit's DIVERGENCE LEDGER, never silently.)
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-sfu-unit/run.log'
# Job dir: quartus-vm:~/builds/rtl-sfu-unit/. Source set hand-synced to
# rtl/synth_probe_sfu_unit.f. Harvest with:
#   ./harvest.sh rtl-sfu-unit sfu_unit sfu_unit/expected.json
set -euo pipefail
# RTL_DIR and JOB may be overridden from the environment so a second tree
# (a worktree at another commit — the same-tree A/B baseline the area
# playbook requires) fits IN PARALLEL in its own job directory.
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${JOB:-rtl-sfu-unit}
REV=sfu_unit
# 2400 (the leaf-unit default) is measured insufficient for this DUT: the
# 8-M10K + 2-DSP + funnel-fabric netlist plus the P35-idiom harness spent
# ~16 min in placement alone and timed out mid-routing on the first launch.
TIMEOUT=${1:-7200}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/prim/prim_mult18x2_s_p2.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/core/sfu_unit.sv" \
         "${RTL_DIR}/synth/probes/sfu_unit/synth_probe_sfu_unit.sv" \
         "${RTL_DIR}/synth/probes/sfu_unit/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
