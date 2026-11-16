#!/usr/bin/env bash
# Submit the WHOLE-SM probe (`sm_top_synth`: the full single-SM GPU, every unit
# in the synthesizable tree composed as one node, with its observability-only
# outputs left unconnected) to the VIVADO flow on the worker VM.
# Usage: submit_sm_top.sh [timeout-secs]   (default 28800)
#
# WHAT THIS JOB ANSWERS. The Quartus whole-SM probe (synth/probes/sm_top/, P48)
# has 20 rounds of history on the largest Cyclone V and does not route there;
# the routing campaign's levers -- pinned relay read sets, kept buffers, global
# promotions, effort knobs -- live in that probe's setup_*.tcl files and in
# Quartus-only attributes, none of which this flow reads. This job takes the
# CLEAN tree (rtl/sm_top.f, the canonical list, exactly as the Verilator gates
# compile it) to a Kintex UltraScale+ part where routability is not the
# binding constraint, and asks: does the composition read, synthesize, place
# and route AT ALL under a second toolchain, and where does each rtl/prim/
# wrapper land -- block RAM, LUTRAM, DSP48E2 -- now that every wrapper carries
# a Xilinx attribute beside its Quartus one. `impl_status == Successful` is the
# one hard gate; the storage/DSP rows are the inference census.
#
# WHAT IT DOES NOT ANSWER: placement on the F2's VU47P (SLR crossings, the
# shell's floorplan slice, slice occupancy at the deployed SM count) -- the
# xcku5p is a stand-in part (rtl/CLAUDE.md rule 7) -- and anything about the
# shelved Cyclone V target, whose resource rows do not convert.
#
# THE TOP IS THE FUNCTIONAL BOUNDARY. `sm_top_synth` (read from
# synth/probes/sm_top/, unforked) keeps the launch/load/Avalon/status/panic
# faces and drops the observability group, the same boundary the Quartus
# probe's no-observability setup fits. Under out-of-context synthesis the
# dropped ports would have cost nothing here (no buffers, no virtual-pin
# cells), so the choice is about measuring the same netlist, not about area.
#
# FILE SET: rtl/sm_top.f, the canonical whole-tree list, is read here directly
# (non-comment lines, in the list's order -- packages first) plus the wrapper.
# No hand-synced copy exists for this probe and none should.
#
# TIMEOUT: the ALU probe (~11K ALM under Quartus) took 4.5 min at 8 threads;
# the SM is ~7x that in logic plus 268 M10K and 126 DSP under Quartus, and the
# whole flow runs under JIT Rosetta. 8 h is the Quartus whole-SM default and
# covers it (the first routed round took 24 min at 2 threads). RAM (worker doc
# rule V1): synthesis forks ~4 GB helper processes, one per thread up to four
# -- 8 threads OOM-killed the VM, 2 threads ran as three processes at 12 GB --
# so THIS SCRIPT DEFAULTS VIVADO_THREADS TO 1 (set it explicitly to override),
# and it must never launch beside a whole-SM Quartus fit.
#
# Asynchrony is LOCAL, and this job outlives an agent's foreground/background
# Bash call (10-minute cap; a killed pty holder hangs up the remote flow), so
# launch it DETACHED:
#   setsid nohup ./submit_sm_top.sh > <scratchpad>/vv-sm-top.log 2>&1 < /dev/null &
# Poll with ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-sm-top/run.log'
# Job dir: quartus-vm:~/builds/vv-sm-top/. Harvest with:
#   ./harvest.sh vv-sm-top sm_top sm_top/expected.json
set -euo pipefail
# RTL_DIR may be overridden so another tree (a worktree at a branch) fits
# through this script; the .f list and the wrapper both come from that tree.
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${SM_JOB:-vv-sm-top}
REV=sm_top
TOP=sm_top_synth
TIMEOUT=${1:-28800}
: "${VIVADO_THREADS:=1}"; export VIVADO_THREADS

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (packages, prim, common, core).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/sm_top.f")
vv_stage "${JOB}" \
    "${SOURCES[@]}" \
    "${RTL_DIR}/synth/probes/sm_top/sm_top_synth.sv"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
