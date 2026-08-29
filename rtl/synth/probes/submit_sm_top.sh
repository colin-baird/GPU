#!/usr/bin/env bash
# Run the WHOLE-SM fit probe (P48 -- `sm_top`: the full single-SM GPU, every
# unit in the synthesizable tree composed as one node) on the Quartus worker.
# Usage: submit_sm_top.sh [timeout-secs]   (default 28800)
#
# THE DEVICE IS THE LARGEST CYCLONE V, NOT THE PROJECT TARGET. This probe fits
# on the E-series A9 (5CEBA9F31C7: 113,560 ALM / 342 DSP / 1,220 M10K) rather
# than the DE-10 Nano's SE A6 (41,910 / 112 / 557), because the composed SM
# does not fit the A6 before area optimization: the members' own harvests sum
# past 41,910 ALM and, at 126 DSP (112 array + 12 multiply + 2 SFU), past 112
# DSP outright. The A6 therefore cannot answer this probe's questions -- does
# the composition place and route AT ALL as one netlist, what are its real
# composed ALM / M10K / MLAB / DSP totals (the four dispatch shims are priced
# here for the first time), and where does timing land at full scale now that
# the composed-cluster posture's deferral to full-SM integration cashes out.
# Same 28 nm family, same primitives behind every rtl/prim/ wrapper, same
# speed grade 7 (C7 rather than I7: the slow corner is 85 C, not 100 C, so the
# slack reads very slightly optimistic against the project basis). See
# sm_top/setup.tcl for the assignment and sm_top/expected.json for how each
# number is read.
#
# ASSERTION CAVEAT: `fitter_status == Successful` is the ONLY hard gate.
# dsp <= 342 and m10k <= 1220 are the device ceilings, not predictions; the
# predictions (dsp 126, m10k 268, mlab 220, alm 60-70K) are INFORMATIONAL
# `expect` entries, and `worst_setup_slack_ns` is informational on the P27/P31
# effort basis (placement 4.0, routability ALWAYS -- this design is a strict
# superset of P31's).
#
# TIMEOUT: P31 (29.4K ALM on this posture) took 2:20 map / 29 min fit / 5 min
# STA on the worker; this design is ~2x-2.5x that, so the default is 8 h, which
# also covers the larger die's placement.
#
# FILE SET: rtl/sm_top.f, the canonical whole-tree list, is shipped to the job
# dir and setup.tcl populates the project from it (basenames; sources are
# rsync'd flat). No hand-synced synth_probe_*.f exists for this probe and none
# should: it is the one probe whose file set IS the tree.
#
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-sm-top-a9/run.log'
# Job dir: quartus-vm:~/builds/rtl-sm-top-a9/ (distinct from rtl-sm-top-ae,
# the A&E-only screen of 2026-08-22 on the A6). Harvest with:
#   ./harvest.sh rtl-sm-top-a9 sm_top sm_top/expected.json
set -euo pipefail
# RTL_DIR may be overridden so another tree (a worktree at a branch) fits
# through this script; the .f list, the setup file and EXTRA_FILES all come
# from that tree.
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
# JOB, SETUP_TCL and EXTRA_FILES may be overridden from the environment so two shapes of
# the same node can fit IN PARALLEL in distinct job directories (each job dir
# has its own lock, db/ and results/<job>/ target -- neither run can squash
# the other). The setup file is staged into the job dir under the flow's
# fixed name `setup.tcl` whatever its local name is.
JOB=${JOB:-rtl-sm-top-a9}
REV=sm_top
TIMEOUT=${1:-28800}
SETUP_TCL=${SETUP_TCL:-setup.tcl}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a $(grep -v '^#' "${RTL_DIR}/sm_top.f" | grep . \
             | sed "s|^|${RTL_DIR}/|" | tr '\n' ' ') \
         "${RTL_DIR}/sm_top.f" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/sm_top/report_paths_c7.tcl" \
         quartus-vm:builds/${JOB}/
rsync -a "${RTL_DIR}/synth/probes/sm_top/${SETUP_TCL}" quartus-vm:builds/${JOB}/setup.tcl
# EXTRA_FILES: probe-only sources a setup variant adds beyond sm_top.f (the
# synthesis-top wrapper sm_top_synth.sv for setup_noobs.tcl), space-separated
# paths relative to synth/probes/sm_top/.
for f in ${EXTRA_FILES:-}; do
    rsync -a "${RTL_DIR}/synth/probes/sm_top/${f}" quartus-vm:builds/${JOB}/
done
# The paths pass runs the C7-corner variant (this device has no 100 C / -40 C
# models), so the flow body is spelled out rather than delegated to
# probe_launch's report_paths.tcl default.
probe_launch_cmd "${JOB}" "${REV}" "${TIMEOUT}" \
    "quartus_sh -t setup.tcl && quartus_map ${REV} && quartus_fit ${REV} ${PROBE_PAR} && quartus_sta ${REV} ${PROBE_PAR} && quartus_sta -t report_paths_c7.tcl ${REV}"
