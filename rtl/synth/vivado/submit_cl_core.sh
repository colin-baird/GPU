#!/usr/bin/env bash
# Submit the CL-CORE probe (`cl_core`: the whole F2 custom logic -- soc_csr +
# load_router + load_bridge + host_data_bridge + hbm_port_mux + soc_top +
# one avl_axi3_bridge per (SM, channel); spec §5.6.2, §6.1-6.8 at soc scope,
# resources/aws_f2_target.md for the platform it plugs into) to the Vivado
# flow on the worker VM.
# Usage: submit_cl_core.sh [timeout-secs]   (default 28800)
#
# WHAT THIS JOB ANSWERS. The headline of the F2 fit campaign, and the only
# one that asks a composed question: does the entire custom logic read,
# synthesize, place and route as one netlist on the xcku5p -- the multi-SM
# tree's declared physical home -- with the deployment constraint set in
# force. `impl_status == Successful` is the HARD GATE; at soc_top's measured
# 83.5 % LUT plus the control plane, the two dma_pcis windows and the eight
# per-channel bridges on top, routability is the risk, not logic.
#
# THE CENSUS IS THE OTHER HALF, and it is a differential one: every
# SM-internal row must still read as its `vv-soc-top` (round 3, the splitter
# shape) harvest, and the DELTA on top is the F2 apparatus -- the control
# plane and the two windows in fabric, and the 44 fifo_async crossings
# (8 avl_axi3_bridge x 5, plus host_data_bridge's 4) in LUTRAM, since every
# one stores in a `prim_ram_sdp_dc` carrying `ram_style = "distributed"`. A
# BRAM row above soc_top's 294 means a crossing missed LUTRAM; grep the
# synthesis log for `Synth 8-7186` first if it does.
#
# TIMING IS INFORMATIONAL, the soc_top precedent's posture: read by endpoint
# family and count, never closed here. Two clocks now, so read them
# SEPARATELY -- `<rev>.metrics.txt` carries the worst path across both
# domains and names only the first clock, so the per-domain rows come from
# the clock summary in `<rev>.timing.rpt`. The axi_clk row is the one worth
# quoting: it is the composed form of the question the two bridge probes ask
# in isolation, and it is where a fast-domain cone that survives OOC would
# first meet real placement distance.
#
# THE TOP IS cl_core ITSELF (the soc_top precedent): its boundary is already
# the shell-facing set -- the AXI4-Lite control face, the dma_pcis face and
# the NUM_SMS x NUM_CHANNELS AXI3 master planes -- so no wrapper is read.
# Defaults mean NUM_SMS = 2, the validated build.
#
# FILE SET: rtl/cl_core.f (soc_top.f verbatim plus the F2 memory-path
# members, the control plane, the two windows with their router, the shared
# port mux and the top), read directly.
#
# CONSTRAINTS: common/clocks_f2.xdc -- clk 4.000 (250 MHz, the shell's
# clk_main_a0) + axi_clk 2.222 (450 MHz, the HBM port domain) + the
# asynchronous group, which is what keeps the 44 crossings' Gray pointers and
# the sync_2ff levels out of WNS. The top's clock ports are named `clk` and
# `axi_clk`, that file's stated assumption.
#
# TIMEOUT / RAM: soc_top took ~3 h wall at 1 thread; this is that plus the
# F2 apparatus, and worker doc rule V1 stands -- VIVADO_THREADS defaults to 1
# (synthesis forks ~4 GB helper processes per thread), and it must never
# launch beside a whole-SM Quartus fit. 8 h covers it.
#
# Asynchrony is LOCAL and this job outlives an agent's Bash call (the harness
# caps one at 10 minutes, and a killed pty holder hangs up the remote flow),
# so launch it DETACHED:
#   setsid nohup ./submit_cl_core.sh > <scratchpad>/vv-cl-core.log 2>&1 < /dev/null &
# Poll with ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-cl-core/run.log'
# Job dir: quartus-vm:~/builds/vv-cl-core/. Harvest with:
#   ./harvest.sh vv-cl-core cl_core cl_core/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${CL_JOB:-vv-cl-core}
REV=cl_core
TOP=cl_core
TIMEOUT=${1:-28800}
: "${VIVADO_THREADS:=1}"; export VIVADO_THREADS
VV_XDC=${VV_XDC:-common/clocks_f2.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (packages, prim, common, core).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/cl_core.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
