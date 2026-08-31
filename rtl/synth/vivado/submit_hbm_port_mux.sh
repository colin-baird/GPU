#!/usr/bin/env bash
# Submit the hbm_port_mux probe (the 2:1 AXI3 owner mux on the HBM
# pseudo-channel port that SM 0 channel 0 shares with the host data window;
# spec §5.6.2, §6.7 at soc scope) to the Vivado flow on the worker VM.
# Usage: submit_hbm_port_mux.sh [timeout-secs]   (default 1800)
#
# WHAT THIS JOB ANSWERS. This unit lives ENTIRELY in the fast domain, so its
# constraint is one clock -- axi_clk at 2.222 ns (450 MHz) -- and there is no
# clock group to declare: its two asynchronous inputs (`bridge_idle`,
# `host_port_idle`, both SM/shell-domain registered levels) reach it through
# the `sync_2ff` pair inside the module, which IS their timing contract, and
# under OOC they are unconstrained boundary ports already out of WNS. The
# composed cl_core fit is where they become real crossings.
#
# The interesting row is not the slack -- a 2:1 AXI3 owner mux on a -2 part
# meeting 450 MHz is not news. It is the census: this node is muxes, one
# owner register, two counters' worth of face-quiet decode and two
# synchronizers, so NOTHING SHOULD INFER. Zero block RAM, zero URAM, zero
# DSP, zero LUTRAM/SRL. Any nonzero row is storage or arithmetic the design
# never asked for -- exactly the question rule 2 exists to police, asked of a
# second front end.
#
# THE TOP IS hbm_port_mux ITSELF: functional-faces-only boundary, OOC has no
# pin limit for its two AXI3 slave faces plus the master face.
#
# FILE SET: rtl/hbm_port_mux.f (the canonical list, compile order).
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-hbm-port-mux/run.log'
# Job dir: quartus-vm:~/builds/vv-hbm-port-mux/. Harvest with:
#   ./harvest.sh vv-hbm-port-mux hbm_port_mux hbm_port_mux/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${MUX_JOB:-vv-hbm-port-mux}
REV=hbm_port_mux
TOP=hbm_port_mux
TIMEOUT=${1:-1800}
VV_XDC=${VV_XDC:-hbm_port_mux/clocks.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (package, common, unit).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/hbm_port_mux.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
