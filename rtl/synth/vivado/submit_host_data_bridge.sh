#!/usr/bin/env bash
# Submit the host_data_bridge probe (the HBM data window: AXI4-512 host slave
# in the shell domain, AXI3-256 master in the HBM port domain, with the
# 512-byte burst chopper; spec §6.7 as revised for F2, §6.8's shared address
# space) to the Vivado flow on the worker VM.
# Usage: submit_host_data_bridge.sh [timeout-secs]   (default 3600)
#
# WHAT THIS JOB ANSWERS. The same two-clock question the avl_axi3_bridge job
# asks, on the other unit that spans the seam -- but with a weaker prior. The
# bridge's A-I6 pins its fast side to FIFO faces and handshake wires only;
# this window puts its BURST CHOPPER in the fast domain (the sub-burst state
# machine, the beat counters, the 512-byte-boundary arithmetic), so 450 MHz
# on axi_clk is a genuine question here rather than a claim being checked.
# Both domains are read, and the domain that fails, if one does, is the
# finding. The deployment periods are the honest constraint for this unit
# because it never enters the Cyclone V build; rule 7's Quartus authority
# does not reach it.
#
# The inference census is the same rule: the four fifo_async crossings (cmd,
# W, R, B-summary) each store in one `prim_ram_sdp_dc` carrying
# `ram_style = "distributed"`, so the unit's storage must be LUTRAM -- zero
# block RAM, zero URAM, zero DSP, nonzero `LUT as Memory`. Zero LUTRAM WITH
# `Synth 8-7186` in the log is the wrapper-discipline finding, and it is the
# first thing to grep for.
#
# THE TOP IS host_data_bridge ITSELF: functional-faces-only boundary, OOC has
# no pin limit, so no probe wrapper exists and none should.
#
# FILE SET: rtl/host_data_bridge.f (the canonical list, compile order), read
# directly.
#
# CONSTRAINTS: common/clocks_f2.xdc -- clk 4.000 (250 MHz shell) + axi_clk
# 2.222 (450 MHz HBM port) + the asynchronous group. The module's clock ports
# are named `clk` and `axi_clk`, that file's stated assumption.
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-host-data-bridge/run.log'
# Job dir: quartus-vm:~/builds/vv-host-data-bridge/. Harvest with:
#   ./harvest.sh vv-host-data-bridge host_data_bridge host_data_bridge/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${HDB_JOB:-vv-host-data-bridge}
REV=host_data_bridge
TOP=host_data_bridge
TIMEOUT=${1:-3600}
VV_XDC=${VV_XDC:-common/clocks_f2.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (package, prim, commons, unit).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/host_data_bridge.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
