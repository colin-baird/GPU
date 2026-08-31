#!/usr/bin/env bash
# Submit the load_bridge probe (the dma_pcis image-load window: an AXI4 write
# slave unpacked onto the broadcast im_*/tl_* load faces; spec §6.7 as revised
# for F2) to the Vivado flow on the worker VM.
# Usage: submit_load_bridge.sh [timeout-secs]   (default 1800)
#
# WHAT THIS JOB ANSWERS. A census probe, same shape as soc_csr's: this unit
# declares NO storage wrapper -- it takes 512-bit dma beats and unpacks each
# into a sequence of word writes on the broadcast load faces, which is a beat
# register, a word counter and a shift/select network. `bram_tile == 0`,
# `lut_mem == 0`, `dsp == 0` is therefore the assertion, and a nonzero row
# means the beat register or the unpack staging inferred a distributed RAM or
# an SRL behind the design's back. Vivado infers SRLs far more readily than
# Quartus infers MLABs -- the whole-SM run absorbed 632 reset-free flop chains
# into SRL16E/SRLC32E -- so `lut_mem` is the row to watch, and a nonzero value
# here is an SRL story before it is a RAM story.
#
# Timing is the deployment shell clock, 4.000 ns = 250 MHz -- the honest
# question for a unit that exists only in the F2 build. Rule 7's Quartus
# authority does not reach it, and no Cyclone V figure would mean anything.
#
# THE TOP IS load_bridge ITSELF: functional-faces-only boundary, OOC has no
# pin limit for the AXI4 write face plus the two broadcast load faces.
#
# FILE SET: rtl/load_bridge.f (the canonical list, compile order).
#
# CONSTRAINTS: common/clocks_shell.xdc (clk at 250 MHz, one domain).
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-load-bridge/run.log'
# Job dir: quartus-vm:~/builds/vv-load-bridge/. Harvest with:
#   ./harvest.sh vv-load-bridge load_bridge load_bridge/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${LDB_JOB:-vv-load-bridge}
REV=load_bridge
TOP=load_bridge
TIMEOUT=${1:-1800}
VV_XDC=${VV_XDC:-common/clocks_shell.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (package, unit).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/load_bridge.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
