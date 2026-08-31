#!/usr/bin/env bash
# Submit the load_router probe (the dma_pcis window demux: the image-load
# window vs the 16 GB HBM data window, one outstanding transaction across the
# face; spec §6.7 as revised for F2) to the Vivado flow on the worker VM.
# Usage: submit_load_router.sh [timeout-secs]   (default 1800)
#
# WHAT THIS JOB ANSWERS. The smallest probe in the set, and a pure census one:
# the unit is steering with no members at all -- its own .f list is one file.
# One window-select bit picks a downstream port, an outstanding-transaction
# register holds the choice across the burst, and the payload is wires. So
# `bram_tile == 0`, `lut_mem == 0`, `dsp == 0`, and a nonzero row means a
# 512-bit payload path was registered into something the design never asked
# for -- an SRL absorption of a reset-free stage being the likeliest form
# under Vivado (the whole-SM run's standing finding).
#
# Timing is the deployment shell clock, 4.000 ns = 250 MHz -- the honest
# question for a unit that exists only in the F2 build; rule 7's Quartus
# authority does not reach it.
#
# THE TOP IS load_router ITSELF: functional-faces-only boundary, OOC has no
# pin limit for its one upstream AXI4 face plus two downstream ones.
#
# FILE SET: rtl/load_router.f (the canonical list -- one file, no members).
#
# CONSTRAINTS: common/clocks_shell.xdc (clk at 250 MHz, one domain).
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-load-router/run.log'
# Job dir: quartus-vm:~/builds/vv-load-router/. Harvest with:
#   ./harvest.sh vv-load-router load_router load_router/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${LDR_JOB:-vv-load-router}
REV=load_router
TOP=load_router
TIMEOUT=${1:-1800}
VV_XDC=${VV_XDC:-common/clocks_shell.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (the unit alone -- pure steering,
# no members).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/load_router.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
