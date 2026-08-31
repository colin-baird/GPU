#!/usr/bin/env bash
# Submit the avl_axi3_bridge probe (the per-channel Avalon->AXI3 protocol
# adapter with clock domain crossing below one mem_port_splitter channel
# plane, spec §5.6.2) to the Vivado flow on the worker VM.
# Usage: submit_avl_axi3_bridge.sh [timeout-secs]   (default 3600)
#
# WHAT THIS JOB ANSWERS. THE PRE-REGISTERED ASSERTION IS THE FAST DOMAIN:
# contract A-I6 claims the axi_clk side of this module is async-FIFO port
# faces and AXI handshake wires and NOTHING else -- the RAW hold ring, the
# admission gates, the address remap and every counter live upstream in the
# SM domain. If that claim is true, 450 MHz on axi_clk closes with room; if
# it is false, this is where a stray fast-domain cone shows up, and the
# report names it. That is the whole reason the job runs at the deployment
# constraint set rather than at any Cyclone V figure -- this unit never
# enters the A6 build, so 150 MHz would be measuring nothing anyone runs it
# at, and rule 7's Quartus authority simply does not reach here.
#
# Beside it, the inference census: the five fifo_async crossings each store
# in one `prim_ram_sdp_dc` carrying `ram_style = "distributed"`, so the whole
# unit's storage must be LUTRAM -- zero block RAM, zero URAM, zero DSP, and a
# nonzero `LUT as Memory` row. Zero LUTRAM WITH `Synth 8-7186` in the
# synthesis log is the wrapper-discipline finding (the attribute ignored, the
# array built from flops), and it is the first thing to grep for.
#
# ELABORATION DEFAULTS, which means SLICE_REMAP = 1 -- the REMAP ARM. This
# fit measures the deployment shape: each command's address extended as
# { slice_base[avl_address[31]], avl_address[28:0] }, so the per-half base
# mux and the wider AXI address path are in the netlist. SLICE_REMAP = 0 (the
# local-harness zero-extend build) is a smaller design and is not measured
# here.
#
# THE TOP IS avl_axi3_bridge ITSELF (the soc_top / mem_port_splitter
# precedent): its boundary is already the functional-faces-only set, and OOC
# mode has no pin limit, so no probe wrapper exists and none should.
#
# FILE SET: rtl/avl_axi3_bridge.f (the canonical list, compile order), read
# directly. No hand-synced copy exists for this probe and none should.
#
# CONSTRAINTS: common/clocks_f2.xdc -- clk 4.000 (250 MHz shell) + axi_clk
# 2.222 (450 MHz HBM port) + the asynchronous group, which is what keeps the
# Gray-pointer and sync_2ff crossings out of WNS. The module's clock ports
# are named `clk` and `axi_clk`, which is that file's stated assumption.
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-avl-axi3-bridge/run.log'
# Job dir: quartus-vm:~/builds/vv-avl-axi3-bridge/. Harvest with:
#   ./harvest.sh vv-avl-axi3-bridge avl_axi3_bridge avl_axi3_bridge/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${BRIDGE_JOB:-vv-avl-axi3-bridge}
REV=avl_axi3_bridge
TOP=avl_axi3_bridge
TIMEOUT=${1:-3600}
VV_XDC=${VV_XDC:-common/clocks_f2.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (package, prim, commons, unit).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/avl_axi3_bridge.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
