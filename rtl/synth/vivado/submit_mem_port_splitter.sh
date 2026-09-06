#!/usr/bin/env bash
# Submit the mem_port_splitter probe (the per-SM 1:C external-memory port
# splitter, spec §6.8 RTL note) to the Vivado flow on the worker VM.
# Usage: submit_mem_port_splitter.sh [timeout-secs]   (default 3600)
#
# WHAT THIS JOB ANSWERS. The unit's L4 rung, and this unit's L4 is
# VIVADO-ONLY: the splitter exists solely in the multi-SM composition, whose
# declared physical home is the xcku5p (the Cyclone V A6 cannot hold two SMs),
# so no Quartus probe exists and no A6 ledger row moves. The questions are the
# flow's usual two, plus one of its own: (1) does the RTL read, synthesize and
# route under Vivado at all; (2) does the storage land where the wrappers
# steer it -- the four per-channel beat FIFOs are `fifo_ram` over
# `prim_ram_sdp` (`ram_style = block`), so block RAM by intent, with a
# `Synth 8-7186` grep telling us if a shape fell to flops instead; and
# (3) the census of the seam's backward path -- `up_waitrequest` is a
# REGISTERED flop (the input skid's occupancy), so `ch_waitrequest` ->
# `sk_room` now ends on the unit's own registers and the OOC
# unconstrained-endpoint census of a boundary-to-boundary through-path
# should come back EMPTY (it was one path when the stop was combinational).
#
# THE TOP IS mem_port_splitter ITSELF (the soc_top precedent): its boundary is
# already the functional-faces-only set -- an Avalon slave up, NUM_CHANNELS
# Avalon masters + wr_complete down, one idle out -- and OOC mode has no pin
# limit, so no probe wrapper exists and none should.
#
# FILE SET: rtl/mem_port_splitter.f (the canonical list, compile order), read
# directly. No hand-synced copy exists for this probe and none should.
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-mem-port-splitter/run.log'
# Job dir: quartus-vm:~/builds/vv-mem-port-splitter/. Harvest with:
#   ./harvest.sh vv-mem-port-splitter mem_port_splitter mem_port_splitter/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${SPLIT_JOB:-vv-mem-port-splitter}
REV=mem_port_splitter
TOP=mem_port_splitter
TIMEOUT=${1:-3600}

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (package, prim, commons, unit).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/mem_port_splitter.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
