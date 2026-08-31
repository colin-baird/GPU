#!/usr/bin/env bash
# Submit the MULTI-SM probe (`soc_top`: NUM_SMS = 2 complete sm_top instances,
# one mem_port_splitter per SM behind per-channel Avalon port planes, and the
# grid-barrier sync node, spec §6.8) to the Vivado flow on the worker VM.
# Usage: submit_soc_top.sh [timeout-secs]   (default 28800)
#
# WHAT THIS JOB ANSWERS. Whether the 2-SM machine places and routes on the
# xcku5p at ~78 % LUT utilization — the multi-SM tree's declared physical
# home (the A6 cannot hold two SMs; rule 7's posture is amended for this one
# top by user decision, /UNTESTED.md) — and the resource census: every
# SM-INTERNAL row should read as exactly twice the single-SM harvest
# (282 -> 564 DSP48E2, ~85K LUT doubled), and the delta on top is the two
# splitters' own cost — a BRAM row above the bare 2x131 = 262 tiles (eight
# 48x256 fifo_ram beat queues at 4 RAMB36 each = 32 tiles, measured exact in
# round 3 against the V4 standalone probe; see mem_port_splitter/expected.json)
# plus their skid/presenter flops and the sync node's handful. An SM-internal row that is not 2x its sm_top
# counterpart means the second instance elaborated differently, which is a
# finding; the splitter delta is the thing this round censuses. Timing at the
# campaign's 3.2 ns over-constraint is INFORMATIONAL — read by endpoint
# family + count against the single-SM round, never closed here.
#
# THE TOP IS soc_top ITSELF. Unlike sm_top (whose probe wrapper exists to
# drop the observability group), soc_top's boundary is already the
# functional-faces-only set, so no wrapper is read.
#
# FILE SET: rtl/soc_top.f (sm_top.f verbatim plus core/soc_top.sv), read
# directly. No hand-synced copy exists for this probe and none should.
#
# TIMEOUT / RAM: the single-SM job took 24 min wall at 2 threads; this one is
# 2x the logic under JIT Rosetta, and worker doc rule V1 stands —
# VIVADO_THREADS defaults to 1 (synthesis forks ~4 GB helpers per thread),
# and it must never launch beside a whole-SM Quartus fit. 8 h covers it.
#
# Asynchrony is LOCAL and this job outlives an agent's Bash call (10-minute
# cap; a killed pty holder hangs up the remote flow), so launch it DETACHED:
#   setsid nohup ./submit_soc_top.sh > <scratchpad>/vv-soc-top.log 2>&1 < /dev/null &
# Poll with ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-soc-top/run.log'
# Job dir: quartus-vm:~/builds/vv-soc-top/. Harvest with:
#   ./harvest.sh vv-soc-top soc_top soc_top/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${SOC_JOB:-vv-soc-top}
REV=soc_top
TOP=soc_top
TIMEOUT=${1:-28800}
: "${VIVADO_THREADS:=1}"; export VIVADO_THREADS
# The campaign clock by default (header): timing informational, ranking real.
VV_XDC=${VV_XDC:-soc_top/fmax.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (packages, prim, common, core).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/soc_top.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
