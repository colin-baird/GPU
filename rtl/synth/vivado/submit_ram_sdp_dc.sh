#!/usr/bin/env bash
# Submit the prim_ram_sdp_dc probe (the dual-clock simple-dual-port RAM
# wrapper: wr_clk write port, rd_clk registered read port -- the storage
# element every `common/fifo_async` crossing is built on, spec §5.6.2) to the
# Vivado flow on the worker VM.
# Usage: submit_ram_sdp_dc.sh [timeout-secs]   (default 1800)
#
# WHAT THIS JOB ANSWERS. This is the wrapper's own fit assertion -- artifact 3
# of the four every rtl/prim/ wrapper owes (rtl/CLAUDE.md rule 2), and it is a
# VIVADO artifact by the wrapper's design: no consumer of it enters the
# single-SM Cyclone V build, so the A6 M10K/DSP ledger is untouched by
# construction and there is no Quartus counterpart to write. The standing
# assertion is one line: `ram_style = "distributed"` must HOLD. Zero block RAM
# tiles, zero URAM, zero DSP, and a nonzero `LUT as Memory` row.
#
# THE FAILURE THIS EXISTS TO CATCH is the one `prim_ram_sdp_be` actually hit
# on the whole-SM run: `Synth 8-7186: attribute ram_style ... is ignored,
# object mem_q[...] is not inferred as ram due to incorrect usage`, and the
# storage silently built from flops -- absent from the mapping tables,
# present only as a runtime register-count warning. Grep the synthesis log
# for `Synth 8-7186` before quoting any other number from this run.
#
# GEOMETRY: elaboration defaults, WIDTH = 256 x DEPTH = 64 -- the fifo_async
# response-path shape the wrapper's own header names, and the largest single
# instance the F2 crossings ask for.
#
# CONSTRAINTS: ram_sdp_dc/clocks.xdc, not common/clocks_f2.xdc -- this module
# names its clock ports `wr_clk` and `rd_clk`, and a create_clock that matches
# no port leaves the domain unclocked rather than failing. Both ports are
# constrained at the FAST deployment period (2.222 ns = 450 MHz) because the
# wrapper is instantiated in both crossing directions; the XDC's header
# carries the reasoning.
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-ram-sdp-dc/run.log'
# Job dir: quartus-vm:~/builds/vv-ram-sdp-dc/. Harvest with:
#   ./harvest.sh vv-ram-sdp-dc ram_sdp_dc ram_sdp_dc/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${RAMDC_JOB:-vv-ram-sdp-dc}
REV=ram_sdp_dc
TOP=prim_ram_sdp_dc
TIMEOUT=${1:-1800}
VV_XDC=${VV_XDC:-ram_sdp_dc/clocks.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (the wrapper alone -- it has no
# members).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/prim_ram_sdp_dc.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
