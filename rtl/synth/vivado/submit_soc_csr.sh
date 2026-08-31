#!/usr/bin/env bash
# Submit the soc_csr probe (the soc-scope host control plane: AXI4-Lite CSR
# file, launch FSM, the §6.5 all-SMs-DONE join, first-fault latch, the
# quiesce-gated §6.6 reset; spec §6.1-6.6 at soc scope) to the Vivado flow on
# the worker VM.
# Usage: submit_soc_csr.sh [timeout-secs]   (default 1800)
#
# WHAT THIS JOB ANSWERS. A CENSUS PROBE first and a timing probe second. The
# control plane declares NO storage wrapper -- its CSR file is a set of named
# registers, its launch FSM a state register, its join a per-SM done vector,
# its quiesce a timeout counter. So the assertion is that all three storage /
# arithmetic rows read ZERO: `bram_tile == 0`, `lut_mem == 0`, `dsp == 0`.
# Any nonzero row is inference BEHIND THE DESIGN'S BACK -- most plausibly the
# per-SM base/limit slice-register file or an argument array collapsing into
# a distributed RAM the way `tensor_pe`'s two-entry weight slot did on the
# whole-SM run, which is storage outside a wrapper by rule 2's letter. That
# is the finding this job is for.
#
# Timing is the deployment shell clock, 4.000 ns = 250 MHz, and it is the
# honest question rather than the A6's 150 MHz: this unit exists only in the
# F2 build, so rule 7's Quartus authority does not reach it and no Cyclone V
# number would mean anything here.
#
# THE TOP IS soc_csr ITSELF: functional-faces-only boundary, OOC has no pin
# limit for its AXI4-Lite face plus the per-SM control/observation vectors.
#
# FILE SET: rtl/soc_csr.f (the canonical list, compile order).
#
# CONSTRAINTS: common/clocks_shell.xdc (clk at 250 MHz, one domain).
#
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -3 builds/vv-soc-csr/run.log'
# Job dir: quartus-vm:~/builds/vv-soc-csr/. Harvest with:
#   ./harvest.sh vv-soc-csr soc_csr soc_csr/expected.json
set -euo pipefail
RTL_DIR=${RTL_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}
JOB=${CSR_JOB:-vv-soc-csr}
REV=soc_csr
TOP=soc_csr
TIMEOUT=${1:-1800}
VV_XDC=${VV_XDC:-common/clocks_shell.xdc}; export VV_XDC

. "$(dirname "$0")/submit_common.sh"

vv_check_worker
vv_refuse_if_locked "${JOB}"

# The canonical list IS the compile order (packages, common, unit).
mapfile -t SOURCES < <(vv_sources_from_f "${RTL_DIR}/soc_csr.f")
vv_stage "${JOB}" "${SOURCES[@]}"

vv_launch "${JOB}" "${REV}" "${TOP}" "${TIMEOUT}"
