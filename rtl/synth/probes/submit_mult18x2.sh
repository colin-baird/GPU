#!/usr/bin/env bash
# Submit the P41 prim_mult18x2_s_p2 wrapper fit assertion
# (synth_probe_mult18x2) to the Quartus worker. THE QUESTION: does a signed
# sum-of-two-18x18 map to exactly ONE Cyclone V variable-precision DSP block
# — the block's internal adder summing both products — with the operand bank
# absorbed into the DSP input registers and the product-sum bank into its
# output register bank, closing 150 MHz with ~0 ALM of its own? (dsp == 2
# means the sum decomposed and every consumer reprices at 2 blocks per lane;
# a red path from the DSP into the capture rank means the output register was
# retimed into the block as partial registers, the measured 33x33 behaviour
# at this width. Either way the pre-named remedy is a third fabric register
# bank on the wrapper — a +1-latency change, a schedule question for its
# parents, never a silent landing.)
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-mult18x2/run.log'
# Job dir: quartus-vm:~/builds/rtl-mult18x2/. Source set hand-synced to
# rtl/synth_probe_mult18x2.f. Harvest with:
#   ./harvest.sh rtl-mult18x2 mult18x2 mult18x2/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-mult18x2
REV=mult18x2
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/prim/prim_mult18x2_s_p2.sv" \
         "${RTL_DIR}/synth/probes/mult18x2/synth_probe_mult18x2.sv" \
         "${RTL_DIR}/synth/probes/mult18x2/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
