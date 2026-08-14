#!/usr/bin/env bash
# Submit the P38 divide-unit fit probe (synth_probe_divide_unit) to the
# Quartus worker. THE QUESTION: what does the first warp-wide serial
# datapath actually cost in fabric — 32 restoring-divider lanes (34-bit
# trial subtract + two conditional negates + cursor select each) — does the
# 1,064 x 32 fifo_mlab completion FIFO map to EXACTLY 54 MLABs with the
# deadline rail staying in flops (0 M10K / 0 DSP), and does the unit close
# 150 MHz standalone with the completion path's two serial carry chains
# (trial subtract then sign-restore negate) inside one cycle? (If red on
# that family: the pre-named remedy is the parallel D-R' / 0-R' / R'-D
# three-adder select, schedule-free; a red that survives it is a stage
# question — user authorization required, never a silent landing.)
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-divide-unit/run.log'
# Job dir: quartus-vm:~/builds/rtl-divide-unit/. Source set hand-synced to
# rtl/synth_probe_divide_unit.f. Harvest with:
#   ./harvest.sh rtl-divide-unit divide_unit divide_unit/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-divide-unit
REV=divide_unit
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_mlab.sv" \
         "${RTL_DIR}/common/fifo_mlab.sv" \
         "${RTL_DIR}/core/divide_unit.sv" \
         "${RTL_DIR}/synth/probes/divide_unit/synth_probe_divide_unit.sv" \
         "${RTL_DIR}/synth/probes/divide_unit/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
