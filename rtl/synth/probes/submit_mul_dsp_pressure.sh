#!/usr/bin/env bash
# Submit the P37 composed DSP-pressure fit probe (synth_probe_mul_dsp_pressure:
# tensor_array + multiply_unit side by side) to the Quartus worker. THE
# QUESTION: with the array fit-alone at 112/112 DSP, does adding the
# multiply unit's ~8-block demand make the fitter re-pack the array's 8x8
# multiplies denser (dsp <= 112, fitter Successful) — the budget's standing
# DSP-headroom re-check — or does the device refuse the pair (a geometry
# decision that escalates to the user)? Timing is INFORMATIONAL here.
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-mul-dsp-pressure/run.log'
# Job dir: quartus-vm:~/builds/rtl-mul-dsp-pressure/. Source set hand-synced
# to rtl/synth_probe_mul_dsp_pressure.f. Harvest with:
#   ./harvest.sh rtl-mul-dsp-pressure mul_dsp_pressure mul_dsp_pressure/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-mul-dsp-pressure
REV=mul_dsp_pressure
TIMEOUT=${1:-5400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/prim/prim_mult8_s_p2.sv" \
         "${RTL_DIR}/prim/prim_mult33_s_p2.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/core/tensor_pe.sv" \
         "${RTL_DIR}/core/tensor_array.sv" \
         "${RTL_DIR}/core/multiply_unit.sv" \
         "${RTL_DIR}/synth/probes/mul_dsp_pressure/synth_probe_mul_dsp_pressure.sv" \
         "${RTL_DIR}/synth/probes/mul_dsp_pressure/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
