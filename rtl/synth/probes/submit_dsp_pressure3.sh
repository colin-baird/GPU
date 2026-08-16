#!/usr/bin/env bash
# Submit the P42 three-consumer composed DSP-pressure fit probe
# (synth_probe_dsp_pressure3: tensor_array + multiply_unit + sfu_unit side by
# side, no wire between them) to the Quartus worker. THE QUESTION: with every
# real DSP consumer present at once — nominal 112 (array fit-alone, P4) + 12
# (multiply, P36) + 2 (SFU, P40) = 126 blocks into a 112-block device — does
# the fitter re-pack the array's 8x8 multiplies further toward its proven
# 86-block floor and absorb both new consumers (dsp <= 112, fitter
# Successful), extending the P37 two-consumer finding to the third and
# closing the budget's standing DSP-headroom debt? Or does the device refuse
# the trio — a failed placement, or dsp == 112 with ALM inflated past the
# members' standalone sum, the fabric-multiply spill signature — in which
# case a geometry decision escalates to the user? Timing is INFORMATIONAL
# here (the composed-probe posture).
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-dsp-pressure3/run.log'
# Job dir: quartus-vm:~/builds/rtl-dsp-pressure3/. Source set hand-synced to
# rtl/synth_probe_dsp_pressure3.f. Harvest with:
#   ./harvest.sh rtl-dsp-pressure3 dsp_pressure3 dsp_pressure3/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-dsp-pressure3
REV=dsp_pressure3
# Generous by construction: this netlist is the P37 pair (5400 s) plus the
# SFU unit, whose 8-M10K + 2-DSP + funnel-fabric netlist alone measured 7200 s
# insufficient at 2400 — and the packing question itself forces the slow
# placement class (a DSP-saturated device the fitter must re-pack). 14400 is
# the tree's largest standing composed budget (P10 tensor_smem_cluster),
# above the members' 12600 s sum.
TIMEOUT=${1:-14400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/prim/prim_mult8_s_p2.sv" \
         "${RTL_DIR}/prim/prim_mult33_s_p3.sv" \
         "${RTL_DIR}/prim/prim_mult18x2_s_p2.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/core/tensor_pe.sv" \
         "${RTL_DIR}/core/tensor_array.sv" \
         "${RTL_DIR}/core/multiply_unit.sv" \
         "${RTL_DIR}/core/sfu_unit.sv" \
         "${RTL_DIR}/synth/probes/dsp_pressure3/synth_probe_dsp_pressure3.sv" \
         "${RTL_DIR}/synth/probes/dsp_pressure3/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
