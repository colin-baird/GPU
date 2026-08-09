#!/usr/bin/env bash
# Run the address-generation FRONT END fit probe (P24 -- `lsu_agen` wired to
# `lsu_addr_fifo` at the global push face, at the shipped shape: a 512-bit beat
# record through a 16 x 512 fifo_ram plus a 44-bit meta record through a
# 4-entry fifo_reg) on the Quartus worker.
# Usage: submit_lsu_agen_fifo.sh [timeout-secs]   (default 2400)
# The pair is measured together because the entry gate and the entry accounting
# are the only cones either half has that the other does not terminate. The
# headline assertions are m10k == 13 (ceil(512/40) width slicing, the P21 rule
# at the identical depth) and dsp == 0 (the adder bank must be carry chains).
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-lsu-agen-fifo/run.log'
# Job dir: quartus-vm:~/builds/rtl-lsu-agen-fifo/. Source set is hand-synced to
# rtl/lsu_agen.f + rtl/lsu_addr_fifo.f. Harvest with:
#   ./harvest.sh rtl-lsu-agen-fifo lsu_agen_fifo lsu_agen_fifo/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-lsu-agen-fifo
REV=lsu_agen_fifo
TIMEOUT=${1:-2400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/fifo_ram.sv" \
         "${RTL_DIR}/common/fifo_reg.sv" \
         "${RTL_DIR}/core/lsu_agen.sv" \
         "${RTL_DIR}/core/lsu_addr_fifo.sv" \
         "${RTL_DIR}/synth/probes/lsu_agen_fifo/synth_probe_lsu_agen_fifo.sv" \
         "${RTL_DIR}/synth/probes/lsu_agen_fifo/setup.tcl" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
