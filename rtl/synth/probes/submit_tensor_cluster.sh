#!/usr/bin/env bash
# Run the tensor_core_cluster fit probe on the Quartus worker.
# Usage: submit_tensor_cluster.sh [timeout-secs]   (default 10800)
# The default timeout is longer than the per-unit probes': this is the whole
# tensor cluster (256 PEs over 112 DSP blocks + 54 M10K + the orchestrator),
# and the tensor_array fit alone runs for well over an hour on this worker.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2, via submit_common.sh: pty-holding ssh +
# remote timeout under a per-job flock -- a second submission against this job
# while it runs is refused, never a silent same-dir collision). Make it
# asynchronous LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-tensor-cluster/run.log'
# Job dir: quartus-vm:~/builds/rtl-tensor-cluster/. Source set is hand-synced to
# rtl/synth_probe_tensor_cluster.f. Harvest with:
#   ./harvest.sh rtl-tensor-cluster tensor_cluster tensor_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-tensor-cluster
REV=tensor_cluster
TIMEOUT=${1:-10800}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/prim/prim_mult8_s_p2.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/pipe_delay.sv" \
         "${RTL_DIR}/common/fifo_reg.sv" \
         "${RTL_DIR}/common/fifo_ram.sv" \
         "${RTL_DIR}/core/tensor_pe.sv" \
         "${RTL_DIR}/core/tensor_array.sv" \
         "${RTL_DIR}/core/tensor_mem.sv" \
         "${RTL_DIR}/core/tensor_cmd_fe.sv" \
         "${RTL_DIR}/core/tensor_stage.sv" \
         "${RTL_DIR}/core/tensor_seq.sv" \
         "${RTL_DIR}/core/tensor_drain.sv" \
         "${RTL_DIR}/core/tensor_core_cluster.sv" \
         "${RTL_DIR}/synth/probes/tensor_cluster/synth_probe_tensor_cluster.sv" \
         "${RTL_DIR}/synth/probes/tensor_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/tensor_cluster/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
