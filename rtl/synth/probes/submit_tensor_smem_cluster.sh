#!/usr/bin/env bash
# Run the tensor_smem_cluster fit probe on the Quartus worker.
# Usage: submit_tensor_smem_cluster.sh [timeout-secs]   (default 14400)
# The default timeout is the longest of any probe: this is the whole tensor
# cluster (256 PEs over 112 DSP blocks + 54 M10K + the orchestrator) plus the
# whole scratchpad (32 M10K + ~11.5 K FF), at full fitter effort.
# This script BLOCKS for the whole flow by design (resources/
# quartus_synthesis_worker.md rule 2: foreground ssh + remote timeout, never
# nohup-and-poll). Make it asynchronous LOCALLY -- run it as a background Bash
# task -- and poll with:
#   ssh quartus-vm 'tail -2 builds/rtl-tensor-smem-cluster/run.log'
# Job dir: quartus-vm:~/builds/rtl-tensor-smem-cluster/. Source set is
# hand-synced to rtl/synth_probe_tensor_smem_cluster.f. Harvest with:
#   ./harvest.sh rtl-tensor-smem-cluster tensor_smem_cluster \
#       tensor_smem_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-tensor-smem-cluster
REV=tensor_smem_cluster
TIMEOUT=${1:-14400}

ssh -o BatchMode=yes -o ConnectTimeout=10 quartus-vm 'quartus_sh --version' >/dev/null \
    || { echo "worker unavailable - log SYNTH-PENDING and move on"; exit 2; }

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/tensor_pkg.sv" \
         "${RTL_DIR}/core/smem_pkg.sv" \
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
         "${RTL_DIR}/core/smem_bank_array.sv" \
         "${RTL_DIR}/core/smem_conflict_drain.sv" \
         "${RTL_DIR}/core/smem_unit.sv" \
         "${RTL_DIR}/core/tensor_smem_cluster.sv" \
         "${RTL_DIR}/synth/probes/tensor_smem_cluster/synth_probe_tensor_smem_cluster.sv" \
         "${RTL_DIR}/synth/probes/tensor_smem_cluster/setup.tcl" \
         "${RTL_DIR}/synth/probes/tensor_smem_cluster/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
echo "job ${JOB} started (rev ${REV}, timeout ${TIMEOUT}s)"
ssh quartus-vm "cd builds/${JOB} && timeout -k 30 ${TIMEOUT} sh -c \
    'quartus_sh -t setup.tcl && quartus_map ${REV} && quartus_fit ${REV} && quartus_sta ${REV} \
     && quartus_sta -t report_paths.tcl ${REV}' \
    > run.log 2>&1"
echo "job ${JOB} finished (rev ${REV}) - harvest with harvest.sh"
