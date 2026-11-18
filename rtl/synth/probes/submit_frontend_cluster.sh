#!/usr/bin/env bash
# Submit the P46 FRONT-END fit probe (synth_probe_frontend_cluster:
# fetch_unit + instr_mem + decode_cluster, wires only) to the Quartus worker.
# THE QUESTION, in three parts: (a) STORAGE as an exact RULE -- m10k == 7,
# mlab == 0, dsp == 0 -- where the seven blocks are the instruction image ALONE
# (2048 x 32 = 65,536 bits; at 2,048 words the M10K's simple-dual-port mode is
# x5, so the fitter slices the array by WIDTH: ceil(32 / 5) = 7), so fewer
# means the image did not map and more means something else inferred memory
# behind the design's back -- the address file, the decode rank, the pending
# slot and the buffers are all fabric by construction -- either way a rule-2
# violation and a RED gate; (b) TIMING as a HARD gate -- worst_setup_slack_ns
# >= 0 at 150 MHz on the leaf-unit policy, standard effort, --parallel=1 --
# which the front end's timing-closure campaign CLOSED (+0.067 / +0.130 with
# no negative pair at either corner; the round ledger is in expected.json),
# so a re-fit answers whether a change
# to any member kept it closed and, if not, which family reopened; (c) the
# FABRIC PRICE of the composed front end, read PER ENTITY so the fetch half,
# the decode map and the buffers separate. The expectations and the reading
# of a negative are in expected.json.
# P46_JOB picks the job directory (a variant round fits beside the mainline
# job rather than over it); SETUP_TCL picks a variant project setup from
# frontend_cluster/ (setup_effort.tcl is the raised-effort placement
# datapoint -- not the gate's basis):
#   P46_JOB=rtl-frontend-cluster-rN SETUP_TCL=setup_effort.tcl ./submit_frontend_cluster.sh
# Asynchrony is LOCAL: run this as a background task; poll with
# ./worker_status.sh or: ssh quartus-vm 'tail -2 builds/rtl-frontend-cluster/run.log'
# Poll AND harvest from within a SINGLE ssh session (the worker's observed
# session-consistency anomaly: a second session can report a flow complete
# while the fit is still writing db/, and harvesting on that reading destroys
# the run).
# Job dir: quartus-vm:~/builds/rtl-frontend-cluster/. Source set hand-synced
# to rtl/synth_probe_frontend_cluster.f. Harvest with:
#   ./harvest.sh rtl-frontend-cluster frontend_cluster frontend_cluster/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=${P46_JOB:-rtl-frontend-cluster}
SETUP_TCL=${SETUP_TCL:-setup.tcl}
REV=frontend_cluster
TIMEOUT=${1:-5400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/dispatch_pkg.sv" \
         "${RTL_DIR}/core/issue_pkg.sv" \
         "${RTL_DIR}/core/rv_pkg.sv" \
         "${RTL_DIR}/prim/prim_ram_sdp.sv" \
         "${RTL_DIR}/common/rr_ptr.sv" \
         "${RTL_DIR}/core/fetch_unit.sv" \
         "${RTL_DIR}/core/instr_mem.sv" \
         "${RTL_DIR}/core/decode_unit.sv" \
         "${RTL_DIR}/core/instr_buffer.sv" \
         "${RTL_DIR}/core/decode_cluster.sv" \
         "${RTL_DIR}/core/frontend_cluster.sv" \
         "${RTL_DIR}/synth/probes/frontend_cluster/synth_probe_frontend_cluster.sv" \
         "${RTL_DIR}/synth/probes/common/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
rsync -a "${RTL_DIR}/synth/probes/frontend_cluster/${SETUP_TCL}" quartus-vm:builds/${JOB}/setup.tcl
probe_launch "${JOB}" "${REV}" "${TIMEOUT}"
