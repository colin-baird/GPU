#!/usr/bin/env bash
# Run the AVALON ATTACH fit probe (P29 -- `mem_bus_wrapper` connected through a
# Platform Designer mm_interconnect to the Cyclone V HPS `f2h_sdram0` port) on
# the Quartus worker.
# Usage: submit_avalon_attach.sh [timeout-secs]   (default 5400)
#
# WHAT IT MEASURES. Every prior fit in this tree stops at the Avalon pins as
# virtual pins, so the interconnect between our master and the hard port has
# never been elaborated, let alone priced. This job generates it and fits it.
# The headline is a SUBTRACTION -- probe total minus the master component's own
# stimulus+wrapper cost -- spelled out in avalon_attach/expected.json.
#
# FLOW DIVERGENCE (the only probe with one). The design does not exist as HDL
# until Platform Designer generates it, so the flow body is `sh flow.sh`
# (rsync'd into the job dir) rather than the shared setup/map/fit/sta chain:
# author the .qsys from build_system.tcl, qsys-generate --synthesis=VERILOG,
# then the standard flow over the generated system. The LAUNCH machinery is
# unchanged and shared -- probe_launch_cmd is probe_launch minus the fixed
# body, with the same pty-holding ssh + remote timeout + per-job flock
# (resources/quartus_synthesis_worker.md rule 2).
#
# TIMEOUT. Generous by probe standards: qsys-script and qsys-generate are JVM
# tools running under Rosetta, and the HPS component is large to elaborate
# (~3 min for the authoring pass alone on this worker), all of it before
# quartus_map starts.
#
# This script BLOCKS for the whole flow by design. Make it asynchronous
# LOCALLY -- run it as a background Bash task -- and poll with
# ./worker_status.sh or:
#   ssh quartus-vm 'tail -2 builds/rtl-avalon-attach/run.log'
# Job dir: quartus-vm:~/builds/rtl-avalon-attach/. The component's HDL file set
# is hand-synced to rtl/synth_probe_avalon_attach.f AND to the QUARTUS_SYNTH
# fileset in avalon_attach_master_hw.tcl. Harvest with:
#   ./harvest.sh rtl-avalon-attach avalon_attach avalon_attach/expected.json
set -euo pipefail
RTL_DIR=$(cd "$(dirname "$0")/../.." && pwd)
JOB=rtl-avalon-attach
REV=avalon_attach
TIMEOUT=${1:-5400}

. "$(dirname "$0")/submit_common.sh"

probe_check_worker
probe_refuse_if_locked "${JOB}"

ssh quartus-vm "mkdir -p builds/${JOB}"
rsync -a "${RTL_DIR}/core/lsu_pkg.sv" \
         "${RTL_DIR}/common/fifo_reg.sv" \
         "${RTL_DIR}/core/mem_bus_wrapper.sv" \
         "${RTL_DIR}/synth/probes/avalon_attach/synth_probe_avalon_attach.sv" \
         "${RTL_DIR}/synth/probes/avalon_attach/avalon_attach_master_hw.tcl" \
         "${RTL_DIR}/synth/probes/avalon_attach/build_system.tcl" \
         "${RTL_DIR}/synth/probes/avalon_attach/flow.sh" \
         "${RTL_DIR}/synth/probes/avalon_attach/setup.tcl" \
         "${RTL_DIR}/synth/probes/avalon_attach/clocks.sdc" \
         "${RTL_DIR}/synth/probes/common/report_paths.tcl" \
         quartus-vm:builds/${JOB}/
probe_launch_cmd "${JOB}" "${REV}" "${TIMEOUT}" "sh flow.sh"
