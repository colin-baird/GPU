#!/bin/sh
# P29 remote flow body — the ONE probe whose flow is not the shared
# quartus_sh/map/fit/sta chain, because its design does not exist until
# Platform Designer generates it.
#
# FLOW DIVERGENCE, STATED. Every other probe's flow fits inside
# submit_common.sh::probe_launch's fixed command chain. This one needs two
# steps before it: author the qsys system from versionable Tcl, then generate
# its synthesis RTL. Rather than teach the shared helper a Platform Designer
# vocabulary, `probe_launch_cmd` (the generalised launcher probe_launch itself
# now calls) runs this script as the flow body. The LAUNCH DISCIPLINE is
# therefore unchanged and shared -- pty-holding ssh, remote `timeout`, per-job
# `flock`, run.log truncated only after the lock is taken (resources/
# quartus_synthesis_worker.md rule 2). Only the body is local to this probe.
#
# Runs on the worker, inside builds/rtl-avalon-attach/, with every source
# rsync'd flat beside it. Any step failing aborts the flow (set -e), which the
# launcher reports as a nonzero flow exit.
set -e

# Launch-time parallelism for the fitter and STA (in-process threads), exported
# by the launcher (submit_common.sh); absent when the script is run by hand, in
# which case the project's pinned NUM_PARALLEL_PROCESSORS 1 applies. quartus_map
# is left single-threaded: its helper processes start too slowly under Rosetta
# to pay for themselves.
PAR=${QUARTUS_PARALLEL:+--parallel=$QUARTUS_PARALLEL}

QSYS_BIN=$HOME/altera_lite/24.1std/quartus/sopc_builder/bin
REV=avalon_attach
PART=5CSEBA6U23I7

# 1. Author avalon_attach.qsys from build_system.tcl. The search path picks up
#    avalon_attach_master_hw.tcl from this directory ('.') ahead of the
#    standard catalog ('$').
"${QSYS_BIN}/qsys-script" --script=build_system.tcl --search-path='.,$'

# 2. Generate the synthesis RTL: the probe component, the mm_interconnect
#    Platform Designer decides the attach needs, and the HPS wrapper. This is
#    the step that has never run before -- the interconnect being priced does
#    not exist as HDL until here.
"${QSYS_BIN}/qsys-generate" "${REV}.qsys" --synthesis=VERILOG --part="${PART}" \
    --search-path='.,$'

# 3. The standard probe flow over the generated system.
quartus_sh -t setup.tcl
quartus_map "${REV}"

# 3a. The UniPHY pin-assignment pass the HPS SDRAM interface ships, run between
#     synthesis and fit as its own header specifies (it detects the memory pins
#     from the elaborated netlist). It sets IO standards and terminations on the
#     DDR3 pins and cannot change a single ALM, M10K or DSP -- which is why its
#     failure is a WARNING and not an abort: losing the whole run over IO
#     attributes on hard pins would cost the measurement for nothing. If the
#     fitter then fails for want of them, expected.json's fitter_status gate is
#     what catches it, and the warning below is the first thing to read.
quartus_sh -t avalon_attach/synthesis/submodules/hps_sdram_p0_pin_assignments.tcl \
    -c "${REV}" "${REV}" \
    || echo "WARNING: hps_sdram_p0_pin_assignments.tcl did not apply; DDR3 pin IO attributes are unset"

quartus_fit "${REV}" ${PAR}
quartus_sta "${REV}" ${PAR}
quartus_sta -t report_paths.tcl "${REV}"
