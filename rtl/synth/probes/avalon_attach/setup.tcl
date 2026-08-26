# Quartus project setup for the Avalon attach fit probe (P29 — mem_bus_wrapper
# through a generated mm_interconnect into the Cyclone V HPS f2h_sdram0 port).
# Usage (on the worker, inside the job dir, AFTER qsys-generate has run):
#   quartus_sh -t setup.tcl
#
# UNLIKE EVERY OTHER PROBE, this project has no hand-listed SYSTEMVERILOG_FILE
# set: the design is the Platform Designer system, and the generated .qip is
# the file list (it carries the probe component's own sources, the generated
# mm_interconnect, and the HPS wrapper). The .f file for the component half is
# rtl/synth_probe_avalon_attach.f, consumed by the component's QUARTUS_SYNTH
# fileset rather than by this script. `flow.sh` is what runs generation before
# this file is sourced; running setup.tcl on a job dir that has not been
# generated fails at map with a missing .qip.
set rev avalon_attach
project_new $rev -overwrite
set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEBA6U23I7
# Baseline parallelism, pinned; this is what quartus_map runs at. The launcher
# (synth/probes/submit_common.sh) passes --parallel=N to quartus_fit and
# quartus_sta per flow from the worker's occupancy, overriding it there; see
# resources/quartus_synthesis_worker.md rule 1.
set_global_assignment -name NUM_PARALLEL_PROCESSORS 1
set_global_assignment -name TOP_LEVEL_ENTITY $rev
# Default effort. The design under measurement is one master, one slave and the
# interconnect between them -- a few hundred ALMs at most. If THIS needs
# aggressive routability to close 150 MHz, that is the finding, not a knob.
set_global_assignment -name QIP_FILE avalon_attach/synthesis/avalon_attach.qip
set_global_assignment -name SDC_FILE clocks.sdc
# The stimulus pair is virtual; the clock stays a real pin for the clock
# network. The HPS `memory` conduit ports are deliberately NOT virtual -- they
# are the DDR3 interface's dedicated HPS pins, they consume no fabric IO, and
# virtualising them would remove the very boundary the HPS component defines.
foreach p {stim_din stim_dout} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
project_close
