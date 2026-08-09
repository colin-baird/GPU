# lsu_l1 unit (the L1 data cache CONTROLLER: the six spec-5.3 flows as
# cycles -- lookup pipeline and act rank, the fill FSM, the chain drains,
# pinning, the FILL > drain > HIT port arbitration, and the compose-tap
# write-through record; spec 5.2.1 / 5.3 / 5.3.1 / 5.3.2 / 5.3.3 / 5.3.4) -
# canonical file list (single source of truth for tool file lists; packages
# first, then prim -> common -> core). The controller instantiates NOTHING --
# every array, file, ledger and queue is a sibling wired up by l1_cluster --
# so this list is the package plus the unit. Hand-synced with
# rtl/synth/probes/lsu_l1/setup.tcl until the generator lands.
core/lsu_pkg.sv
core/lsu_l1.sv
