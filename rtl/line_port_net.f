# line_port_net (the L1's shared beat-serialized lane<->line network: line
# register, fixed beat sequencer, gather read fabric and scatter write fabric,
# spec 5.2.1 / 5.3 / 5.3.1) - canonical file list (single source of truth for
# tool file lists; packages first, then prim -> common -> core). The unit is
# self-contained: no package, no prim wrapper, no rtl/common instance.
# Hand-synced with rtl/synth/probes/line_port/setup.tcl until the generator
# lands.
core/line_port_net.sv
