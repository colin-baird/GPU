# l1_tag_array unit (the L1 data cache's tag store and lookup pipeline: one
# prim_ram_sdp of LINES x TAG_W tags, a fabric valid vector, the two-stage
# lookup and the fill-priority refusal, spec 5.3 / 5.3.1) - canonical file
# list (single source of truth for tool file lists; packages first, then
# prim -> common -> core). Hand-synced with
# rtl/synth/probes/l1_tag_array/setup.tcl until the generator lands.
prim/prim_ram_sdp.sv
core/l1_tag_array.sv
