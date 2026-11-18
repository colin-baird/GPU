# sm_outer_cluster (the SM's outer loop: frontend_cluster + issue_cluster +
# reconv_stack + multiply_unit + sfu_unit, wires only apart from the redirect
# merge, spec 2.6/4.1-4.7/8) - canonical file list (packages first, then
# prim -> common -> core). The union of the five members' lists
# (frontend_cluster.f, issue_cluster.f, reconv_stack.f, multiply_unit.f,
# sfu_unit.f), deduped, plus the node.
#
# Every prim wrapper the SM's outer loop uses appears here, and each is the
# whole of one member's storage: prim_ram_sdp is gprf_file's bank replicas
# (64 M10K), instr_mem's image (32 M10K at the default 8192 words) and the
# SFU's table/descriptor image; prim_ram_mlab is reconv_stack's eight per-warp
# stacks (56 MLABs); prim_mult33_s_p3 and prim_mult18x2_s_p2 are the multiply
# unit's and the SFU's DSP paths. The commons are prio_lowest_oh (the fetch
# scan's and the scheduler's first-eligible encode, and the stack's
# redirect-channel grant), rr_ptr (the fetch and issue scans' pointer) and
# pipe_delay (the SFU's lane pipe).
core/dispatch_pkg.sv
core/issue_pkg.sv
core/rv_pkg.sv
prim/prim_ram_sdp.sv
prim/prim_ram_mlab.sv
prim/prim_mult33_s_p3.sv
prim/prim_mult18x2_s_p2.sv
common/prio_lowest_oh.sv
common/pipe_delay.sv
common/rr_ptr.sv
core/gprf_file.sv
core/opcol.sv
core/wb_arbiter.sv
core/scoreboard.sv
core/warp_scheduler.sv
core/alu_unit.sv
core/divide_unit.sv
core/issue_cluster.sv
core/fetch_unit.sv
core/instr_mem.sv
core/decode_unit.sv
core/instr_buffer.sv
core/decode_cluster.sv
core/frontend_cluster.sv
core/reconv_stack.sv
core/multiply_unit.sv
core/sfu_unit.sv
core/sm_outer_cluster.sv
