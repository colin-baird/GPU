# tensor_array + tensor_mem cluster - canonical file list for the CLUSTER TB
# only (packages first, then prim -> common -> core, harness top last). The
# top, tb/tensor_array_tmem/tb_top_tensor_array_tmem.sv, is testbench-only glue
# standing in for the future orchestrator, so this list is deliberately NOT
# registered as a synthesizable unit (no rtl_lint_/rtl_yosys_smoke_ target):
# the two units it wires together carry their own.
core/tensor_pkg.sv
prim/prim_mult8_s_p2.sv
prim/prim_ram_sdp.sv
common/pipe_delay.sv
core/tensor_pe.sv
core/tensor_array.sv
core/tensor_mem.sv
tb/tensor_array_tmem/tb_top_tensor_array_tmem.sv
