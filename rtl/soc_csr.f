# soc_csr (the soc-scope host control plane: AXI4-Lite CSR file, launch FSM,
# the 6.5 all-SMs-DONE join, first-fault latch, quiesce-gated 6.6 reset;
# spec 6.1-6.6 at soc scope) - canonical file list.
core/dispatch_pkg.sv
core/issue_pkg.sv
core/smem_pkg.sv
common/prio_lowest_oh.sv
core/soc_csr.sv
