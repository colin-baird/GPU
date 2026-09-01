###############################################################################
# CL-level timing constraints for cl_gpu_soc -- synthesis stage.
#
# DELIBERATELY EMPTY OF COMMANDS. Three clocks reach this CL:
#
#   clk_main_a0   250 MHz, from the shell. Everything except the HBM AXI
#                 planes runs here.
#   clk_hbm_ref   100 MHz, from the shell. It IS the HBM IP's reference and
#                 APB clock -- `cl_gpu_hbm_wrapper` passes it straight
#                 through -- and it is the master of the clock below.
#   clk_out1_cl_hbm_mmcm
#                 450 MHz, generated inside `cl_gpu_hbm_wrapper` by its
#                 `cl_hbm_mmcm` (clocking-wizard clk_out1 = MMCME4_ADV
#                 CLKOUT0; the name is Vivado's auto-derivation). The AXI3
#                 planes and the per-plane register slices run here, and
#                 NOTHING else -- the CDC FIFOs in `avl_axi3_bridge` /
#                 `host_data_bridge` are the only crossings.
#
# The CDC clock groups that make those crossings safe to sign off live in
# small_shell_cl_pnr_user.xdc (and its 8-SM floorplan sibling), NOT here,
# for two reasons this file's history proved the hard way:
#
#   1. At out-of-context CL synthesis the MMCM is a black box: its output
#      clock does not exist, so nothing referencing it can bind here.
#   2. read_xdc's parser is a restricted Tcl subset that rejects `if` with a
#      CRITICAL WARNING and skips the block -- every guarded lookup this
#      file used to carry was inert at both stages, and two routed 2-SM
#      builds shipped with NO clock groups at all as a result.
#
# If a synthesis-stage exception ever becomes necessary, it must be written
# as straight-line commands that resolve on the elaborated CL netlist alone.
###############################################################################
