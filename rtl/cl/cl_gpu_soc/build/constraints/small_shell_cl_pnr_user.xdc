# User place-and-route constraints for cl_gpu_soc on small_shell.
#
# NO FLOORPLAN ON PURPOSE. This is the file the flow reads at implementation,
# and the plumbing-proof build (a 2-SM elaboration at roughly a sixth of the
# device) is run with no user floorplan at all, so that the first build
# measures the tool's own placement rather than ours.
#
# The 8-SM floorplan lives beside this file as
# small_shell_cl_pnr_user_8sm.xdc and is swapped in -- copied over this
# file -- for the 8-SM build. That file's own header states what it assumes;
# the package README's Floorplan section has the swap procedure.
#
# WHAT THIS FILE DOES CARRY: the CDC clock groups. They live here, not in
# cl_timing_user.xdc, because implementation is where they provably bind: at
# out-of-context CL synthesis the MMCM is a black box and its output clock
# does not exist. And they are written as STRAIGHT-LINE commands because
# read_xdc's parser is a restricted Tcl subset that rejects `if` with a
# CRITICAL WARNING and skips the block -- a guarded constraint in this file
# is an inert one (two routed 2-SM rounds proved it: no groups applied,
# ~120K impossible 450-to-250 crossings timed at a 0.44 ns requirement, both
# domains' placement distorted chasing them). The non-quiet get_clocks below
# IS the guard: a missing clock fails the read loudly instead of leaving the
# groups silently absent.
#
# clk_out1_cl_hbm_mmcm is the auto-derived name of the 450 MHz clock on the
# HBM wrapper's cl_hbm_mmcm output (clocking-wizard clk_out1 = MMCME4_ADV
# CLKOUT0), master clk_hbm_ref. The three domains meet only through async
# FIFOs and reset synchronizers (spec section 5.6.2).
set_clock_groups -asynchronous \
    -group [get_clocks clk_main_a0] \
    -group [get_clocks clk_hbm_ref] \
    -group [get_clocks clk_out1_cl_hbm_mmcm]
