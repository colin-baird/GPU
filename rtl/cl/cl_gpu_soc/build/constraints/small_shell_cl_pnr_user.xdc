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
# WHAT THIS FILE DOES CARRY: the CDC clock groups. They live here, not only
# in cl_timing_user.xdc, because implementation is where they provably bind:
# at out-of-context CL synthesis the MMCM is a black box, so the synth-stage
# file's guarded lookups cannot see its output clock and quietly no-op -- and
# a routed 2-SM checkpoint showed the groups absent at sign-off, with every
# worst path a 450-to-250 crossing through an async FIFO being timed
# synchronously. At link the stitched netlist carries the MMCM's output
# clock (auto-derived as clk_out1_cl_hbm_mmcm unless a create_generated_clock
# renamed it), so here the lookup must succeed and a miss is an ERROR, never
# a silent no-op.

set cl_fast_clk [get_clocks -quiet clk_out1_cl_hbm_mmcm]
if {[llength $cl_fast_clk] == 0} {
  set cl_fast_clk [get_clocks -quiet -of_objects \
      [get_pins -quiet -hierarchical -regexp {.*/HBM_WRAPPER_I/HBM_MMCM_I/.*CLKOUT0}]]
}
if {[llength $cl_fast_clk] == 0} {
  send_msg_id {cl_gpu_soc-pnr 1-1} ERROR \
      "450 MHz MMCM output clock not found: the CDC clock groups would be silently absent and every async-FIFO crossing would be timed synchronously"
} else {
  set_clock_groups -asynchronous \
      -group [get_clocks clk_main_a0] \
      -group [get_clocks clk_hbm_ref] \
      -group $cl_fast_clk
}
