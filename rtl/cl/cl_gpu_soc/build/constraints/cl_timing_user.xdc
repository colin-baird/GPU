###############################################################################
# CL-level timing constraints for cl_gpu_soc.
#
# Three clocks reach this CL:
#   clk_main_a0   250 MHz, from the shell. Everything except the HBM AXI
#                 planes runs here.
#   clk_hbm_ref   100 MHz, from the shell. It IS the HBM IP's reference and
#                 APB clock -- `cl_gpu_hbm_wrapper` passes it straight
#                 through -- and it is the master of the clock below.
#   clk_hbm_axi   450 MHz, generated inside `cl_gpu_hbm_wrapper` by its
#                 `cl_hbm_mmcm` from clk_hbm_ref. The AXI3 planes and the
#                 per-plane register slices run here, and NOTHING else --
#                 the CDC FIFOs in `avl_axi3_bridge` / `host_data_bridge`
#                 are the only crossings.
#
# This file is read during out-of-context CL synthesis and carried into
# implementation, where the same objects sit under WRAPPER/CL. Every lookup
# below is written to resolve at both stages, or to no-op quietly, rather
# than to error out at whichever stage it was not written for.
###############################################################################

#################################################################################
### The generated 450 MHz clock on the HBM wrapper's MMCM
#################################################################################
# The master is clk_hbm_ref, matching the HDK example's proven constraint:
# the shipped cl_hbm_mmcm.xci is a one-output MMCM taking 100 MHz in, so the
# shell's HBM reference clock is what drives it.
#
# The pin is CLKOUT0, not CLKOUT1. The clocking wizard's `clk_out1` -- the
# only output this IP has, the 450 MHz one -- maps to the MMCME4_ADV
# primitive's CLKOUT0 pin. Constraining CLKOUT1 would silently match nothing
# and leave the fast domain unclocked.
set cl_clk_hbm_ref [get_clocks -quiet -of_objects [get_ports -quiet clk_hbm_ref]]
if {[llength $cl_clk_hbm_ref] == 0} {
  set cl_clk_hbm_ref [get_clocks -quiet -of_objects \
      [get_pins -quiet -hierarchical -regexp {.*CL/clk_hbm_ref}]]
}

set cl_clk_main [get_clocks -quiet -of_objects [get_ports -quiet clk_main_a0]]
if {[llength $cl_clk_main] == 0} {
  set cl_clk_main [get_clocks -quiet -of_objects \
      [get_pins -quiet -hierarchical -regexp {.*CL/clk_main_a0}]]
}

set hbm_mmcm_clkout0 [get_pins -quiet -hierarchical -regexp \
    {.*/HBM_WRAPPER_I/HBM_MMCM_I/.*/mmcme4_adv_inst/CLKOUT0}]

if {[llength $cl_clk_hbm_ref] > 0 && [llength $hbm_mmcm_clkout0] > 0} {
  create_generated_clock -name clk_hbm_axi \
                         -master_clock $cl_clk_hbm_ref \
                         $hbm_mmcm_clkout0
}

#################################################################################
### Timing exceptions
#################################################################################
# The clocking wizard's safe-startup sequencer drives the output buffers'
# clock enables from a slow state machine; the HDK's own HBM constraints
# except that path, and so do we.
set hbm_mmcm_seq [get_pins -quiet -hierarchical -regexp \
    {.*/HBM_WRAPPER_I/HBM_MMCM_I/inst/seq_reg1_reg.*/C}]
set hbm_mmcm_ce [get_pins -quiet -hierarchical -regexp \
    {.*/HBM_WRAPPER_I/HBM_MMCM_I/inst/clkout[0-9]_buf/CE}]
if {[llength $hbm_mmcm_seq] > 0 && [llength $hbm_mmcm_ce] > 0} {
  set_false_path -from $hbm_mmcm_seq -to $hbm_mmcm_ce
}

# sh_ddr's internal memory read path (present even at DDR_PRESENT = 0 in the
# blocks the shell keeps), excepted as the HDK examples do.
set ddr_ram_clk [get_pins -quiet -of_objects \
    [get_cells -quiet -hierarchical -filter {NAME =~ *ram_reg*}] \
    -filter {REF_PIN_NAME == CLK}]
set ddr_rd_do [get_cells -quiet -hierarchical -filter {NAME =~ *rd_do_reg[*]}]
if {[llength $ddr_ram_clk] > 0 && [llength $ddr_rd_do] > 0} {
  set_false_path -from $ddr_ram_clk -to $ddr_rd_do
}

#################################################################################
### Clock groups
#################################################################################
# The three domains are asynchronous by design: every path between them goes
# through an async FIFO or a reset synchronizer. Declaring the groups is what
# keeps the tool from trying to time a 250-to-450 launch/capture that the RTL
# never relies on. This is the HDK example's grouping, unchanged.
#
# BEST-EFFORT AT THIS STAGE ONLY. At out-of-context CL synthesis the MMCM is
# a black box, so the generated-clock lookup above can miss and this block
# then groups only the two shell clocks. The AUTHORITATIVE application is the
# same group block in small_shell_cl_pnr_user.xdc, read at implementation
# where the stitched netlist provably carries the MMCM's output clock and a
# miss is an ERROR rather than a quiet no-op.
set cl_async_groups {}
if {[llength $cl_clk_main] > 0} {
  lappend cl_async_groups "-group $cl_clk_main"
}
if {[llength $cl_clk_hbm_ref] > 0} {
  lappend cl_async_groups "-group $cl_clk_hbm_ref"
}
set cl_gen_obj [get_clocks -quiet clk_hbm_axi]
if {[llength $cl_gen_obj] > 0} {
  lappend cl_async_groups "-group $cl_gen_obj"
}

if {[llength $cl_async_groups] > 1} {
  eval set_clock_groups -asynchronous [join $cl_async_groups " "]
}

#################################################################################
### XPM async FIFO LUTRAM read path
#################################################################################
# The write-side LUTRAM cell clock to the read-side output register inside an
# XPM async FIFO is the CDC the macro exists to make safe; the HDK excepts it
# and the core's `fifo_async` instances need the same treatment.
set xpm_fifo_ram_clk [get_pins -quiet -of_objects \
    [get_cells -quiet -hierarchical -filter \
        {PRIMITIVE_SUBGROUP==LUTRAM && NAME =~ *gnuram_async_fifo.xpm_fifo_base_inst*}] \
    -filter {REF_PIN_NAME == CLK}]
set xpm_fifo_dout [get_cells -quiet -hierarchical -filter \
    {NAME =~ *doutb*reg* && PRIMITIVE_TYPE =~ REGISTER* && RTL_RAM_TYPE == ""}]
if {[llength $xpm_fifo_ram_clk] > 0 && [llength $xpm_fifo_dout] > 0} {
  set_false_path -from $xpm_fifo_ram_clk -to $xpm_fifo_dout
}
