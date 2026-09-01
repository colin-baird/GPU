###############################################################################
# The 8-SM floorplan for cl_gpu_soc on small_shell.
#
# NOT READ BY THE FLOW AS IT STANDS. The flow reads
# ${SHELL_MODE}_cl_pnr_user.xdc, i.e. small_shell_cl_pnr_user.xdc, which
# carries no floorplan (only the CDC clock groups every build needs — see its
# header). To build the 8-SM shape with this floorplan, copy this file over
# that one:
#
#     cp build/constraints/small_shell_cl_pnr_user_8sm.xdc \
#        build/constraints/small_shell_cl_pnr_user.xdc
#
# and restore the empty file afterwards. Keeping the two apart is what lets
# the unfloorplanned build stay reproducible.
#
# THE SCHEME. Three nested pblocks under the shell's own pblock_CL, one per
# SLR, holding 2 / 3 / 3 SMs:
#
#   SLR0  SMs 0-1, their splitters, all four bridges of each, the control
#         plane (CSR, both dma_pcis windows, the window router) and the HBM
#         wrapper. SLR0 is the least free SLR -- the shell carves into it and
#         the HBM stacks attach at its bottom -- so it takes the fewest SMs
#         and everything that must sit near the memory or the host faces.
#   SLR1  SMs 2-4 with their splitters and bridges.
#   SLR2  SMs 5-7 with their splitters and bridges, plus the global-barrier
#         sync node. SLR2 is entirely ours.
#
# Each SM's four `avl_axi3_bridge` instances are pblocked WITH THAT SM: the
# bridge's 250 MHz side is the SM's own memory plane, and only its 450 MHz
# FIFO read side has to reach SLR0. That descent rides the per-plane AXI3
# register slices, which are deliberately left unconstrained so the placer
# can spread them along the path.
#
# The clock-region geometry below is the HDK example floorplan's, unchanged:
# it is a property of this shell on this device, not of our design.
###############################################################################

###############################################################################
# Child pblock in SLR2 -- SMs 5-7 and the barrier node
###############################################################################
create_pblock pblock_CL_SLR2

# Complete CRs in SLR2
resize_pblock pblock_CL_SLR2 -add {CLOCKREGION_X0Y8:CLOCKREGION_X7Y11}

set_property parent pblock_CL [get_pblocks pblock_CL_SLR2]

add_cells_to_pblock pblock_CL_SLR2 [get_cells [list \
    WRAPPER/CL/CL_CORE_I/u_soc/u_gbar \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[5].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[5].u_split \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[6].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[6].u_split \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[7].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[7].u_split \
    WRAPPER/CL/CL_CORE_I/g_sm[5].g_ch[0].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[5].g_ch[1].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[5].g_ch[2].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[5].g_ch[3].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[6].g_ch[0].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[6].g_ch[1].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[6].g_ch[2].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[6].g_ch[3].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[7].g_ch[0].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[7].g_ch[1].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[7].g_ch[2].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[7].g_ch[3].u_bridge ]]

###############################################################################
# Child pblock in SLR1 -- SMs 2-4
###############################################################################
create_pblock pblock_CL_SLR1

# Complete CRs in SLR1
resize_pblock pblock_CL_SLR1 -add {CLOCKREGION_X0Y4:CLOCKREGION_X3Y7}
resize_pblock pblock_CL_SLR1 -add {CLOCKREGION_X5Y4:CLOCKREGION_X5Y7}
resize_pblock pblock_CL_SLR1 -add {CLOCKREGION_X4Y6:CLOCKREGION_X4Y7}
resize_pblock pblock_CL_SLR1 -add {CLOCKREGION_X4Y4:CLOCKREGION_X4Y4}

# Partial CRs
resize_pblock pblock_CL_SLR1 -add {SLICE_X122Y300:SLICE_X145Y359 \
                                   DSP48E2_X16Y114:DSP48E2_X19Y137 \
                                   RAMB18_X9Y120:RAMB18_X9Y143 \
                                   RAMB36_X9Y60:RAMB36_X9Y71 \
                                   URAM288_X2Y80:URAM288_X2Y95}
resize_pblock pblock_CL_SLR1 -add {RAMB18_X8Y120:RAMB18_X8Y143 \
                                   RAMB36_X8Y60:RAMB36_X8Y71}

set_property SNAPPING_MODE ON [get_pblocks pblock_CL_SLR1]

set_property parent pblock_CL [get_pblocks pblock_CL_SLR1]

add_cells_to_pblock pblock_CL_SLR1 [get_cells [list \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[2].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[2].u_split \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[3].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[3].u_split \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[4].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[4].u_split \
    WRAPPER/CL/CL_CORE_I/g_sm[2].g_ch[0].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[2].g_ch[1].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[2].g_ch[2].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[2].g_ch[3].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[3].g_ch[0].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[3].g_ch[1].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[3].g_ch[2].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[3].g_ch[3].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[4].g_ch[0].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[4].g_ch[1].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[4].g_ch[2].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[4].g_ch[3].u_bridge ]]

###############################################################################
# Child pblock in SLR0 -- SMs 0-1, the control plane, the windows, the HBM
###############################################################################
create_pblock pblock_CL_SLR0

# Complete CRs
resize_pblock pblock_CL_SLR0 -add {CLOCKREGION_X0Y0:CLOCKREGION_X3Y3}
resize_pblock pblock_CL_SLR0 -add {CLOCKREGION_X4Y0:CLOCKREGION_X7Y0}
resize_pblock pblock_CL_SLR0 -add {CLOCKREGION_X4Y3:CLOCKREGION_X4Y3}
resize_pblock pblock_CL_SLR0 -add {CLOCKREGION_X6Y1:CLOCKREGION_X6Y1}
resize_pblock pblock_CL_SLR0 -add {CLOCKREGION_X5Y1:CLOCKREGION_X5Y3}

# Partial CRs
resize_pblock pblock_CL_SLR0 -add {SLICE_X120Y120:SLICE_X145Y179 \
                                   DSP48E2_X16Y42:DSP48E2_X19Y65 \
                                   RAMB18_X8Y48:RAMB18_X9Y71 \
                                   RAMB36_X8Y24:RAMB36_X9Y35 \
                                   URAM288_X2Y32:URAM288_X2Y47}

resize_pblock pblock_CL_SLR0 -add {SLICE_X118Y60:SLICE_X145Y119 \
                                   DSP48E2_X16Y18:DSP48E2_X19Y41 \
                                   RAMB18_X8Y24:RAMB18_X9Y47 \
                                   RAMB36_X8Y12:RAMB36_X9Y23 \
                                   URAM288_X2Y16:URAM288_X2Y31}

resize_pblock pblock_CL_SLR0 -add {SLICE_X206Y60:SLICE_X219Y119 \
                                   DSP48E2_X30Y18:DSP48E2_X30Y41 \
                                   RAMB18_X12Y24:RAMB18_X12Y47 \
                                   RAMB36_X12Y12:RAMB36_X12Y23}

resize_pblock pblock_CL_SLR0 -add {SLICE_X221Y60:SLICE_X232Y119 \
                                   DSP48E2_X31Y18:DSP48E2_X31Y41 \
                                   RAMB18_X13Y24:RAMB18_X13Y47 \
                                   RAMB36_X13Y12:RAMB36_X13Y23 \
                                   BUFG_GT_X1Y24:BUFG_GT_X1Y47 \
                                   BUFG_GT_SYNC_X1Y15:BUFG_GT_SYNC_X1Y29 \
                                   GTYE4_COMMON_X1Y1:GTYE4_COMMON_X1Y1 \
                                   GTYE4_CHANNEL_X1Y4:GTYE4_CHANNEL_X1Y7}

set_property parent pblock_CL [get_pblocks pblock_CL_SLR0]

# The host data window's AXI3 master shares SM 0 channel 0's port through
# g_host_shared.u_mux, which is inside SM 0's bridge generate and therefore
# already lands here with it.
add_cells_to_pblock pblock_CL_SLR0 [get_cells [list \
    WRAPPER/CL/HBM_WRAPPER_I \
    WRAPPER/CL/CL_CORE_I/u_csr \
    WRAPPER/CL/CL_CORE_I/u_ld_router \
    WRAPPER/CL/CL_CORE_I/u_load \
    WRAPPER/CL/CL_CORE_I/u_host_data \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[0].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[0].u_split \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[1].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[1].u_split \
    WRAPPER/CL/CL_CORE_I/g_sm[0].g_ch[0].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[0].g_ch[1].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[0].g_ch[2].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[0].g_ch[3].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[1].g_ch[0].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[1].g_ch[1].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[1].g_ch[2].u_bridge \
    WRAPPER/CL/CL_CORE_I/g_sm[1].g_ch[3].u_bridge ]]

# Left unconstrained on purpose:
#   WRAPPER/CL/g_sm[*].g_ch[*].AXI3_REG_SLC_HBM -- the 450 MHz descent to
#     SLR0 rides these, and pinning them would defeat the point.
#   WRAPPER/CL/AXI4_REG_SLC_PCIS_0/_1 -- the dma_pcis descent, same reason.
#   WRAPPER/CL/SH_DDR -- no controller is built at DDR_PRESENT = 0.

###############################################################################
# The CDC clock groups -- this file replaces small_shell_cl_pnr_user.xdc when
# copied in, so it must carry the same block that file does (see that file's
# header for why implementation, not synthesis, is where these provably
# bind: the OOC synth stage cannot see the MMCM's output clock).
###############################################################################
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
