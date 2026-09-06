###############################################################################
# 2-SM experiment, compact: both SMs in SLR2, each in its own half-die rectangle
#
# THE EXPERIMENT. Two SMs (CL_NUM_SMS=2) forced into SLR2, the die farthest
# from the control plane and the HBM, with every splitter, link far end,
# control-pipe far end and bridge in SLR0 exactly as the 6-SM floorplan pins
# them, so both die crossings are exercised by every SM and the link's and
# the control pipes' free ranks have to spread one per boundary. SLR1 holds
# only the shell-side halves of the two host descents. At two SMs on a
# 32-clock-region die the SM's own placement is the variable: this file
# adds a half-die rectangle per SM under the SLR2 pblock (16 clock regions
# each, 55-65 % fill) so the SM's route-dominated families are placed
# compactly. Its pair, the die-level file, constrains only the die.
#
# THE CROSSING DISCIPLINE is the 6-SM file's: every wire between an SM and
# the rest of the machine is flop-to-flop (mem_port_link, the ctrl_pipe pair,
# the per-die resets), the host descents are pinned one slice per side of
# the SLR1/SLR0 boundary, and the 450 MHz domain is SLR0-local. Copy this
# file over small_shell_cl_pnr_user.xdc for a CL_NUM_SMS=2 build and restore
# the empty file afterwards.
###############################################################################

# No die-level pblock here: each SM's rectangle is a direct child of the
# shell's pblock_CL, exactly as the 6-SM file's per-die pblocks are. A
# rectangle nested under a die-level pblock is re-snapped by the tool
# (SNAPPING_MODE = NESTED) into ranges that lose the SLICE type and fail
# DRC HDPR-18; a clock-region pblock parented to pblock_CL keeps every
# resource type of its regions.


###############################################################################
# Compact placement: one half-die rectangle per SM in SLR2, each a direct
# child of pblock_CL. 16 clock regions (~27K slices) per SM against the ~14-17K an SM
# occupies -- 55-65 % fill, well under the density at which the SM's
# copy/SMEM/tensor hub congested (100 % local at three SMs per die), and far
# tighter than a whole die to roam. The point is the route length of the
# SM's own families (5 LUT levels, 4-4.7 ns of route when spread over a
# die). A 4x3-region box (~20K slices) is the next notch if this one says
# the routes shrank and the hubs still route.
###############################################################################
create_pblock pblock_SM0
resize_pblock pblock_SM0 -add {CLOCKREGION_X0Y8:CLOCKREGION_X3Y11}
set_property parent pblock_CL [get_pblocks pblock_SM0]
add_cells_to_pblock pblock_SM0 [get_cells [list \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[0].u_sm ]]

create_pblock pblock_SM1
resize_pblock pblock_SM1 -add {CLOCKREGION_X4Y8:CLOCKREGION_X7Y11}
set_property parent pblock_CL [get_pblocks pblock_SM1]
add_cells_to_pblock pblock_SM1 [get_cells [list \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[1].u_sm ]]


###############################################################################
# Child pblock in SLR1 -- the shell-side host-descent slices only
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

# The shell-side halves of the two host descents sit here with the shell's
# I/O shim (the ocl and dma_pcis masters are SLR1 logic): slice 0 of each
# pair in SLR1, slice 1 in SLR0, so both directions of each crossing --
# the slices' registered ready outputs included -- are flop-to-flop.
add_cells_to_pblock pblock_CL_SLR1 [get_cells [list \
    WRAPPER/CL/AXIL_REG_SLC_OCL_0 \
    WRAPPER/CL/AXI4_REG_SLC_PCIS_0 ]]

###############################################################################
# Child pblock in SLR0 -- the control plane, the seams' far halves, the HBM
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
# already lands here with it. EVERY SM's splitter, every link far end, every
# control-pipe far end, the barrier node and all 8 bridges are here
# regardless of where the SM lives -- the narrow-crossing scheme. The link's
# ranks (everything in u_link that is not u_far) and the pipes' free ranks
# (u_ctl_in / u_ctl_out) stay unconstrained on purpose.
add_cells_to_pblock pblock_CL_SLR0 [get_cells [list \
    WRAPPER/CL/HBM_WRAPPER_I \
    WRAPPER/CL/AXIL_REG_SLC_OCL_1 \
    WRAPPER/CL/AXI4_REG_SLC_PCIS_1 \
    WRAPPER/CL/CL_CORE_I/u_soc/u_gbar \
    WRAPPER/CL/CL_CORE_I/u_csr \
    WRAPPER/CL/CL_CORE_I/u_ld_router \
    WRAPPER/CL/CL_CORE_I/u_load \
    WRAPPER/CL/CL_CORE_I/u_host_data ]]
add_cells_to_pblock pblock_CL_SLR0 \
    [get_cells -hierarchical -regexp {WRAPPER/CL/CL_CORE_I/u_soc/g_sm\[[0-1]\]\.u_split}]
add_cells_to_pblock pblock_CL_SLR0 \
    [get_cells -hierarchical -regexp {WRAPPER/CL/CL_CORE_I/u_soc/g_sm\[[0-1]\]\.u_link/u_far}]
add_cells_to_pblock pblock_CL_SLR0 \
    [get_cells -hierarchical -regexp {WRAPPER/CL/CL_CORE_I/u_soc/g_sm\[[0-1]\]\.u_ctl_(in|out)_far}]
add_cells_to_pblock pblock_CL_SLR0 \
    [get_cells -hierarchical -regexp {WRAPPER/CL/CL_CORE_I/g_sm\[[0-1]\]\.g_ch\[[0-3]\]\.u_bridge}]

# Left unconstrained on purpose:
#   WRAPPER/CL/g_sm[*].g_ch[*].AXI3_REG_SLC_HBM -- the 450 MHz descent to
#     SLR0 rides these, and pinning them would defeat the point.
#   WRAPPER/CL/SH_DDR -- no controller is built at DDR_PRESENT = 0.

###############################################################################
# The CDC clock groups -- this file replaces small_shell_cl_pnr_user.xdc when
# copied in, so it must carry the same block that file does. STRAIGHT-LINE
# ONLY: read_xdc's parser rejects `if` with a CRITICAL WARNING and skips the
# block, so a guarded constraint here is an inert one; the non-quiet
# get_clocks is the loud-failure guard (see the no-floorplan file's header
# for the full story).
###############################################################################
set_clock_groups -asynchronous \
    -group [get_clocks clk_main_a0] \
    -group [get_clocks clk_hbm_ref] \
    -group [get_clocks clk_out1_cl_hbm_mmcm]
