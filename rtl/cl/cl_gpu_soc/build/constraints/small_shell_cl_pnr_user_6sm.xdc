###############################################################################
# The 6-SM floorplan for cl_gpu_soc on small_shell.
#
# NOT READ BY THE FLOW AS IT STANDS. The flow reads
# ${SHELL_MODE}_cl_pnr_user.xdc, i.e. small_shell_cl_pnr_user.xdc, which
# carries no floorplan (only the CDC clock groups every build needs -- see its
# header). To build the 6-SM shape with this floorplan, copy this file over
# that one, with CL_NUM_SMS=6 in the environment:
#
#     cp build/constraints/small_shell_cl_pnr_user_6sm.xdc \
#        build/constraints/small_shell_cl_pnr_user.xdc
#
# and restore the empty file afterwards.
#
# WHY SIX. The 8-SM shape is capacity-bound on this device, not crossing-
# bound (the checkpoint analysis of 2026-09-03, resources/project_status.md):
# the SM netlist packs at 5.1-6.4 LUTs per used slice, so eight SMs occupy
# 96 % of the CL's usable slices while nominal LUT utilization reads 55-62 %,
# and any 8-SM assignment needs a 3-SM die. Two SMs per die is the shape the
# fabric supports: 2 / 2 / 2, SLR0 also holding every SM's memory path.
#
# THE SCHEME: NARROW THE CROSSING, WIDEN IN SLR0. Three nested pblocks under
# the shell's own pblock_CL, one per SLR, holding 2 / 2 / 2 SMs -- and EVERY
# SM's `mem_port_splitter`, the far end of its `mem_port_link`, the far ends
# of its two control-plane pipes and all four of its `avl_axi3_bridge`
# instances in SLR0 beside the HBM and the CSR, wherever the SM itself
# lives:
#
#   SLR0  SMs 0-1, ALL SIX splitters, ALL SIX memory-link far ends, ALL 24
#         bridges, the control plane (CSR, both dma_pcis windows, the window
#         router, the grid-barrier sync node) and the HBM wrapper, plus every
#         SM's control-plane pipe far ends (u_ctl_in_far / u_ctl_out_far).
#         Everything 450 MHz is SLR0-local by construction.
#   SLR1  SMs 2-3 (the SM cells only).
#   SLR2  SMs 4-5.
#
# THE CROSSING IS FLOP-TO-FLOP IN BOTH DIRECTIONS. A remote SM's port
# reaches SLR0 through its `mem_port_link`: STAGES register ranks per
# direction between the SM's master face and the pinned far end, so every
# wire that crosses a die boundary is driven by a flop and consumed by a
# flop -- the SM's `avl_waitrequest` is a stop registered at the far end
# that reaches the SM through the return ranks (a bare seam's stop, the
# worst path of the free-placement 8-SM round at -6.9 ns and 90 % route
# from SLR0 into an L1 in SLR2, has no rank per boundary to ride). Every OTHER wire between an SM and the machine --
# launch, loads, preload, flush, inhibit, reset and the barrier grant in;
# every status plane out -- crosses the same way through the SM's
# `ctrl_pipe` pair (the 6-SM round's worst placed paths were exactly these:
# SM status into the CSR's settle counter, the CSR's preload mux merged into
# remote SMs' GPRF write cones). The ranks of both the link and the pipes
# are deliberately LEFT FREE so the placer can spread them one per
# boundary; only the far ends are pinned. Every latency is the same for
# every SM (one STAGES for all), so pinning changes nothing about any SM's
# timing.
#
# The per-plane AXI3 register slices are left unconstrained (they sit
# between SLR0 cells now, so they land there anyway). The two host descents
# (dma_pcis, ocl) are pinned one slice per side of the SLR1/SLR0 boundary:
# the shell's masters are SLR1 logic and the window blocks and the CSR are
# SLR0, and a slice left free can land on the wrong side and put a
# combinational ready on the crossing wire.
#
# The clock-region geometry below is the HDK example floorplan's, unchanged:
# it is a property of this shell on this device, not of our design.
###############################################################################

###############################################################################
# Child pblock in SLR2 -- SMs 4-5
###############################################################################
create_pblock pblock_CL_SLR2

# Complete CRs in SLR2
resize_pblock pblock_CL_SLR2 -add {CLOCKREGION_X0Y8:CLOCKREGION_X7Y11}

set_property parent pblock_CL [get_pblocks pblock_CL_SLR2]

add_cells_to_pblock pblock_CL_SLR2 [get_cells [list \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[4].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[5].u_sm ]]

###############################################################################
# Child pblock in SLR1 -- SMs 2-3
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
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[2].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[3].u_sm \
    WRAPPER/CL/AXIL_REG_SLC_OCL_0 \
    WRAPPER/CL/AXI4_REG_SLC_PCIS_0 ]]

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
# already lands here with it. EVERY SM's splitter, every link far end, every
# control-pipe far end, the barrier node and all 24 bridges are here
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
    WRAPPER/CL/CL_CORE_I/u_host_data \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[0].u_sm \
    WRAPPER/CL/CL_CORE_I/u_soc/g_sm[1].u_sm ]]
add_cells_to_pblock pblock_CL_SLR0 \
    [get_cells -hierarchical -regexp {WRAPPER/CL/CL_CORE_I/u_soc/g_sm\[[0-5]\]\.u_split}]
add_cells_to_pblock pblock_CL_SLR0 \
    [get_cells -hierarchical -regexp {WRAPPER/CL/CL_CORE_I/u_soc/g_sm\[[0-5]\]\.u_link/u_far}]
add_cells_to_pblock pblock_CL_SLR0 \
    [get_cells -hierarchical -regexp {WRAPPER/CL/CL_CORE_I/u_soc/g_sm\[[0-5]\]\.u_ctl_(in|out)_far}]
add_cells_to_pblock pblock_CL_SLR0 \
    [get_cells -hierarchical -regexp {WRAPPER/CL/CL_CORE_I/g_sm\[[0-5]\]\.g_ch\[[0-3]\]\.u_bridge}]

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
