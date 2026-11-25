# Primitive wrappers (rtl/prim/) and generic building blocks (rtl/common/).

rtl_units(prim_mult8_s prim_mult8_s_p3 prim_mult33_s_p3 prim_mult18x2_s_p2
          prim_ram_sdp prim_ram_sdp_be prim_ram_sdp_dc prim_ram_mlab
          pipe_delay fifo_reg fifo_ram fifo_mlab fifo_async sync_2ff
          butterfly_net prio_lowest_oh ctrl_pipe skid_reg wrap_counter rr_ptr)
# The output-register-bypassed form, a shape the L1 data array may instantiate.
rtl_unit_variant(prim_ram_sdp_be_no_out_reg prim_ram_sdp_be -GOUTPUT_REG=0)
# Wide-shallow shapes above every shipped consumer's width.
rtl_unit_variant(prim_ram_mlab_wide prim_ram_mlab -GWIDTH=1300 -GDEPTH=4)
rtl_unit_variant(fifo_mlab_wide fifo_mlab -GWIDTH=1064 -GDEPTH=32)
# The narrowest consumer shape (the B-event crossing).
rtl_unit_variant(fifo_async_narrow fifo_async -GWIDTH=1 -GDEPTH=16)
# Every width the tree instantiates; WIDTH 1 generates the g_first arm alone.
foreach(_w IN ITEMS 8 4 2 1)
    rtl_unit_variant(prio_lowest_oh_w${_w} prio_lowest_oh -GWIDTH=${_w})
endforeach()
rtl_unit_variant(ctrl_pipe_three ctrl_pipe -GDEPTH=3 -GWIDTH=40)
# A non-power-of-two rotation, where the wrap is a compare rather than a carry-out.
rtl_unit_variant(rr_ptr_five rr_ptr -GN=5 -GW=3)

if(NOT RTL_TBS)
    return()
endif()

# Wrappers: artifact 1 (the behavioral model) against artifact 4 (the
# documented semantics). These two multipliers are built once, without
# X-mode flags (ONE_BUILD); the RAM wrappers, prim_mult8_s_p3 and
# prim_mult18x2_s_p2 are built in both X modes.
foreach(_prim IN ITEMS prim_mult8_s prim_mult33_s_p3)
    add_rtl_tb(${_prim} ONE_BUILD VSRC prim/${_prim}.sv)
endforeach()
# The read latency is a parameter, so each OUTPUT_REG arm is its own build.
foreach(_oreg IN ITEMS 0 1)
    foreach(_prim IN ITEMS prim_ram_sdp prim_ram_sdp_be)
        add_rtl_tb(${_prim}_or${_oreg} SRC tb/${_prim}/tb_${_prim}.cpp
                   VSRC prim/${_prim}.sv TOP ${_prim}
                   DEFS TB_OUTPUT_REG=${_oreg} ARGS -GOUTPUT_REG=${_oreg})
    endforeach()
endforeach()
add_rtl_tb(prim_ram_mlab VSRC prim/prim_ram_mlab.sv ARGS -GWIDTH=32 -GDEPTH=8)
add_rtl_tb(prim_mult8_s_p3)
add_rtl_tb(prim_mult18x2_s_p2)

add_rtl_tb(pipe_delay ONE_BUILD VSRC common/pipe_delay.sv ARGS -GWIDTH=8 -GDEPTH=4)
add_rtl_tb(ctrl_pipe ASSERT ARGS -GWIDTH=16 -GDEPTH=3)
add_rtl_tb(skid_reg ASSERT ARGS -GWIDTH=16)
# A wrap point below 2**WIDTH - 1, the case a free-running counter gets wrong.
add_rtl_tb(wrap_counter ASSERT ARGS -GWIDTH=4 -GLAST=9)

# The show-ahead FIFOs: one scenario suite (tb/fifo_common/) plus each FIFO's
# bound SVA, at four geometries per FIFO compiled into one binary.
foreach(_kind IN ITEMS ram reg)
    add_rtl_tb(fifo_${_kind} SVA fifo_${_kind} INCLUDES fifo_common ASSERT VARIANTS
               "d4w32|-GWIDTH=32 -GDEPTH=4" "d5w8|-GWIDTH=8 -GDEPTH=5"
               "d16w48|-GWIDTH=48 -GDEPTH=16" "d128w48|-GWIDTH=48 -GDEPTH=128")
endforeach()
add_rtl_tb(fifo_mlab SVA fifo_mlab INCLUDES fifo_common ASSERT VARIANTS
           "d4w32|-GWIDTH=32 -GDEPTH=4" "d8w20|-GWIDTH=20 -GDEPTH=8"
           "d16w48|-GWIDTH=48 -GDEPTH=16" "d32w48|-GWIDTH=48 -GDEPTH=32")
# The port-compatibility claim the three FIFO headers make: one stimulus into
# each, every output compared every cycle.
foreach(xmode IN ITEMS 0 unique)
    set(_tb tb_rtl_fifo_equiv_x${xmode})
    rtl_tb_executable(${_tb} SRC tb/fifo_equiv/tb_fifo_equiv.cpp INCLUDES fifo_common)
    foreach(_kind IN ITEMS ram reg mlab)
        rtl_tb_model(${_tb} ${xmode} FLIST fifo_${_kind}.f SVA fifo_${_kind}
                     PREFIX Vfifo_${_kind}_eq ASSERT ARGS -GWIDTH=48 -GDEPTH=16)
    endforeach()
    add_test(NAME rtl_tb_fifo_equiv_x${xmode} COMMAND ${_tb})
    rtl_label(rtl_l1 rtl_tb_fifo_equiv_x${xmode})
endforeach()

# SMOKE coverage only. The read and write (merge) forms, each also with the
# scratchpad's pipeline rows, so an equivalence scenario has both sides.
add_rtl_tb(butterfly_net INCLUDES smem_common ASSERT FLAGS_AFTER_X VARIANTS
           "read|-GWIDTH=32 -GSTAGES=4 -GMERGE=0"
           "write|-GWIDTH=42 -GSTAGES=4 -GMERGE=1 -GVALID_BIT=41"
           "write_p|-GWIDTH=42 -GSTAGES=4 -GMERGE=1 -GVALID_BIT=41 -GINPUT_REG=1 -GPIPE_MASK=4"
           "read_p|-GWIDTH=32 -GSTAGES=4 -GMERGE=0 -GPIPE_MASK=2")
# Against `v & -v`: WIDTH 8 exhaustively, WIDTH 32 (the widest use) sampled.
add_rtl_tb(prio_lowest_oh VARIANTS "w8|-GWIDTH=8" "w32|-GWIDTH=32")
# Against a modulo counter: a power-of-two and a non-power-of-two rotation.
add_rtl_tb(rr_ptr VARIANTS "n8|-GN=8 -GW=3" "n5|-GN=5 -GW=3")
