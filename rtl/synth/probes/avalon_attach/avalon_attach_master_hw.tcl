# Platform Designer component wrapping synth_probe_avalon_attach — the REAL
# `mem_bus_wrapper` (spec §5.6.1) presented to qsys as one Avalon-MM master, so
# P29's system can connect it to altera_hps.f2h_sdram0_data and the generated
# mm_interconnect can be fitted.
#
# THE DECLARATION IS THE MEASUREMENT. Platform Designer prices an attach by
# comparing the two interfaces' declared properties and inserting an adapter
# for every mismatch. An over-declared master therefore does not merely
# describe the design badly, it CHANGES THE NUMBER this probe exists to
# produce. Every property below is a statement about `rtl/core/mem_bus_wrapper.sv`
# that can be checked against it by reading; the probe top's header carries the
# RTL side of each one. The two non-obvious ones:
#
#   - `burstcount` IS DECLARED 3 BITS, NOT `lsu_pkg::BURSTCOUNT_W`'s 11.
#     Eleven is the f2h port's physical pin width (Cyclone V HPS TRM); Platform
#     Designer instead reads the burstcount width as a CAPABILITY, maxBurst =
#     2^(W-1). The wrapper drives the constant 4 and nothing else, and the hard
#     port's own slave declares 8 bits (maxBurst 128), so declaring 11 would
#     advertise 1,024 beats against a 128-beat slave and generate a burst
#     adapter for bursts that do not exist. Three bits is the faithful
#     declaration; the probe top slices the constant-zero high bits.
#   - `addressUnits SYMBOLS` with a 32-bit address. The hard port's slave takes
#     a 27-bit WORD address; Platform Designer derives it from this byte
#     address by dropping the low 5 bits, which is wiring, not logic.
#
# The port widths below are LITERALS while the HDL takes them from `lsu_pkg`.
# Platform Designer fails generation if the two disagree, which is the check;
# a geometry change in `lsu_pkg` must be mirrored here by hand.
package require -exact qsys 12.0

set_module_property NAME                         synth_probe_avalon_attach
set_module_property DISPLAY_NAME                 "GPU SM external-memory master (P29 attach probe)"
set_module_property VERSION                      1.0
set_module_property GROUP                        "GPU SM fit probes"
set_module_property AUTHOR                       "gpu-sim RTL"
set_module_property DESCRIPTION                  "mem_bus_wrapper (spec 5.6.1) behind registered stimulus, exposed as one Avalon-MM master for the f2h_sdram attach fit probe."
set_module_property INTERNAL                     false
set_module_property EDITABLE                     false
set_module_property ELABORATION_CALLBACK         ""
set_module_property VALIDATION_CALLBACK          ""
set_module_property INSTANTIATE_IN_SYSTEM_MODULE true

# ---------------------------------------------------------------------
# Synthesis fileset. Flat names: the submit script rsyncs every source into the
# job dir alongside this .tcl, matching the rest of the probe family. The list
# and its order are hand-synced to rtl/synth_probe_avalon_attach.f.
# ---------------------------------------------------------------------
add_fileset QUARTUS_SYNTH QUARTUS_SYNTH fileset_quartus_synth
set_fileset_property QUARTUS_SYNTH TOP_LEVEL synth_probe_avalon_attach

proc fileset_quartus_synth { entity } {
    add_fileset_file lsu_pkg.sv        SYSTEM_VERILOG PATH lsu_pkg.sv
    add_fileset_file fifo_reg.sv       SYSTEM_VERILOG PATH fifo_reg.sv
    add_fileset_file mem_bus_wrapper.sv SYSTEM_VERILOG PATH mem_bus_wrapper.sv
    add_fileset_file synth_probe_avalon_attach.sv SYSTEM_VERILOG \
        PATH synth_probe_avalon_attach.sv TOP_LEVEL_FILE
}

# ---------------------------------------------------------------------
# Clock sink. Single clock domain at the SM's 150 MHz: the f2h port's MPFE
# crosses to the DRAM domain inside the HPS (spec §5.6.1 "Clocking"), so a
# CDC anywhere in the generated interconnect is a finding, not an expectation.
# ---------------------------------------------------------------------
add_interface clk clock end
set_interface_property clk ENABLED true
add_interface_port clk clk clk Input 1

# ---------------------------------------------------------------------
# Reset sink. The RTL reset is SYNCHRONOUS and active low; the assertion edge
# may be asynchronous (it comes from the HPS's h2f_reset in the system), so the
# sink is declared DEASSERT-synchronous and Platform Designer supplies the
# deassertion synchroniser. Any reset-controller logic it generates is REAL
# cost of this attach and belongs in the measurement.
# ---------------------------------------------------------------------
add_interface reset reset end
set_interface_property reset associatedClock    clk
set_interface_property reset synchronousEdges   DEASSERT
set_interface_property reset ENABLED            true
add_interface_port reset rst_n reset_n Input 1

# ---------------------------------------------------------------------
# The Avalon-MM master. Properties, in the order the RTL justifies them:
#
#   addressUnits SYMBOLS / bitsPerSymbol 8  -- avl_address is a byte address.
#   burstcountUnits WORDS                   -- burstcount counts 256-bit beats.
#   burstOnBurstBoundariesOnly true         -- req_addr_q is LINE_BYTES-aligned
#                                              by contract, so a 4-beat burst
#                                              of 32-byte words always starts on
#                                              a burst boundary.
#   constantBurstBehavior true              -- avl_address / avl_burstcount are
#                                              functions of state that only
#                                              advances on !avl_waitrequest, so
#                                              they hold for the whole burst.
#   linewrapBursts false                    -- incrementing bursts only.
#   readLatency 0 + a readdatavalid port    -- variable-latency pipelined reads;
#                                              order is the port's guarantee.
#   maximumPendingReadTransactions 12       -- lsu_pkg::MAX_READ_IDS (NUM_MSHRS
#                                              4 + COPY_MAX_INFLIGHT 8). The
#                                              hard port's slave declares 14, so
#                                              the master fits under it and no
#                                              throttling logic is warranted.
#   doStreamReads / doStreamWrites false    -- memory-mapped, not streaming.
#   setup/hold/waitTime                     -- the master honours waitrequest
#                                              cycle by cycle; these are the
#                                              standard master-side values.
#
# There is deliberately no write-response declaration: Avalon-MM posts writes
# and the wrapper synthesizes no ack (§5.6.1), and the absence of the channel
# is the whole contract.
# ---------------------------------------------------------------------
add_interface avm avalon start
set_interface_property avm addressUnits                    SYMBOLS
set_interface_property avm associatedClock                 clk
set_interface_property avm associatedReset                 reset
set_interface_property avm bitsPerSymbol                   8
set_interface_property avm burstOnBurstBoundariesOnly      true
set_interface_property avm burstcountUnits                 WORDS
set_interface_property avm constantBurstBehavior           true
set_interface_property avm doStreamReads                   false
set_interface_property avm doStreamWrites                  false
set_interface_property avm holdTime                        0
set_interface_property avm linewrapBursts                  false
set_interface_property avm maximumPendingReadTransactions  12
set_interface_property avm readLatency                     0
set_interface_property avm readWaitTime                    1
set_interface_property avm setupTime                       0
set_interface_property avm timingUnits                     Cycles
set_interface_property avm writeWaitTime                   0
set_interface_property avm ENABLED                         true

add_interface_port avm avl_address       address       Output 32
add_interface_port avm avl_read          read          Output 1
add_interface_port avm avl_write         write         Output 1
add_interface_port avm avl_burstcount    burstcount    Output 3
add_interface_port avm avl_byteenable    byteenable    Output 32
add_interface_port avm avl_writedata     writedata     Output 256
add_interface_port avm avl_readdata      readdata      Input  256
add_interface_port avm avl_readdatavalid readdatavalid Input  1
add_interface_port avm avl_waitrequest   waitrequest   Input  1

# ---------------------------------------------------------------------
# Stimulus conduit: the probe-harness shift-register input and the folded
# output. Exported to the system boundary and made VIRTUAL PINS by setup.tcl.
# ---------------------------------------------------------------------
add_interface stim conduit end
set_interface_property stim associatedClock clk
set_interface_property stim associatedReset reset
set_interface_property stim ENABLED         true
add_interface_port stim din  din  Input  1
add_interface_port stim dout dout Output 1
