# qsys-script authoring of the P29 attach system, `avalon_attach.qsys`.
#
# Usage (on the worker, inside the job dir):
#   qsys-script --script=build_system.tcl --search-path=.,$
#
# WHY A SCRIPT AND NOT A .qsys. A .qsys is generated XML with tool-version
# stamps and no place for rationale; this file is the versionable source, and
# the .qsys is a build artifact regenerated on every run. Nothing in the tree
# should ever hand-edit the XML.
#
# WHAT THE SYSTEM IS. Three instances and one connection that matters:
#
#   clk_150   altera_clock_bridge        the SM clock domain, 150 MHz intent
#   sm        synth_probe_avalon_attach  the real mem_bus_wrapper behind
#                                        registered stimulus (see its _hw.tcl)
#   hps       altera_hps                 the Cyclone V hard processor system,
#                                        with f2h_sdram0 as a 256-bit
#                                        Avalon-MM bidirectional port and
#                                        EVERYTHING else off
#
#   sm.avm -> hps.f2h_sdram0_data        the connection whose mm_interconnect
#                                        is the entire point of the probe
#
# The connection is made INSIDE the system deliberately: an exported master
# would generate no interconnect at all, which is the state the tree is
# already in and the state this probe exists to leave.
#
# RESET TOPOLOGY. The fabric reset is `hps.h2f_reset`, exactly as in the
# DE-10 Nano GHRD, so the master and the hard port's slave share one reset
# domain and Platform Designer has no reason to bridge between two. h2f_reset
# is asynchronous (`synchronousEdges none`), so a deassertion synchroniser is
# expected in the generated system; it is real cost of the attach and stays in
# the measurement. There is deliberately no external reset port: a clock BRIDGE
# rather than a clock SOURCE is instantiated precisely so the system carries no
# second, unused reset input to explain.
#
# DDR3 PARAMETERS. The f2h port's soft cost does not depend on a single DDR
# timing number: the memory parameters configure the HARD SDRAM controller and
# its HARD PHY, neither of which occupies fabric, and the mm_interconnect is
# generated from the Avalon interface properties alone. They are set anyway so
# the system describes the DE-10 Nano's actual memory rather than the
# component's 8-bit-device default -- a probe whose board configuration is
# fiction invites the wrong question later. The geometry values are the DE-10
# Nano's (1 GB DDR3-800, x32, 1.5 V, DM pins present, no ECC); the TIMING values
# are the JEDEC DDR3-800 speed bin, used because the board's exact part timings
# are not published in its board files, and conservative where they differ. Any
# of them being wrong changes DDR3 pin timing and nothing this probe reports.
package require -exact qsys 12.0

create_system avalon_attach
set_project_property DEVICE_FAMILY {Cyclone V}
set_project_property DEVICE        {5CSEBA6U23I7}
set_project_property HIDE_FROM_IP_CATALOG {true}

# ---------------------------------------------------------------------
# Clock bridge: the SM's 150 MHz domain, brought in from a top-level pin.
# The declared rate only tells Platform Designer what to write into its own
# generated SDC; the probe's clocks.sdc is what the fit is constrained by.
# A bridge, not a `clock_source`, so the system has exactly one clock port and
# no unused reset port (see RESET TOPOLOGY above).
# ---------------------------------------------------------------------
add_instance clk_150 altera_clock_bridge
set_instance_parameter_value clk_150 {EXPLICIT_CLOCK_RATE} {150000000.0}
set_instance_parameter_value clk_150 {NUM_CLOCK_OUTPUTS}   {1}

# ---------------------------------------------------------------------
# The SM-side master: the real mem_bus_wrapper.
# ---------------------------------------------------------------------
add_instance sm synth_probe_avalon_attach

# ---------------------------------------------------------------------
# The HPS, minimised to the one port under test.
#
# f2h_sdram0: "Avalon-MM Bidirectional" at 256 bits. That single choice claims
# 1 of the 6 f2h command ports and all 4 read + all 4 write 64-bit data ports
# (spec §5.6.1, and the component's own port arithmetic), which is why no
# second f2h_sdram port can exist beside it and why the design keeps ALL
# external traffic on this one port.
#
# Everything else OFF, so that every ALM in the report belongs to the attach:
#   F2S_Width 0        no FPGA-to-HPS AXI bridge
#   S2F_Width 0        no HPS-to-FPGA AXI bridge
#   LWH2F_Enable false no lightweight HPS-to-FPGA bridge
#   MPU_EVENTS_Enable  false; no standby/event conduit
#   no peripherals, no GPIO/LOANIO, no interrupts, no boot-from-FPGA,
#   no debug/trace (STM, CTI, TPIU), no test interface.
# ---------------------------------------------------------------------
add_instance hps altera_hps

set_instance_parameter_value hps {F2SDRAM_Type}  {"Avalon-MM Bidirectional"}
set_instance_parameter_value hps {F2SDRAM_Width} {256}

set_instance_parameter_value hps {F2S_Width}                {0}
set_instance_parameter_value hps {S2F_Width}                {0}
set_instance_parameter_value hps {LWH2F_Enable}             {false}
set_instance_parameter_value hps {MPU_EVENTS_Enable}        {0}
set_instance_parameter_value hps {F2SINTERRUPT_Enable}      {0}
set_instance_parameter_value hps {GP_Enable}                {0}
set_instance_parameter_value hps {DEBUGAPB_Enable}          {0}
set_instance_parameter_value hps {STM_Enable}               {0}
set_instance_parameter_value hps {CTI_Enable}               {0}
set_instance_parameter_value hps {TPIUFPGA_Enable}          {0}
set_instance_parameter_value hps {BOOTFROMFPGA_Enable}      {0}
set_instance_parameter_value hps {TEST_Enable}              {0}
set_instance_parameter_value hps {HLGPI_Enable}             {0}
set_instance_parameter_value hps {S2FCLK_COLDRST_Enable}    {0}
set_instance_parameter_value hps {S2FCLK_PENDINGRST_Enable} {0}
set_instance_parameter_value hps {F2SCLK_DBGRST_Enable}     {0}
set_instance_parameter_value hps {F2SCLK_WARMRST_Enable}    {0}
set_instance_parameter_value hps {F2SCLK_COLDRST_Enable}    {0}

# DDR3 memory configuration -- the DE-10 Nano's 1 GB DDR3-800 (see the header
# note on why none of this moves the number the probe reports).
set_instance_parameter_value hps {MEM_VENDOR}    {JEDEC}
set_instance_parameter_value hps {MEM_FORMAT}    {DISCRETE}
set_instance_parameter_value hps {MEM_VOLTAGE}   {1.5V DDR3}
set_instance_parameter_value hps {MEM_CLK_FREQ_MAX} {400.0}
set_instance_parameter_value hps {MEM_NUMBER_OF_DIMMS}         {1}
set_instance_parameter_value hps {MEM_NUMBER_OF_RANKS_PER_DIMM} {1}
set_instance_parameter_value hps {MEM_CK_WIDTH}        {1}
set_instance_parameter_value hps {MEM_DQ_WIDTH}        {32}
set_instance_parameter_value hps {MEM_DQ_PER_DQS}      {8}
set_instance_parameter_value hps {MEM_BANKADDR_WIDTH}  {3}
set_instance_parameter_value hps {MEM_ROW_ADDR_WIDTH}  {15}
set_instance_parameter_value hps {MEM_COL_ADDR_WIDTH}  {10}
set_instance_parameter_value hps {MEM_IF_DM_PINS_EN}   {1}
set_instance_parameter_value hps {AC_PARITY}           {0}
set_instance_parameter_value hps {RDIMM_CONFIG}        {0}
# JEDEC DDR3-800 speed-bin timings (see the header note: the board's own part
# timings are not published, these are the speed bin's, conservative where they
# differ, and none of them moves a fabric resource).
set_instance_parameter_value hps {MEM_TINIT_US} {500}
set_instance_parameter_value hps {MEM_TMRD_CK}  {4}
set_instance_parameter_value hps {MEM_TRAS_NS}  {37.5}
set_instance_parameter_value hps {MEM_TRCD_NS}  {15.0}
set_instance_parameter_value hps {MEM_TRP_NS}   {15.0}
set_instance_parameter_value hps {MEM_TREFI_US} {7.8}
set_instance_parameter_value hps {MEM_TRFC_NS}  {260.0}
set_instance_parameter_value hps {MEM_TWR_NS}   {15.0}
set_instance_parameter_value hps {MEM_TWTR}     {4}
set_instance_parameter_value hps {MEM_TFAW_NS}  {40.0}
set_instance_parameter_value hps {MEM_TRRD_NS}  {10.0}
set_instance_parameter_value hps {MEM_TRTP_NS}  {10.0}

# ---------------------------------------------------------------------
# Connections.
# ---------------------------------------------------------------------
add_connection clk_150.out_clk sm.clk
add_connection clk_150.out_clk hps.f2h_sdram0_clock
add_connection hps.h2f_reset sm.reset

# THE connection. Base address 0: the f2h_sdram slave is the whole 4 GB SDRAM
# window and the master's byte address maps onto it one for one, so no address
# decode or span adaptation is warranted -- if the fit shows decode logic,
# something in the two declarations disagreed.
add_connection sm.avm hps.f2h_sdram0_data
set_connection_parameter_value sm.avm/hps.f2h_sdram0_data baseAddress {0x0000}

# ---------------------------------------------------------------------
# Exports. The clock and the stimulus conduit become top-level ports of the
# generated system (setup.tcl makes the stimulus pair virtual and keeps the
# clock a real pin); the HPS `memory` conduit must be exported because it is
# the DDR3 interface's hard pins.
#
# There is NO `hps_io` export: with every peripheral disabled the component
# creates no such interface at all. That absence is the point of the
# minimisation -- an hps_io conduit would mean a peripheral is still on and its
# pin-mux logic is in the report.
# ---------------------------------------------------------------------
add_interface          clk clock sink
set_interface_property clk EXPORT_OF clk_150.in_clk
add_interface          stim conduit end
set_interface_property stim EXPORT_OF sm.stim
add_interface          memory conduit end
set_interface_property memory EXPORT_OF hps.memory

# ---------------------------------------------------------------------
save_system avalon_attach.qsys
