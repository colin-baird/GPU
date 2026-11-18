# The multi-SM SoC (spec 4.9.1, 6.8) and the F2 memory path and control plane
# (spec 5.6.2, 6.1-6.8 at soc scope). Fit home: the Vivado flow.

rtl_units(gbar_sync_node mem_port_link mem_port_splitter soc_top
          avl_axi3_bridge soc_csr load_bridge load_router host_data_bridge
          hbm_port_mux cl_core)
rtl_unit_variant(gbar_sync_node_eight gbar_sync_node -GNUM_SMS=8)
rtl_unit_variant(mem_port_link_one_stage mem_port_link -GSTAGES=1 -GFIFO_DEPTH=8 -GSTOP_AT=4)
rtl_unit_variant(mem_port_link_three_stage mem_port_link -GSTAGES=3 -GSTOP_AT=8)
# One channel folds the splitter's decode to a constant.
rtl_unit_variant(mem_port_splitter_one_channel mem_port_splitter -GNUM_CHANNELS=1)
rtl_unit_variant(mem_port_splitter_eight mem_port_splitter -GNUM_CHANNELS=8 -GCH_SEL_LSB=12)
rtl_unit_variant(soc_top_one_channel soc_top -GNUM_CHANNELS=1)
# The local-harness addressing (zero-extended passthrough); the default is the
# deployment's slice remap.
rtl_unit_variant(avl_axi3_bridge_passthru avl_axi3_bridge -GSLICE_REMAP=0)
rtl_unit_variant(cl_core_passthru cl_core -GSLICE_REMAP=0)
# The deployment wrapper's elaboration with the shell's 16-bit dma_pcis IDs.
# Lint only: a Verilation at this SM count is a tier-2 cost.
rtl_unit_variant(cl_core_deploy cl_core -GNUM_SMS=8 -GLD_ID_W=16)

# The F2 vendor wrapper's stub-based lint (cl/cl_gpu_soc/verif/lint.sh) needs
# the aws-fpga HDK sources, so it registers only where a clone exists:
# AWS_FPGA_REPO_DIR, or ~/aws-fpga.
if(DEFINED ENV{AWS_FPGA_REPO_DIR})
    set(_aws_fpga_dir "$ENV{AWS_FPGA_REPO_DIR}")
else()
    set(_aws_fpga_dir "$ENV{HOME}/aws-fpga")
endif()
if(EXISTS "${_aws_fpga_dir}/hdk/common/shell_stable/design/interfaces/cl_ports.vh")
    foreach(_cl_sms 8 1)
        add_test(NAME rtl_lint_cl_gpu_soc_sms${_cl_sms}
                 COMMAND ${RTL_ROOT}/cl/cl_gpu_soc/verif/lint.sh -DCL_NUM_SMS=${_cl_sms})
        set_tests_properties(rtl_lint_cl_gpu_soc_sms${_cl_sms} PROPERTIES
            ENVIRONMENT "AWS_FPGA_REPO_DIR=${_aws_fpga_dir}")
        rtl_label(rtl_l0 rtl_lint_cl_gpu_soc_sms${_cl_sms})
    endforeach()
    add_test(NAME rtl_cl_gpu_soc_filelist_fresh
             COMMAND python3 ${RTL_ROOT}/cl/cl_gpu_soc/build/scripts/gen_encrypt_tcl.py --check)
    rtl_label(rtl_l0 rtl_cl_gpu_soc_filelist_fresh)
endif()

if(NOT RTL_TBS)
    return()
endif()

# SMOKE coverage only for the barrier join, the bridge and cl_core; the link
# and the splitter have directed suites. Expectations come from spec text and
# the module headers, never the DUT.
add_rtl_tb(gbar_sync_node ASSERT ARGS -GNUM_SMS=2)
# The FIFO checker rides along: only the link produces its stale-stop profile.
add_rtl_tb(mem_port_link SVA fifo_mlab INCLUDES mem_common ASSERT)

# CH_SEL_LSB=7 is the tightest legal map, so short stimulus spans every channel.
add_rtl_tb(mem_port_splitter SVA mem_port_splitter fifo_reg fifo_ram INCLUDES mem_common
           ASSERT ARGS -GNUM_CHANNELS=4 -GCH_SEL_LSB=7)
add_rtl_tb(mem_port_splitter_directed SRC tb/mem_port_splitter/tb_mem_port_splitter_directed.cpp
           FLIST mem_port_splitter.f SVA mem_port_splitter fifo_reg fifo_ram
           INCLUDES mem_common mem_port_splitter ASSERT VARIANTS
           "|-GNUM_CHANNELS=4 -GCH_SEL_LSB=7" "one|-GNUM_CHANNELS=1 -GCH_SEL_LSB=7")
# NO_WR_HOLD, ADMIT_EVERY_BEAT and IDLE_NO_WR share the one scenario that
# withholds completions, the only place their clauses are observable.
add_rtl_mutation_gate(mem_port_splitter SUITE MemPortSplitter
    INCLUDES mem_common mem_port_splitter ARGS -GNUM_CHANNELS=4 -GCH_SEL_LSB=7 ARMS
    "CH_DECODE_SHIFT|a stalled channel holds its command and never blocks another channel"
    "SKID_ROOM_ANY|a stalled channel holds its command and never blocks another channel"
    "NO_WR_HOLD|the write-admission gate holds only a new burst at the bound and never a read"
    "ADMIT_EVERY_BEAT|the write-admission gate holds only a new burst at the bound and never a read"
    "PRESENT_ANY_CHANNEL|a later read on a fast channel never overtakes an older one"
    "TICKET_POP_EARLY|forty-four beats buffered on one channel behind an older ticket are all presented in order"
    "IDLE_NO_WR|the write-admission gate holds only a new burst at the bound and never a read")

# Two real clocks at the deployment ratio 250:450, in passthrough addressing.
add_rtl_tb(avl_axi3_bridge INCLUDES mem_common ASSERT ARGS -GSLICE_REMAP=0)
# Driven as the host drives it, five launches on one powered-up instance. The
# .vlt makes the issue-pop plane and the CSR's issue inhibit readable here.
add_rtl_tb(cl_core INCLUDES mem_common EXTRA tb/cl_core/cl_core_probe.vlt
           ASSERT ARGS -GSLICE_REMAP=0 -GCH_SEL_LSB=12)
