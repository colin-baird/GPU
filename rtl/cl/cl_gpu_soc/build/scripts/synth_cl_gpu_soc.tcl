# Out-of-context synthesis of the cl_gpu_soc custom logic.
#
# The sources are whatever encrypt.tcl copied into src_post_encryption --
# generated from rtl/cl_core.f, so this script never names a design file.

# Common header
source ${HDK_SHELL_DIR}/build/scripts/synth_cl_header.tcl


###############################################################################
print "Reading encrypted user source codes"
###############################################################################

read_verilog -sv [glob ${src_post_enc_dir}/*.{s,}v]

# cl_gpu_soc_defines.vh carries `CL_NAME, `DISABLE_VJTAG_DEBUG and the
# `CL_NUM_SMS strap. It is `include'd by the top from the same directory, but
# is declared global so a define-level override reaches every unit.
read_verilog -sv [glob ${src_post_enc_dir}/cl_gpu_soc_defines.vh]
set_property file_type {Verilog Header} [get_files ${src_post_enc_dir}/cl_gpu_soc_defines.vh]
set_property is_global_include true     [get_files ${src_post_enc_dir}/cl_gpu_soc_defines.vh]

read_verilog -sv [glob ${src_post_enc_dir}/cl_id_defines.vh]
set_property file_type {Verilog Header} [get_files ${src_post_enc_dir}/cl_id_defines.vh]


###############################################################################
print "Reading CL IP blocks"
###############################################################################

## HBM: the controller and the clocking IP cl_gpu_hbm_wrapper instantiates.
read_ip [ list \
  ${HDK_IP_SRC_DIR}/cl_hbm_mmcm/cl_hbm_mmcm.xci \
  ${HDK_IP_SRC_DIR}/cl_hbm/cl_hbm.xci
]

## DDR: sh_ddr is instantiated at DDR_PRESENT = 0, so no controller is built,
## but the IP must be readable for the block to elaborate.
read_ip [ list \
  ${HDK_IP_SRC_DIR}/cl_ddr4/cl_ddr4.xci
]

## AXI register slices: two AXI4-512 stages on the dma_pcis descent, two
## AXI4-Lite stages on the ocl descent, one AXI3-256 stage per HBM plane.
read_ip [ list \
  ${HDK_IP_SRC_DIR}/axi_register_slice/axi_register_slice.xci \
  ${HDK_IP_SRC_DIR}/axi_register_slice_light/axi_register_slice_light.xci \
  ${HDK_IP_SRC_DIR}/cl_axi3_256b_reg_slice/cl_axi3_256b_reg_slice.xci
]

## No SmartConnect BDs, no DDR interconnect, no clock-converter IP: every
## face this CL joins already matches in width and clock domain. No debug
## bridge / ILA / VIO either -- `DISABLE_VJTAG_DEBUG is set.


###############################################################################
print "Reading user constraints"
###############################################################################

read_xdc [ list \
  ${constraints_dir}/cl_synth_user.xdc \
  ${constraints_dir}/cl_timing_user.xdc
]

set_property PROCESSING_ORDER LATE [get_files cl_synth_user.xdc]
set_property PROCESSING_ORDER LATE [get_files cl_timing_user.xdc]


###############################################################################
print "Starting synthesizing customer design ${CL}"
###############################################################################
update_compile_order -fileset sources_1

# SM count. design/cl_gpu_soc_defines.vh defaults `CL_NUM_SMS to the
# deployment shape (8, all 32 HBM pseudo-channel ports consumed); setting the
# CL_NUM_SMS environment variable before the build overrides it without
# editing a source file, which is what the smaller plumbing-proof rounds
# need. The define is ifndef-guarded, so the command-line value wins.
set cl_verilog_defines [list XSDB_SLV_DIS]
if { [info exists ::env(CL_NUM_SMS)] } {
    set cl_num_sms $::env(CL_NUM_SMS)
    if { ![string is integer -strict $cl_num_sms] || $cl_num_sms < 1 || $cl_num_sms > 8 } {
        print "ERROR: CL_NUM_SMS must be an integer in 1..8 (32 HBM ports / 4 channels per SM); got '${cl_num_sms}'"
        exit 1
    }
    print "Elaborating ${CL} at CL_NUM_SMS = ${cl_num_sms}"
    lappend cl_verilog_defines "CL_NUM_SMS=${cl_num_sms}"
} else {
    print "Elaborating ${CL} at the cl_gpu_soc_defines.vh default SM count"
}

synth_design -mode out_of_context \
             -top ${CL} \
             -verilog_define ${cl_verilog_defines} \
             -part ${DEVICE_TYPE} \
             -keep_equivalent_registers


# Common footer
source ${HDK_SHELL_DIR}/build/scripts/synth_cl_footer.tcl
