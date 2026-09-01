// Defines for the cl_gpu_soc custom logic.

`ifndef CL_GPU_SOC_DEFINES
`define CL_GPU_SOC_DEFINES

  // The module name of the CL design. The HDK simulation top instantiates
  // `CL_NAME, and the build's --cl argument must match it (and the CL
  // directory's basename).
  `define CL_NAME cl_gpu_soc

  // No Virtual JTAG / ILA / VIO in this CL: the debug bridge, its ILA cores
  // and the VIO are all omitted, and the shell's JTAG pins are tied off.
  `define DISABLE_VJTAG_DEBUG

  // How many SMs `cl_core` elaborates. The deployment shape is 8 (all 32 HBM
  // pseudo-channel ports consumed, four per SM); the simulation elaboration
  // overrides this to 1 from the command line, because shell wiring is
  // SM-count-independent and an 8-SM XSIM elaboration is impractical.
  `ifndef CL_NUM_SMS
    `define CL_NUM_SMS 8
  `endif

`endif
