// PCIe ID definitions for cl_gpu_soc. Required for every CL design: the
// build script parses THIS file with a regex and copies the values into the
// AFI manifest, so the two `define lines must keep the literal
// 32'hXXXX_YYYY form.

`ifndef CL_ID_DEFINES
`define CL_ID_DEFINES

  // CL_SH_ID0
  //   31:16 PCIe Device ID
  //   15: 0 PCIe Vendor ID
  // Vendor 0x1D0F (Amazon) restricts the device ID to 0xF000-0xF0FF.
  `define CL_SH_ID0       32'hF00D_1D0F

  // CL_SH_ID1
  //   31:16 PCIe Subsystem ID
  //   15: 0 PCIe Subsystem Vendor ID
  `define CL_SH_ID1       32'h1D51_FEDC

`endif
