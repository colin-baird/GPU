#!/usr/bin/env bash
# L0 gate for the CL wrapper: verilator --lint-only over cl_gpu_soc.sv, the
# real cl_core file list, the real HDK library sources it instantiates, and
# the blackbox stubs for the Xilinx IP (which only the Vivado flow has).
#
# -Wall applies to OUR sources. Warnings inside the HDK sources and the
# stubs are waived by path in verif/stubs/hdk_waivers.vlt -- never globally,
# so a warning in cl_gpu_soc.sv still fails the run.
#
# The HDK clone root comes from AWS_FPGA_REPO_DIR (default /home/dev/aws-fpga)
# and must be at the same release as the build host's.
#
# Usage: verif/lint.sh [extra verilator args]
#   e.g. verif/lint.sh -DCL_NUM_SMS=1     (the simulation elaboration)
set -euo pipefail

CL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RTL_DIR="$(cd "${CL_DIR}/../.." && pwd)"
HDK_REPO="${AWS_FPGA_REPO_DIR:-/home/dev/aws-fpga}"

HDK_COMMON="${HDK_REPO}/hdk/common"
HDK_SHELL_DESIGN="${HDK_COMMON}/shell_stable/design"

if [[ ! -f "${HDK_SHELL_DESIGN}/interfaces/cl_ports.vh" ]]; then
  echo "error: no HDK clone at ${HDK_REPO} (set AWS_FPGA_REPO_DIR)" >&2
  exit 1
fi

VERILATOR="${VERILATOR:-verilator}"

# The core's canonical file list, paths relative to rtl/.
mapfile -t CORE_FILES < <(
  grep -v '^[[:space:]]*\(#\|$\)' "${RTL_DIR}/cl_core.f" |
  sed "s|^|${RTL_DIR}/|"
)

HDK_FILES=(
  "${HDK_COMMON}/lib/interfaces.sv"
  "${HDK_COMMON}/lib/lib_pipe.sv"
)

STUB_FILES=(
  "${CL_DIR}/verif/stubs/cl_hbm.sv"
  "${CL_DIR}/verif/stubs/cl_hbm_mmcm.sv"
  "${CL_DIR}/verif/stubs/sh_ddr.sv"
  "${CL_DIR}/verif/stubs/sync.sv"
  "${CL_DIR}/verif/stubs/xpm_cdc_async_rst.sv"
  "${CL_DIR}/verif/stubs/axi_register_slice.sv"
  "${CL_DIR}/verif/stubs/axi_register_slice_light.sv"
  "${CL_DIR}/verif/stubs/cl_axi3_256b_reg_slice.sv"
)

exec "${VERILATOR}" --lint-only -Wall \
  --top-module cl_gpu_soc \
  "+incdir+${HDK_SHELL_DESIGN}/interfaces" \
  "+incdir+${CL_DIR}/design" \
  "${CL_DIR}/verif/stubs/hdk_waivers.vlt" \
  "${HDK_FILES[@]}" \
  "${STUB_FILES[@]}" \
  "${CORE_FILES[@]}" \
  "${CL_DIR}/design/cl_gpu_hbm_wrapper.sv" \
  "${CL_DIR}/design/cl_gpu_soc.sv" \
  "$@"
