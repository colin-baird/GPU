ifndef HDK_COMMON_DIR
  $(error Environment variable HDK_COMMON_DIR not set. Please source hdk_setup.sh)
endif

include $(HDK_COMMON_DIR)/verif/tb/scripts/Makefile.header.inc

# top.xsim.f names sources outside $CL_DIR/design (the whole cl_core tree),
# and it is generated from rtl/cl_core.f by build/scripts/gen_encrypt_tcl.py.
# The HDK's own generator only globs design/, so it must stay switched off.
export DONT_GENERATE_FILE_LIST := 1

### Files required to do C cosimulation
C_FILES = $(C_SDK_USR_UTILS_DIR)/sh_dpi_tasks.c $(C_COMMON_DIR)/src/fpga_pci_sv.c
C_INCLUDE_DIRS = $(C_SDK_USR_INC_DIR) $(C_SDK_USR_UTILS_DIR) $(C_COMMON_DIR)/include $(C_COMMON_DIR)/src $(C_INC_DIR) $(C_HEADER_INCLUDE_DIR)

### Test targets are listed in Makefile.tests
REGRESSION_TEST_LIST = ${DEFAULT_REGRESSION_TEST_LIST_COLLECTION}

regression: run_regression log_regression_results print_regression_results

include $(HDK_COMMON_DIR)/verif/tb/scripts/Makefile.common.inc
