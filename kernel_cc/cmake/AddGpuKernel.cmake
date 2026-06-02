# ============================================================================
# AddGpuKernel.cmake — compile a CUDA-flavored C/C++ kernel to a RISC-V ELF.
#
# Mirrors the hand-written-assembly per-kernel pattern (a .S -> .elf custom
# command consumed by a C++ bench via a compile definition), but compiles C/C++
# with the kernel_cc runtime (crt0 + gpu.h + the configured linker script). A
# compiled kernel ELF is consumed by the existing benches/runner unchanged.
#
# Prerequisites (set once by the top-level CMakeLists before include()):
#   GPU_KERNEL_LD   — path to the configured linker script (gpu_kernel.ld)
#   KERNEL_CC_DIR   — path to the /kernel_cc source tree
#
# Usage:
#   add_gpu_kernel(gemv_cc_kernel SOURCES gemv_kernel.c)                # C, -O2 (default)
#   add_gpu_kernel(foo_kernel CXX SOURCES foo.cpp)                      # C++
#   add_gpu_kernel(mm_kernel SOURCES mm.c OPT -O1)                      # register-bound kernel
#   add_gpu_kernel(bar_kernel SOURCES a.c b.c OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/bar.elf)
#
# OPT selects the optimization level (default -O2). -O2 suits compute-bound
# kernels (it unrolls and software-pipelines). REGISTER-BOUND kernels can prefer
# -O1: -O2's loop-invariant motion hoists address bases into long-lived registers
# and, once they spill, each uniform spill scatters across the 32 per-lane stacks
# (32 cache lines), so -O1 (which hoists less) cuts DRAM traffic substantially.
# See resources/kernel_cc_programming_model.md.
# After the call, ${<target>_ELF} holds the ELF path (cache var) for use in
# target_compile_definitions(<bench> PRIVATE FOO_KERNEL_ELF="${<target>_ELF}").
# If no RISC-V cross-compiler is found, the function is a no-op (matches the
# existing assembly kernels, which also skip gracefully).
# ============================================================================

function(add_gpu_kernel ELF_TARGET)
    cmake_parse_arguments(K "CXX" "OPT;OUTPUT" "SOURCES" ${ARGN})

    if(NOT K_SOURCES)
        message(FATAL_ERROR "add_gpu_kernel(${ELF_TARGET}): SOURCES is required")
    endif()
    if(NOT K_OPT)
        set(K_OPT -O2)
    endif()

    if(NOT RISCV_CC)
        find_program(RISCV_CC
            NAMES riscv64-unknown-elf-gcc riscv32-unknown-elf-gcc riscv64-elf-gcc)
    endif()
    if(NOT RISCV_CC)
        message(STATUS "Skipping ${ELF_TARGET}: RISC-V cross-compiler not found")
        return()
    endif()

    if(K_OUTPUT)
        set(ELF ${K_OUTPUT})
    else()
        set(ELF ${CMAKE_CURRENT_BINARY_DIR}/${ELF_TARGET}.elf)
    endif()

    set(_crt0 ${KERNEL_CC_DIR}/runtime/crt0.S)
    set(_flags
        -march=rv32im_zicsr -mabi=ilp32
        ${K_OPT} -ffreestanding -nostdlib -nostartfiles -fno-builtin
        -I${KERNEL_CC_DIR}/include
        -ffunction-sections -fdata-sections -Wl,--gc-sections)
    if(K_CXX)
        list(APPEND _flags -std=gnu++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics)
    else()
        list(APPEND _flags -std=gnu11)
    endif()

    add_custom_command(
        OUTPUT ${ELF}
        COMMAND ${RISCV_CC} ${_flags} -T ${GPU_KERNEL_LD} -o ${ELF} ${_crt0} ${K_SOURCES}
        DEPENDS ${_crt0} ${GPU_KERNEL_LD} ${KERNEL_CC_DIR}/include/gpu.h ${K_SOURCES}
        COMMENT "Compiling GPU kernel ${ELF_TARGET} (C/C++ -> RISC-V ELF)"
        VERBATIM)

    add_custom_target(${ELF_TARGET} DEPENDS ${ELF})
    set(${ELF_TARGET}_ELF ${ELF} CACHE INTERNAL "ELF path for GPU kernel ${ELF_TARGET}")
endfunction()
