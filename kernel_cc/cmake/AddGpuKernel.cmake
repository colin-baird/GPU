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
    cmake_parse_arguments(K
        "CXX;NO_SPILL_INTERLEAVE;REQUIRE_SPILL_INTERLEAVE"
        "OPT;OUTPUT" "SOURCES;INCLUDES;DEFINES" ${ARGN})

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

    # The divergence instrumentation pass runs between compilation and
    # assembly (compile -S -> instrument -> assemble/link), so a Python 3
    # interpreter is as much a build prerequisite as the cross-compiler.
    if(NOT GPU_KERNEL_PYTHON3)
        find_program(GPU_KERNEL_PYTHON3 NAMES python3)
    endif()
    if(NOT GPU_KERNEL_PYTHON3)
        message(STATUS "Skipping ${ELF_TARGET}: python3 (divergence pass) not found")
        return()
    endif()

    set(_crt0 ${KERNEL_CC_DIR}/runtime/crt0.S)
    set(_spill_pass ${CMAKE_SOURCE_DIR}/tools/spill_interleave_pass.py)
    set(_divergence_pass ${CMAKE_SOURCE_DIR}/tools/divergence_pass.py)
    # -fno-jump-tables: a lane-varying switch must not become an indirect
    # jump the pass's CFG cannot see through (non-uniform JALR is UB; spec
    # 2.6). -fno-optimize-sibling-calls: a tail call is a cross-function
    # CFG edge the per-function IPDOM instrumentation cannot balance.
    set(_flags
        -march=rv32im_zicsr -mabi=ilp32
        ${K_OPT} -ffreestanding -nostdlib -nostartfiles -fno-builtin
        -fno-jump-tables -fno-optimize-sibling-calls
        -I${KERNEL_CC_DIR}/include
        -ffunction-sections -fdata-sections -Wl,--gc-sections)
    # INCLUDES: extra -I directories (e.g. a per-bench shared-constants header
    # that must resolve identically for the kernel and its C++ harness; see
    # tests/mlp_forward_cc/CMakeLists.txt).
    foreach(_inc ${K_INCLUDES})
        list(APPEND _flags -I${_inc})
    endforeach()
    # DEFINES: extra preprocessor -D flags (e.g. re-dimensioning a
    # dimension-parameterized kernel for a smaller CI config; the kernel's shared
    # params header must guard the overridable macros with #ifndef). Backward
    # compatible: kernels that pass no DEFINES compile exactly as before.
    foreach(_def ${K_DEFINES})
        list(APPEND _flags -D${_def})
    endforeach()
    if(K_CXX)
        list(APPEND _flags -std=gnu++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics)
    else()
        list(APPEND _flags -std=gnu11)
    endif()

    # Spill-interleave pass options (default: enabled, non-required).
    #   NO_SPILL_INTERLEAVE      -- skip the stage entirely (compile straight
    #                               to the divergence pass, as before).
    #   REQUIRE_SPILL_INTERLEAVE -- pass --require so a source change that
    #                               trips a bail fails the build loudly rather
    #                               than silently regressing to scattered spills.
    set(_spill_require_flag)
    if(K_REQUIRE_SPILL_INTERLEAVE)
        set(_spill_require_flag --require)
    endif()

    # Stage 1..3 per source file: compile to assembly, interleave per-lane
    # spills (spill_interleave_pass.py rewrites off(sp) accesses to be
    # tp-relative so uniform spills coalesce; project-plans/spill-interleave-pass.md),
    # then insert SETRPC/JOIN reconvergence points (divergence_pass.py computes
    # per-function immediate post-dominators; spec 2.6). The spill pass runs
    # BEFORE the divergence pass so its inserted li/add ALU ops are plain
    # instructions the divergence CFG/span analysis handles natively. crt0.S
    # is hand-written, warp-uniform by construction, initialises tp, and stays
    # uninstrumented by both passes.
    set(_instrumented_sources)
    foreach(_src ${K_SOURCES})
        get_filename_component(_src_name ${_src} NAME_WE)
        set(_raw_s ${CMAKE_CURRENT_BINARY_DIR}/${ELF_TARGET}_${_src_name}.s)
        set(_spill_s ${CMAKE_CURRENT_BINARY_DIR}/${ELF_TARGET}_${_src_name}.spill.s)
        set(_div_s ${CMAKE_CURRENT_BINARY_DIR}/${ELF_TARGET}_${_src_name}.div.s)
        add_custom_command(
            OUTPUT ${_raw_s}
            COMMAND ${RISCV_CC} ${_flags} -S -o ${_raw_s} ${_src}
            DEPENDS ${_src} ${KERNEL_CC_DIR}/include/gpu.h
            # Scan the kernel's #includes so a params header (or a wrapper's
            # #include of a shared kernel body, e.g. requant_epilog_gelu_kernel.c)
            # re-triggers the compile. Without this a header-only change leaves a
            # STALE ELF behind and the bench silently runs the previous kernel.
            IMPLICIT_DEPENDS C ${_src}
            COMMENT "Compiling ${_src_name} to assembly (stage 1/4)"
            VERBATIM)
        if(K_NO_SPILL_INTERLEAVE)
            set(_pre_div ${_raw_s})
        else()
            add_custom_command(
                OUTPUT ${_spill_s}
                COMMAND ${GPU_KERNEL_PYTHON3} ${_spill_pass} ${_spill_require_flag} ${_raw_s} -o ${_spill_s}
                DEPENDS ${_raw_s} ${_spill_pass}
                COMMENT "Interleaving per-lane spills in ${_src_name} (stage 2/4)"
                VERBATIM)
            set(_pre_div ${_spill_s})
        endif()
        add_custom_command(
            OUTPUT ${_div_s}
            COMMAND ${GPU_KERNEL_PYTHON3} ${_divergence_pass} ${_pre_div} -o ${_div_s}
            DEPENDS ${_pre_div} ${_divergence_pass}
            COMMENT "Instrumenting ${_src_name} with SETRPC/JOIN (stage 3/4)"
            VERBATIM)
        list(APPEND _instrumented_sources ${_div_s})
    endforeach()

    add_custom_command(
        OUTPUT ${ELF}
        COMMAND ${RISCV_CC} ${_flags} -T ${GPU_KERNEL_LD} -o ${ELF} ${_crt0} ${_instrumented_sources}
        DEPENDS ${_crt0} ${GPU_KERNEL_LD} ${_instrumented_sources}
        COMMENT "Assembling and linking GPU kernel ${ELF_TARGET} (stage 4/4)"
        VERBATIM)

    add_custom_target(${ELF_TARGET} DEPENDS ${ELF})
    set(${ELF_TARGET}_ELF ${ELF} CACHE INTERNAL "ELF path for GPU kernel ${ELF_TARGET}")
endfunction()
