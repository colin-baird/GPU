find_program(RISCV_CC
    NAMES riscv64-unknown-elf-gcc riscv32-unknown-elf-gcc riscv64-elf-gcc)

if(NOT RISCV_CC)
    message(STATUS "Skipping copy_engine_smoke benchmark target: RISC-V cross-compiler not found")
    return()
endif()

set(CES_KERNEL_ELF ${CMAKE_CURRENT_BINARY_DIR}/copy_engine_smoke_kernel.elf)

add_custom_command(
    OUTPUT ${CES_KERNEL_ELF}
    COMMAND ${RISCV_CC}
            -march=rv32im_zicsr
            -mabi=ilp32
            -nostdlib
            -nostartfiles
            -T ${CMAKE_CURRENT_SOURCE_DIR}/link.ld
            -o ${CES_KERNEL_ELF}
            ${CMAKE_CURRENT_SOURCE_DIR}/copy_engine_smoke_kernel.S
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/link.ld
        ${CMAKE_CURRENT_SOURCE_DIR}/copy_engine_smoke_kernel.S
    VERBATIM)

add_custom_target(copy_engine_smoke_kernel DEPENDS ${CES_KERNEL_ELF})

add_executable(copy_engine_smoke_bench copy_engine_smoke_bench.cpp)
add_dependencies(copy_engine_smoke_bench copy_engine_smoke_kernel)
target_link_libraries(copy_engine_smoke_bench PRIVATE gpu_sim_lib)
target_compile_definitions(copy_engine_smoke_bench PRIVATE CES_KERNEL_ELF="${CES_KERNEL_ELF}")

add_test(NAME copy_engine_smoke_bench COMMAND copy_engine_smoke_bench)
# Multi-warp variant: exercises the BARRIER promotion of CPWAIT visibility and
# concurrent descriptors from several warps through one command FIFO.
add_test(NAME copy_engine_smoke_bench_w4
         COMMAND copy_engine_smoke_bench --num-warps=4)
