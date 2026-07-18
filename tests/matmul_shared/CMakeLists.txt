find_program(RISCV_CC
    NAMES riscv64-unknown-elf-gcc riscv32-unknown-elf-gcc riscv64-elf-gcc)

if(NOT RISCV_CC)
    message(STATUS "Skipping matmul_shared benchmark target: RISC-V cross-compiler not found")
    return()
endif()

set(MATMUL_SHARED_KERNEL_ELF ${CMAKE_CURRENT_BINARY_DIR}/matmul_shared_kernel.elf)

add_custom_command(
    OUTPUT ${MATMUL_SHARED_KERNEL_ELF}
    COMMAND ${RISCV_CC}
            -march=rv32im_zicsr
            -mabi=ilp32
            -nostdlib
            -nostartfiles
            -I ${CMAKE_SOURCE_DIR}/tests/common
            -T ${CMAKE_CURRENT_SOURCE_DIR}/link.ld
            -o ${MATMUL_SHARED_KERNEL_ELF}
            ${CMAKE_CURRENT_SOURCE_DIR}/matmul_shared_kernel.S
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/link.ld
        ${CMAKE_CURRENT_SOURCE_DIR}/matmul_shared_kernel.S
        ${CMAKE_SOURCE_DIR}/tests/common/tensor_isa_macros.inc
    VERBATIM)

add_custom_target(matmul_shared_kernel DEPENDS ${MATMUL_SHARED_KERNEL_ELF})

add_executable(matmul_shared_bench matmul_shared_bench.cpp)
add_dependencies(matmul_shared_bench matmul_shared_kernel)
target_link_libraries(matmul_shared_bench PRIVATE gpu_sim_lib)
target_compile_definitions(matmul_shared_bench PRIVATE
    MATMUL_SHARED_KERNEL_ELF="${MATMUL_SHARED_KERNEL_ELF}")

add_test(NAME matmul_shared_bench COMMAND matmul_shared_bench)
