# C (kernel_cc) port of the matmul_shared kernel. Compiles
# kernel_cc/examples/matmul_shared_kernel.c to a RISC-V ELF and runs it through
# the same harness as the assembly matmul_shared, so the two can be A/B
# compared. Skips gracefully if no RISC-V cross-compiler.
# -O1: this kernel is register-bound (per-warp switch arms carrying the whole
# K-strip round loop). At -O2, loop-invariant motion hoists address bases into
# long-lived registers that then spill, and each uniform spill scatters across
# the 32 per-lane stacks (32 cache lines), inflating DRAM traffic. Together
# with the source-level register discipline (call-free round path, pinned
# outer live set, CSR rematerialization -- see the kernel's header and
# resources/kernel_cc_programming_model.md sec 3), -O1 lands within ~1.4x of
# the hand-written assembly on prefill-shaped runs. Re-measure BOTH -O1 and
# -O2 and the spill count after any change: allocation at this register
# pressure is fragile.
add_gpu_kernel(matmul_shared_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_shared_kernel.c)

if(NOT TARGET matmul_shared_cc_kernel)
    return()
endif()

add_executable(matmul_shared_cc_bench matmul_shared_cc_bench.cpp)
add_dependencies(matmul_shared_cc_bench matmul_shared_cc_kernel)
target_link_libraries(matmul_shared_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(matmul_shared_cc_bench PRIVATE MATMUL_SHARED_CC_KERNEL_ELF="${matmul_shared_cc_kernel_ELF}")

add_test(NAME matmul_shared_cc_bench COMMAND matmul_shared_cc_bench)

# MM_MT16 variant: 16-row per-warp sub-tiles (SM tile 16*m_bands x 128) for
# narrow-M shapes — the last-token-only lm_head pads M to 32 instead of 64,
# halving the padded tensor work. Same source, DEFINES-selected; hot staging
# paths require num_warps >= 4 (bench --mt16 enforces the relaxed M rule).
add_gpu_kernel(matmul_shared_mt16_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_shared_kernel.c
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES MM_MT16=1)
if(TARGET matmul_shared_mt16_cc_kernel)
    add_dependencies(matmul_shared_cc_bench matmul_shared_mt16_cc_kernel)
    # Full-warp + 4-warp coverage, K%128==0 and the ragged K%128==64 tail.
    add_test(NAME matmul_shared_mt16_w8 COMMAND matmul_shared_cc_bench --mt16
        --kernel-elf=${matmul_shared_mt16_cc_kernel_ELF} --num-warps=8
        --m=32 --n=256 --k=192)
    add_test(NAME matmul_shared_mt16_w4 COMMAND matmul_shared_cc_bench --mt16
        --kernel-elf=${matmul_shared_mt16_cc_kernel_ELF} --num-warps=4
        --m=48 --n=128 --k=128)
endif()

# MM_SIMT_STAGE variant: the pre-copy-engine cooperative load+SHST staging,
# retained as the permanent A/B correctness oracle for the descriptor path
# (project-plans/swiftly-ferrying-osprey.md Phase 4). Same source, same round
# structure and SMEM map; only the staging mechanism differs, so a bit-exact
# result from both builds directly validates the copy engine's TILE address
# function against the kernel's hand-written staging walk.
add_gpu_kernel(matmul_shared_simt_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_shared_kernel.c
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES MM_SIMT_STAGE=1)
if(TARGET matmul_shared_simt_cc_kernel)
    add_dependencies(matmul_shared_cc_bench matmul_shared_simt_cc_kernel)
    # Warp-count sweep + the ragged K%128==64 tail on the oracle build.
    add_test(NAME matmul_shared_simt_w8 COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_simt_cc_kernel_ELF} --num-warps=8)
    add_test(NAME matmul_shared_simt_w4_ragged COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_simt_cc_kernel_ELF} --num-warps=4
        --m=64 --n=128 --k=192)
    add_test(NAME matmul_shared_simt_w1 COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_simt_cc_kernel_ELF} --num-warps=1
        --m=64 --n=64 --k=128)
endif()

# Engine-staged default build: the same warp-count / ragged-tail coverage the
# oracle variant gets, so the two are compared on identical shapes.
add_test(NAME matmul_shared_cc_w4_ragged COMMAND matmul_shared_cc_bench
    --num-warps=4 --m=64 --n=128 --k=192)
add_test(NAME matmul_shared_cc_w1 COMMAND matmul_shared_cc_bench
    --num-warps=1 --m=64 --n=64 --k=128)
