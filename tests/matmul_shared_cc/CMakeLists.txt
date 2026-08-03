# C (kernel_cc) port of the matmul_shared kernel. Compiles
# kernel_cc/examples/matmul_legacy.c to a RISC-V ELF and runs it through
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
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c)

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
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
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
# retained as the permanent A/B correctness oracle for the descriptor path.
# Same source, same round structure and SMEM map; only the staging mechanism
# differs, so a bit-exact result from both builds directly validates the copy
# engine's TILE address function against the kernel's hand-written staging
# walk.
add_gpu_kernel(matmul_shared_simt_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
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

# MM_SHADOW_EPILOG variants: the fused/classic writeback epilog of SM tile N
# runs in the SHADOW of tile N+1's already-enqueued TMMAs, using the warp's
# SECOND TMEM accumulator parity. Same source, same results — only the
# tile-boundary schedule and the TMEM row map differ, so every registered
# shape must stay bit-exact and the same-warp TMEMRD hazard checker (fatal by
# default) must stay silent.
add_gpu_kernel(matmul_shared_shadow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES MM_SHADOW_EPILOG=1)
if(TARGET matmul_shared_shadow_cc_kernel)
    add_dependencies(matmul_shared_cc_bench matmul_shared_shadow_cc_kernel)
    add_test(NAME matmul_shared_shadow_w8 COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_shadow_cc_kernel_ELF} --num-warps=8)
    add_test(NAME matmul_shared_shadow_w4_ragged COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_shadow_cc_kernel_ELF} --num-warps=4
        --m=64 --n=128 --k=192)
    # Workload shape (the suite's matmul entry) and the degenerate K=64 shape,
    # where every round is a last round and the shadow launch is the only
    # cross-tile overlap the walk has.
    add_test(NAME matmul_shared_shadow_w8_workload COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_shadow_cc_kernel_ELF} --num-warps=8
        --m=64 --n=1024 --k=256)
    add_test(NAME matmul_shared_shadow_w1 COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_shadow_cc_kernel_ELF} --num-warps=1
        --m=64 --n=64 --k=64)
endif()

# MM_MT16 + MM_SHADOW_EPILOG: the 16-row sub-tile's parity is +/-16 rows, so
# the warp region is 32 rows and slot 15 lands at rows 240..255.
add_gpu_kernel(matmul_shared_mt16_shadow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES MM_MT16=1 MM_SHADOW_EPILOG=1)
if(TARGET matmul_shared_mt16_shadow_cc_kernel)
    add_dependencies(matmul_shared_cc_bench matmul_shared_mt16_shadow_cc_kernel)
    add_test(NAME matmul_shared_mt16_shadow_w8 COMMAND matmul_shared_cc_bench --mt16
        --kernel-elf=${matmul_shared_mt16_shadow_cc_kernel_ELF} --num-warps=8
        --m=32 --n=256 --k=192)
    add_test(NAME matmul_shared_mt16_shadow_w4 COMMAND matmul_shared_cc_bench --mt16
        --kernel-elf=${matmul_shared_mt16_shadow_cc_kernel_ELF} --num-warps=4
        --m=48 --n=128 --k=128)
endif()

# MM_SIMT_STAGE + MM_SHADOW_EPILOG: the staging-independence check. The shadow
# restructure only moves TMEM/TWAIT work, so it must compose with the SIMT
# staging oracle exactly as it does with the copy-engine path.
add_gpu_kernel(matmul_shared_simt_shadow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_legacy.c
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    DEFINES MM_SIMT_STAGE=1 MM_SHADOW_EPILOG=1)
if(TARGET matmul_shared_simt_shadow_cc_kernel)
    add_dependencies(matmul_shared_cc_bench matmul_shared_simt_shadow_cc_kernel)
    add_test(NAME matmul_shared_simt_shadow_w8 COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_simt_shadow_cc_kernel_ELF} --num-warps=8)
    add_test(NAME matmul_shared_simt_shadow_w1 COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_simt_shadow_cc_kernel_ELF} --num-warps=1)
    add_test(NAME matmul_shared_simt_shadow_w4_ragged COMMAND matmul_shared_cc_bench
        --kernel-elf=${matmul_shared_simt_shadow_cc_kernel_ELF} --num-warps=4
        --m=64 --n=128 --k=192)
endif()

# MM_WARP_SPEC variant: the WARP-SPECIALIZED execution shape. Warp 0 steers
# the whole 64x128 SM tile -- all copy-engine descriptors, all TMEMZ/TMMA in
# A-tile-major order, all CPWAIT/TWAIT -- while warps 1..7 drain the PREVIOUS
# TMEM parity's epilog inside the array's compute window, synchronized by one
# all-warp BARRIER per SM tile. Requires num_warps == 8 (--wspec enforces the
# fixed 64x128 tile rule: M % 64 == 0, N % 128 == 0, K % 64 == 0). This ELF is
# the CLASSIC (raw int32) epilog; the FUSED fleet epilogs (MM_FUSE 1/2/3,
# where the shape actually pays off) build in tests/gpt2_prefill_cc/ alongside
# the other fused variants and are gated by gpt2_prefill_cc_synth_wspec.
add_gpu_kernel(matmul_shared_wspec_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_gemm.c
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
if(TARGET matmul_shared_wspec_cc_kernel)
    add_dependencies(matmul_shared_cc_bench matmul_shared_wspec_cc_kernel)
    # Default shape (2 SM tiles down M), the suite's workload shape (8 SM tiles
    # across N), the ragged K%128==64 tail, an ODD tile count (the
    # barrier-count-invariant canary: a deadlock from mismatched arrivals shows
    # up as a max-cycles timeout), and the degenerate K=64 shape where every
    # round is a last round.
    add_test(NAME matmul_shared_wspec_w8 COMMAND matmul_shared_cc_bench --wspec
        --kernel-elf=${matmul_shared_wspec_cc_kernel_ELF} --num-warps=8)
    add_test(NAME matmul_shared_wspec_w8_workload COMMAND matmul_shared_cc_bench --wspec
        --kernel-elf=${matmul_shared_wspec_cc_kernel_ELF} --num-warps=8
        --m=64 --n=1024 --k=256)
    add_test(NAME matmul_shared_wspec_w8_ragged COMMAND matmul_shared_cc_bench --wspec
        --kernel-elf=${matmul_shared_wspec_cc_kernel_ELF} --num-warps=8
        --m=64 --n=128 --k=192)
    add_test(NAME matmul_shared_wspec_w8_odd_tiles COMMAND matmul_shared_cc_bench --wspec
        --kernel-elf=${matmul_shared_wspec_cc_kernel_ELF} --num-warps=8
        --m=192 --n=128 --k=192)
    add_test(NAME matmul_shared_wspec_w8_k64 COMMAND matmul_shared_cc_bench --wspec
        --kernel-elf=${matmul_shared_wspec_cc_kernel_ELF} --num-warps=8
        --m=128 --n=256 --k=64)
endif()

# NARROW warp-specialized variant: the same role split at a 16x128 SM tile.
# Warp 0 steers the whole tile -- all copy-engine descriptors, all TMEMZ/TMMA in
# A-tile-major order, all CPWAIT/TWAIT -- while warps 1..3 drain the PREVIOUS
# TMEM parity's raw int32 epilog inside the array's compute window, synchronized
# by one all-warp BARRIER per SM tile. Requires num_warps == 4 (--narrow
# enforces M % 16 == 0, N % 128 == 0, K % 64 == 0). Its C bytes must be
# bit-identical to the data-parallel MM_MT16 build's on every shape.
add_gpu_kernel(matmul_narrow_cc_kernel OPT -O1 REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/matmul_narrow.c
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
if(TARGET matmul_narrow_cc_kernel)
    add_dependencies(matmul_shared_cc_bench matmul_narrow_cc_kernel)
    # The ragged K%128==64 tail across 4 SM tiles, an ODD tile count (the
    # barrier-count-invariant canary: a deadlock from mismatched arrivals shows
    # up as a max-cycles timeout), and a decode-shaped single-M-tile run.
    add_test(NAME matmul_narrow_w4_ragged COMMAND matmul_shared_cc_bench --narrow
        --kernel-elf=${matmul_narrow_cc_kernel_ELF} --num-warps=4
        --m=32 --n=256 --k=192)
    add_test(NAME matmul_narrow_w4_odd_tiles COMMAND matmul_shared_cc_bench --narrow
        --kernel-elf=${matmul_narrow_cc_kernel_ELF} --num-warps=4
        --m=48 --n=128 --k=128)
    add_test(NAME matmul_narrow_w4_decode COMMAND matmul_shared_cc_bench --narrow
        --kernel-elf=${matmul_narrow_cc_kernel_ELF} --num-warps=4
        --m=16 --n=2304 --k=768)
endif()

# Engine-staged default build: the same warp-count / ragged-tail coverage the
# oracle variant gets, so the two are compared on identical shapes.
add_test(NAME matmul_shared_cc_w4_ragged COMMAND matmul_shared_cc_bench
    --num-warps=4 --m=64 --n=128 --k=192)
add_test(NAME matmul_shared_cc_w1 COMMAND matmul_shared_cc_bench
    --num-warps=1 --m=64 --n=64 --k=128)
