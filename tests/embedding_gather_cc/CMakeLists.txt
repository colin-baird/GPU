# C (kernel_cc) port of the embedding_gather kernel. Compiles
# kernel_cc/examples/embedding_gather_kernel.c to a RISC-V ELF (through the
# spill-interleave + divergence passes) and runs it through the same harness as
# the assembly embedding_gather, so the two can be A/B compared. Skips
# gracefully if no RISC-V cross-compiler / python3.
# -O2 (default): the kernel is memory-bound (a pure gather-copy loop with a
# uniform, arg-derived trip count); it compiles with zero stack spills.
# REQUIRE_SPILL_INTERLEAVE: the source has no address-taken locals, so the
# spill-interleave pass runs cleanly (no bail) today; --require makes any future
# edit that trips a bail fail the build loudly rather than silently regress.
add_gpu_kernel(embedding_gather_cc_kernel REQUIRE_SPILL_INTERLEAVE
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/embedding_gather_kernel.c)

if(NOT TARGET embedding_gather_cc_kernel)
    return()
endif()

add_executable(embedding_gather_cc_bench embedding_gather_cc_bench.cpp)
add_dependencies(embedding_gather_cc_bench embedding_gather_cc_kernel)
target_link_libraries(embedding_gather_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(embedding_gather_cc_bench PRIVATE
    EMBEDDING_GATHER_KERNEL_ELF="${embedding_gather_cc_kernel_ELF}")

add_test(NAME embedding_gather_cc_bench COMMAND embedding_gather_cc_bench)
