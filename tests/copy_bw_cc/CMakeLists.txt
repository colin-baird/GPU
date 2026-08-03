# Pure copy-engine (operand tile fetcher) bandwidth probe. Streams global memory
# into the scratchpad through the async copy engine with no consumer, so the
# achieved read bandwidth is bounded by the engine's outstanding-read budget and
# external memory rather than by a downstream unit's drain rate. Its reason for
# existing is that a matmul cannot answer that question: there the systolic
# array paces the fetcher, and the bandwidth observed is demand-limited.
add_gpu_kernel(copy_bw_cc_kernel OPT -O1
    SOURCES ${CMAKE_SOURCE_DIR}/kernel_cc/examples/copy_bw_kernel.c)

if(NOT TARGET copy_bw_cc_kernel)
    return()
endif()

add_executable(copy_bw_cc_bench copy_bw_cc_bench.cpp)
add_dependencies(copy_bw_cc_bench copy_bw_cc_kernel)
target_link_libraries(copy_bw_cc_bench PRIVATE gpu_sim_lib)
target_compile_definitions(copy_bw_cc_bench PRIVATE
    COPY_BW_CC_KERNEL_ELF="${copy_bw_cc_kernel_ELF}")

# Smoke gate: the fixed backend at the default inflight budget must move every
# requested byte and report a plausible rate.
add_test(NAME copy_bw_cc_bench COMMAND copy_bw_cc_bench --descriptors=64)
