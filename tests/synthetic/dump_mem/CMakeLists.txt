# End-to-end coverage of the runner's --dump-mem memory-capture flag. Like the
# exit-code taxonomy driver, this generates its own tiny raw-binary kernels at
# run time (the loader dispatches on ELF magic, so a non-ELF flat word stream
# is loaded raw) and spawns the ACTUAL runner binary to observe exit codes and
# the bytes that reach the dump files. No RISC-V cross-compiler is required, so
# this target is always built.

add_executable(dump_mem_test dump_mem_test.cpp)
target_link_libraries(dump_mem_test PRIVATE gpu_sim_lib)
# gpu_sim_lib provides the gpu_sim/ include path (isa.h); add the runner
# include dir for runner/exit_codes.h (the shared taxonomy constants asserted).
target_include_directories(dump_mem_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../runner/include)
# The runner executable path, resolved at build time. This also makes the test
# depend on the runner so it is up to date before the test runs.
target_compile_definitions(dump_mem_test PRIVATE
    RUNNER_BIN="$<TARGET_FILE:gpu_sim>")
add_dependencies(dump_mem_test gpu_sim)

add_test(NAME dump_mem_test COMMAND dump_mem_test)
