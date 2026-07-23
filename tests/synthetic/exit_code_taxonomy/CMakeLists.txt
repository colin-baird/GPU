# End-to-end runner exit-code taxonomy test (spec §4.8.4 point 7, defect D8).
# Unlike the ELF-based synthetic benches, this driver generates its own tiny
# raw-binary kernels at run time (the loader dispatches on ELF magic, so a
# non-ELF flat word stream is loaded raw) and spawns the ACTUAL runner binary to
# observe process exit codes and the stderr PANIC diagnostic. No RISC-V
# cross-compiler is required, so this target is always built.

add_executable(exit_code_taxonomy_test exit_code_taxonomy_test.cpp)
target_link_libraries(exit_code_taxonomy_test PRIVATE gpu_sim_lib)
# gpu_sim_lib provides the gpu_sim/ include path (isa.h); add the runner include
# dir for runner/exit_codes.h (the shared taxonomy constants under test).
target_include_directories(exit_code_taxonomy_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../runner/include)
# The runner executable path, resolved at build time. This also makes the test
# depend on the runner so it is up to date before the test runs.
target_compile_definitions(exit_code_taxonomy_test PRIVATE
    RUNNER_BIN="$<TARGET_FILE:gpu_sim>")
add_dependencies(exit_code_taxonomy_test gpu_sim)

add_test(NAME exit_code_taxonomy_test COMMAND exit_code_taxonomy_test)
