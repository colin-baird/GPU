cmake_minimum_required(VERSION 3.16)

# Runner library (backend abstraction + concrete backends)
add_library(runner_lib
    src/backend.cpp
    src/memory_dump.cpp
    src/backends/perf_sim_backend.cpp
)

target_include_directories(runner_lib PUBLIC include)
target_link_libraries(runner_lib PUBLIC gpu_sim_lib)

# The RTL backend rides on the Verilated full-SM harness, which
# rtl/harness/sm_top builds only when Verilator is present. Without it the
# runner builds exactly as before and `--backend=rtl` reports the missing
# toolchain (src/backend.cpp).
#
# The x0 variant is the one linked here: `--x-assign unique` exists to make an
# X-dependence visibly non-deterministic inside a testbench, which is not a
# property a program runner wants.
if(TARGET sm_top_harness)
    target_sources(runner_lib PRIVATE src/backends/rtl_backend.cpp)
    target_compile_definitions(runner_lib PRIVATE RUNNER_HAVE_RTL_BACKEND)
    target_link_libraries(runner_lib PRIVATE sm_top_harness)
endif()

# The multi-SM RTL backend rides on the Verilated soc harness the same way.
# Both harness libraries carry their own Verilator model under a distinct
# PREFIX (Vsm_top / Vsoc_top), so the two coexist in one link.
if(TARGET soc_top_harness)
    target_sources(runner_lib PRIVATE src/backends/rtl_soc_backend.cpp)
    target_compile_definitions(runner_lib PRIVATE RUNNER_HAVE_RTL_SOC_BACKEND)
    target_link_libraries(runner_lib PRIVATE soc_top_harness)
endif()

# Main executable
add_executable(gpu_sim src/main.cpp)
target_link_libraries(gpu_sim PRIVATE runner_lib)
