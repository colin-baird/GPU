cmake_minimum_required(VERSION 3.16)

# The perf_sim backend and the memory-dump face: everything the runner needs
# that does not ride on a Verilated harness, so a simulator test can link the
# backend without building the RTL machines.
add_library(runner_perf_sim
    src/memory_dump.cpp
    src/backends/perf_sim_backend.cpp
)
target_include_directories(runner_perf_sim PUBLIC include)
target_link_libraries(runner_perf_sim PUBLIC gpu_sim_lib)

# Runner library (backend abstraction + the RTL backends)
add_library(runner_lib
    src/backend.cpp
)

target_link_libraries(runner_lib PUBLIC runner_perf_sim)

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
    # The six-SM elaboration rides beside it under its own Vsoc_top6 prefix;
    # the backend picks the machine whose count --num-sms names.
    if(TARGET soc_top6_harness)
        target_compile_definitions(runner_lib PRIVATE RUNNER_HAVE_RTL_SOC6_BACKEND)
        target_link_libraries(runner_lib PRIVATE soc_top6_harness)
    endif()
endif()

# The F2 CL-core RTL backend rides on both CL-core harness elaborations (1 and
# 2 SMs, model classes Vcl_core / Vcl_core_sms2), x0 variants as above.
if(TARGET cl_core_harness AND TARGET cl_core_harness_sms2)
    target_sources(runner_lib PRIVATE src/backends/rtl_cl_backend.cpp)
    target_compile_definitions(runner_lib PRIVATE RUNNER_HAVE_RTL_CL_BACKEND)
    target_link_libraries(runner_lib PRIVATE cl_core_harness cl_core_harness_sms2)
endif()

# Main executable
add_executable(gpu_sim src/main.cpp)
target_link_libraries(gpu_sim PRIVATE runner_lib)
