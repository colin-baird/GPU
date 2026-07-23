# GPT-2 prefill, Phase 1 (project-plans/precious-tumbling-melody.md): the
# multi-launch plumbing later phases build on -- a 256 MiB memory map, a
# host-side launch sequencer (tests/common/launch_sequencer.h), and artifact
# loading. NO new simulator behavior; this is bench-side infrastructure.
#
# Two smoke KERNELS local to this dir (plumbing fixtures, deliberately NOT in
# kernel_cc/examples/): a producer that writes a per-(warp,lane) pattern and a
# DIFFERENT consumer ELF that verifies it and writes a transformed pattern.
# Both share gpt2_layout.h with the host bench so the map/pattern cannot drift.
# add_gpu_kernel skips gracefully without the RISC-V cross-compiler / python3.
add_gpu_kernel(gpt2_smoke_producer INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/smoke_producer_kernel.c)
add_gpu_kernel(gpt2_smoke_consumer INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/smoke_consumer_kernel.c)
# Dedicated always-panic fixture: exercises gpu_panic() + the sequencer's panic
# handling (its ebreak is at the kernel entry, not after a ret, so it is not
# speculatively decoded in a branch shadow -- see smoke_consumer_kernel.c).
add_gpu_kernel(gpt2_smoke_panic INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/smoke_panic_kernel.c)

if(NOT TARGET gpt2_smoke_producer OR NOT TARGET gpt2_smoke_consumer
        OR NOT TARGET gpt2_smoke_panic)
    return()
endif()

add_executable(gpt2_phase1_smoke gpt2_phase1_smoke.cpp)
add_dependencies(gpt2_phase1_smoke gpt2_smoke_producer gpt2_smoke_consumer gpt2_smoke_panic)
target_link_libraries(gpt2_phase1_smoke PRIVATE gpu_sim_lib)
target_include_directories(gpt2_phase1_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

set(_gpt2_artifacts_dir ${CMAKE_SOURCE_DIR}/models/gpt2/artifacts)
target_compile_definitions(gpt2_phase1_smoke PRIVATE
    SMOKE_PRODUCER_ELF="${gpt2_smoke_producer_ELF}"
    SMOKE_CONSUMER_ELF="${gpt2_smoke_consumer_ELF}"
    SMOKE_PANIC_ELF="${gpt2_smoke_panic_ELF}"
    GPT2_ARTIFACTS_DIR="${_gpt2_artifacts_dir}")

# The generated manifest is optional: when it exists (weights prepared), expose
# its byte offsets to the artifact-load spot-checks; otherwise the bench falls
# back to a coarse start/end check and the artifact test SKIPs at runtime.
if(EXISTS ${_gpt2_artifacts_dir}/gpt2_manifest.h)
    target_include_directories(gpt2_phase1_smoke PRIVATE ${_gpt2_artifacts_dir})
    target_compile_definitions(gpt2_phase1_smoke PRIVATE GPT2_HAVE_MANIFEST=1)
endif()

# gpt2_launch_smoke: always runs, no weights. Two entries mirror the mlp bench's
# adversarial num_warps=3 partitioning (odd warp count crosses the barrier and
# the producer/consumer hand-off with a non-power-of-two resident set).
add_test(NAME gpt2_launch_smoke COMMAND gpt2_phase1_smoke --mode=launch)
add_test(NAME gpt2_launch_smoke_w3 COMMAND gpt2_phase1_smoke --mode=launch --num-warps=3)

# gpt2_artifact_load: opt-in. Loads the 164 MB blob and verifies it against the
# file + manifest; SKIPs (exit 77) when models/gpt2/artifacts/ is absent.
add_test(NAME gpt2_artifact_load COMMAND gpt2_phase1_smoke --mode=artifact
         --artifacts-dir=${_gpt2_artifacts_dir})
set_tests_properties(gpt2_artifact_load PROPERTIES SKIP_RETURN_CODE 77)
