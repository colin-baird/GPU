#pragma once

#include "runner/backend.h"

namespace gpu_sim {

// Synthesizable-RTL backend: runs the program on the Verilated full SM
// (`rtl/core/sm_top.sv`) through `SmTopHarness`, the host-side driver that
// stands in for spec §6.1's CSR file and §6.7's DMA engine.
//
// Presents the perf_sim backend's launch surface (`--num-warps`, `--argN`, `--data`,
// `--lookup-table`, `--dump-mem`), exit codes and register-dump text, so the
// tests/rtl_e2e/ differential compares two implementations of the spec on one
// command line. Compiled only when the Verilated harness target exists
// (RUNNER_HAVE_RTL_BACKEND, runner/CMakeLists.txt).
class RtlBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "rtl"; }
};

} // namespace gpu_sim
