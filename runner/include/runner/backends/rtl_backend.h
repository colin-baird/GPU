#pragma once

#include "runner/backend.h"

namespace gpu_sim {

// Synthesizable-RTL backend: runs the program on the Verilated full SM
// (`rtl/core/sm_top.sv`) through `SmTopHarness`, the host-side driver that
// stands in for spec §6.1's CSR file and §6.7's DMA engine.
//
// Presents the same launch surface as the perf_sim backend — the same
// `--num-warps` / `--argN` / `--data` / `--lookup-table` / `--dump-mem` flags,
// the same exit-code taxonomy, the same register-dump text — so the two are
// interchangeable on one command line. That interchangeability is the whole
// point: it is what makes the cross-backend differential in tests/rtl_e2e/ a
// comparison of two implementations of the spec rather than of two harnesses.
//
// Compiled only when the Verilated harness target exists (see
// runner/CMakeLists.txt); without Verilator the name simply is not registered.
class RtlBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "rtl"; }
};

} // namespace gpu_sim
