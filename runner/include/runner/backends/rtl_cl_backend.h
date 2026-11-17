#pragma once

#include "runner/backend.h"

namespace gpu_sim {

// F2 CL-core RTL backend: runs the program on the Verilated CL core
// (`rtl/core/cl_core.sv`) through `ClCoreHarnessT`, driving only the deployment
// host's surface: CSR pokes on the AXI4-Lite face, the image as load-window bursts.
//
// Presents the perf_sim launch surface plus `--num-sms`, which must name an elaborated
// count (ClCoreHarness::kNumSms or ClCoreHarness2::kNumSms). Memory is chosen by the
// simulator's own keys: `--memory-backend=fixed` uses the harness's AXI3 slaves;
// `hbm_f2` puts the simulator's HBM fabric behind the bridges and needs the
// elaboration's map (rtl/harness/cl_core/cl_core_harness.h); `dramsim3` is refused.
// The cycle count is the CYCLE register's launch-to-DONE (`kernel_cycles()`). No
// register dump: the CL core exports no GPR probe. Compiled only when the CL-core
// harness targets exist (RUNNER_HAVE_RTL_CL_BACKEND).
class RtlClBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "rtl_cl"; }
};

} // namespace gpu_sim
