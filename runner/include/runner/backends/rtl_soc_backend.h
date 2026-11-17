#pragma once

#include "runner/backend.h"

namespace gpu_sim {

// Multi-SM synthesizable-RTL backend: runs the program on the Verilated
// `rtl/core/soc_top.sv` through `SocTopHarnessT` — one broadcast image, one launch
// pulse, one shared external memory behind the per-SM ports, completion at the
// §6.5 all-SMs-DONE join.
//
// Presents the perf_sim launch surface plus `--num-sms`, which must name an
// elaborated count: 2, or 6 when RUNNER_HAVE_RTL_SOC6_BACKEND is defined. For a
// kernel obeying the multi-SM memory model (spec §5.4) its memory image equals the
// perf_sim backend's at the same --num-sms, timing or functional-only. No register
// dump: the harness carries no GPR probe. Compiled only when the soc harness target
// exists (RUNNER_HAVE_RTL_SOC_BACKEND).
class RtlSocBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "rtl_soc"; }
};

} // namespace gpu_sim
