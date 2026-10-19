#pragma once

#include "runner/backend.h"

namespace gpu_sim {

// Multi-SM synthesizable-RTL backend: runs the program on the Verilated
// multi-SM machine (`rtl/core/soc_top.sv`) through `SocTopHarness` — the one
// broadcast image on every SM, one launch pulse starting all of them, one
// shared external memory behind the per-SM ports, completion at the §6.5
// all-SMs-DONE join.
//
// Presents the perf_sim launch surface (`--num-warps` per SM, `--argN`,
// `--data`, `--lookup-table`, `--dump-mem`, `--max-cycles`) plus `--num-sms`,
// which selects the Verilated machine: NUM_SMS is elaborated, so each built
// SM count is its own model (2, and the six-SM deployment shape when its
// harness library is built) and any other count is refused. Its differential
// partner is the perf_sim backend at the same --num-sms, either its lockstep
// timing machine or its functional-only epoch rotation: for kernels obeying
// the multi-SM memory model — owned writes per epoch, no reads of another
// SM's same-epoch stores — all three produce identical memory images, which
// is what the tests/rtl_e2e multi-SM diff gates check.
//
// No register-state dump: the multi-SM harness carries no GPR probe, and the
// diff gate's verdict is the memory compare.
//
// Compiled only when the Verilated soc harness target exists (see
// runner/CMakeLists.txt); without Verilator the name is not registered. The
// six-SM machine is compiled in when `soc_top6_harness` exists
// (RUNNER_HAVE_RTL_SOC6_BACKEND).
class RtlSocBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "rtl_soc"; }
};

} // namespace gpu_sim
