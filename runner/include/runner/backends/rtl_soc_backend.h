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
// which must equal the Verilated NUM_SMS. Its differential partner is the
// perf_sim backend's sequential per-SM-slice mode (the same --num-sms flag):
// for kernels obeying the multi-SM memory model — outputs disjoint per SM,
// inputs read-only within the launch — the two produce identical memory
// images, which is the tests/rtl_e2e multi-SM diff gate.
//
// No register-state dump: the multi-SM harness carries no GPR probe, and the
// diff gate's verdict is the memory compare.
//
// Compiled only when the Verilated soc harness target exists (see
// runner/CMakeLists.txt); without Verilator the name is not registered.
class RtlSocBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "rtl_soc"; }
};

} // namespace gpu_sim
