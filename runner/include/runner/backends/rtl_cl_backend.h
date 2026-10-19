#pragma once

#include "runner/backend.h"

namespace gpu_sim {

// F2 CL-core RTL backend: runs the program on the Verilated CL core
// (`rtl/core/cl_core.sv`: soc_csr, the load windows, soc_top and one
// Avalon->AXI3 bridge with its clock crossings per channel) through
// `ClCoreHarnessT`, driving only the host surface the deployment host has —
// CSR pokes on the AXI4-Lite face, the image as load-window bursts.
//
// Presents the perf_sim launch surface (`--num-warps` per SM, `--argN`,
// `--data`, `--lookup-table`, `--dump-mem`, `--max-cycles`, `--num-sms`), with
// `--num-sms` one of the two elaborations this build carries (1 or 2). The
// memory is chosen by the same keys the simulator reads, so one command line
// describes both machines of a differential:
//   --memory-backend=fixed   the harness's own fixed-latency AXI3 slaves
//                            (channel 0 at external_memory_latency_cycles in
//                            AXI ticks, skewed per channel, seeded jitter);
//   --memory-backend=hbm_f2  the simulator's HBM fabric behind the RTL
//                            bridges' AXI faces (`hbm_fabric_model`
//                            "dramsim3" or "axi_fixed"), which requires the
//                            elaboration's address map:
//                            --hbm-slice-map=passthrough --hbm-ch-sel-lsb=12.
// `--memory-backend=dramsim3` (the DDR3 model) has no AXI-face form and is
// refused.
//
// The cycle count is the hardware's CYCLE register (launch to DONE, soc_csr's
// settle window included). No register-state dump: the CL core exports no
// GPR probe, and the diff gate's verdict is the memory compare.
//
// Compiled only when the Verilated CL-core harness targets exist (see
// runner/CMakeLists.txt); without Verilator the name is not registered.
class RtlClBackend : public Backend {
public:
    int run(const ProgramImage& image, SimConfig& config,
            int argc, char* argv[]) override;
    std::string name() const override { return "rtl_cl"; }
};

} // namespace gpu_sim
