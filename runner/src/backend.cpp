#include "runner/backend.h"
#include "runner/backends/perf_sim_backend.h"
#ifdef RUNNER_HAVE_RTL_BACKEND
#include "runner/backends/rtl_backend.h"
#endif
#ifdef RUNNER_HAVE_RTL_SOC_BACKEND
#include "runner/backends/rtl_soc_backend.h"
#endif
#ifdef RUNNER_HAVE_RTL_CL_BACKEND
#include "runner/backends/rtl_cl_backend.h"
#endif

#include <iostream>

namespace gpu_sim {

std::unique_ptr<Backend> create_backend(const std::string& name) {
    if (name == "perf_sim") {
        return std::make_unique<PerfSimBackend>();
    }
#ifdef RUNNER_HAVE_RTL_BACKEND
    if (name == "rtl") {
        return std::make_unique<RtlBackend>();
    }
#else
    // The RTL backend needs the Verilated full-SM harness, which a tree without
    // Verilator does not build. Name it explicitly rather than falling through
    // to "unknown backend", so the diagnostic points at the missing toolchain
    // instead of at a typo.
    if (name == "rtl") {
        std::cerr << "Error: rtl backend not built (requires Verilator)\n";
        return nullptr;
    }
#endif
#ifdef RUNNER_HAVE_RTL_SOC_BACKEND
    if (name == "rtl_soc") {
        return std::make_unique<RtlSocBackend>();
    }
#else
    if (name == "rtl_soc") {
        std::cerr << "Error: rtl_soc backend not built (requires Verilator)\n";
        return nullptr;
    }
#endif
#ifdef RUNNER_HAVE_RTL_CL_BACKEND
    if (name == "rtl_cl") {
        return std::make_unique<RtlClBackend>();
    }
#else
    if (name == "rtl_cl") {
        std::cerr << "Error: rtl_cl backend not built (requires Verilator)\n";
        return nullptr;
    }
#endif
    return nullptr;
}

} // namespace gpu_sim
