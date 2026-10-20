// ============================================================================
// rtl_bench_mode.h — the benches' `--rtl` / `--rtl-cl` switches, in one place.
//
// A bench can re-target its whole multi-launch chain at either of two Verilated
// machines, each behind its own compile definition (set by CMake when the
// matching harness target exists): GPT2_HAVE_RTL_LAUNCH for the bare-faced SM
// (`sm_top`) and GPT2_HAVE_CL_LAUNCH for the F2 CL core (`cl_core`) over its
// built host surface. A build without one must refuse its flag cleanly.
//
// The banners, the refusals and the mutual exclusion between the two flags are
// a contract shared by every bench that offers them — exit-code meaning and
// message text must not drift between benches, and must not drift between the
// two modes either — so the whole decision lives here rather than per bench.
// This header absorbs the conditional includes of the two launch runners;
// benches include this file unconditionally.
// ============================================================================
#pragma once

#include <iostream>

#if defined(GPT2_HAVE_RTL_LAUNCH)
#include "rtl_launch_runner.h"
#endif

#if defined(GPT2_HAVE_CL_LAUNCH)
#include "cl_launch_runner.h"
#endif

namespace gpu_sim {

// Which machine the chain's launches execute on.
enum class RtlBenchMode {
    Off,    // the timing model — the default
    SmTop,  // --rtl: the Verilated SM, a fresh harness instance per launch
    ClCore  // --rtl-cl: one persistent Verilated CL core for the whole chain
};

// Point the chain's launches at the named machine, or refuse cleanly in a build
// that has no matching harness. `sfu_image_path` is the bench's own §2.3.3 SFU
// image. Returns false when the caller should exit with its error code.
inline bool apply_rtl_mode(RtlBenchMode mode, const char* sfu_image_path) {
    switch (mode) {
        case RtlBenchMode::Off:
            return true;

        case RtlBenchMode::SmTop:
#if defined(GPT2_HAVE_RTL_LAUNCH)
            enable_rtl_launches(sfu_image_path);
            // stderr, so --json keeps a single JSON document on stdout.
            std::cerr
                << "RTL mode: every kernel launch executes on the Verilated SM "
                   "(rtl/core/sm_top.sv); reported cycles are the RTL's, not "
                   "the timing model's\n";
            return true;
#else
            (void)sfu_image_path;
            std::cerr
                << "--rtl: built without the RTL harness — Verilator not found "
                   "at configure time\n";
            return false;
#endif

        case RtlBenchMode::ClCore:
#if defined(GPT2_HAVE_CL_LAUNCH)
            enable_cl_launches(sfu_image_path);
            std::cerr
                << "RTL CL mode: every kernel launch executes on ONE persistent "
                   "Verilated CL core (rtl/core/cl_core.sv, NUM_SMS = --num-sms, "
                   "1 or 2) driven "
                   "over its CSR / load-window host surface — the launch "
                   "surface the FPGA runner will use; reported cycles are the "
                   "hardware CYCLE register's launch→DONE count\n";
            return true;
#else
            (void)sfu_image_path;
            std::cerr
                << "--rtl-cl: built without the CL-core harness — Verilator not "
                   "found at configure time\n";
            return false;
#endif
    }
    return true;
}

// The two flags name two different machines for one chain, so passing both is a
// usage error rather than a precedence question. Resolving them here keeps the
// message from drifting between benches. Returns false when the caller should
// exit with its error code.
inline bool apply_rtl_mode(bool want_sm_top, bool want_cl_core,
                           const char* sfu_image_path) {
    if (want_sm_top && want_cl_core) {
        std::cerr << "--rtl and --rtl-cl name two different machines and are "
                     "mutually exclusive\n";
        return false;
    }
    const RtlBenchMode mode = want_sm_top   ? RtlBenchMode::SmTop
                              : want_cl_core ? RtlBenchMode::ClCore
                                             : RtlBenchMode::Off;
    return apply_rtl_mode(mode, sfu_image_path);
}

} // namespace gpu_sim
