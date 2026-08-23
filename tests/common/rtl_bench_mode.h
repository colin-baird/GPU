// ============================================================================
// rtl_bench_mode.h — the benches' `--rtl` switch, in one place.
//
// A bench built against the Verilated SM harness (the GPT2_HAVE_RTL_LAUNCH
// compile definition, set by CMake when the `sm_top_harness` target exists)
// can point every launch_sequencer launch at the RTL; one built without it
// must refuse `--rtl` cleanly. Both the banner and the refusal are a contract
// shared by every bench that offers the flag — exit-code meaning and message
// text must not drift between them — so the whole decision lives here rather
// than per bench. This header absorbs the conditional include of
// rtl_launch_runner.h; benches include this file unconditionally.
// ============================================================================
#pragma once

#include <iostream>

#if defined(GPT2_HAVE_RTL_LAUNCH)
#include "rtl_launch_runner.h"
#endif

namespace gpu_sim {

// Point the chain's launches at the Verilated full SM, or refuse cleanly in a
// build that has no harness. `sfu_image_path` is the bench's own §2.3.3 SFU
// image, reloaded into each per-launch harness instance. Returns false when
// the caller should exit with its error code.
inline bool apply_rtl_mode(bool want_rtl, const char* sfu_image_path) {
    if (!want_rtl) return true;
#if defined(GPT2_HAVE_RTL_LAUNCH)
    enable_rtl_launches(sfu_image_path);
    // stderr, so --json keeps a single JSON document on stdout.
    std::cerr << "RTL mode: every kernel launch executes on the Verilated SM "
                 "(rtl/core/sm_top.sv); reported cycles are the RTL's, not the "
                 "timing model's\n";
    return true;
#else
    (void)sfu_image_path;
    std::cerr << "--rtl: built without the RTL harness — Verilator not found at "
                 "configure time\n";
    return false;
#endif
}

} // namespace gpu_sim
