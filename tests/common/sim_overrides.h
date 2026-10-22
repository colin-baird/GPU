// sim_overrides.h — the memory-path knobs a bench passes through to SimConfig
// untouched, so every bench honours the `--hbm-*` family, `--mem-*`, the
// clock flags, `--sim-threads` and the hbm_f2 clock rule exactly as the
// runner does.
//
// A bench's option parser keeps the flags it interprets itself (backend, ini
// path, warp count, ...) and pushes every argument is_sim_override_arg()
// recognises onto a vector; apply_sim_overrides() then replays that vector,
// prefixed by the parsed backend, through SimConfig::apply_cli_overrides on a
// config the bench has otherwise filled in.
#pragma once

#include <string>
#include <vector>

#include "gpu_sim/config.h"

namespace gpu_sim {

// True for an argument the bench does not interpret but SimConfig does.
inline bool is_sim_override_arg(const std::string& arg) {
    return arg.rfind("--fpga-clock-mhz=", 0) == 0 || arg.rfind("--hbm-", 0) == 0 ||
           arg.rfind("--mem-", 0) == 0 || arg.rfind("--dram-clock-mhz=", 0) == 0 ||
           arg.rfind("--axi-clock-mhz=", 0) == 0 || arg.rfind("--sim-threads=", 0) == 0;
}

// Apply the pass-through knobs (and the parsed backend) onto `config`.
inline void apply_sim_overrides(SimConfig& config, const std::string& memory_backend,
                                const std::vector<std::string>& overrides) {
    std::vector<std::string> args;
    args.reserve(overrides.size() + 2);
    args.push_back("bench");
    args.push_back("--memory-backend=" + memory_backend);
    for (const std::string& a : overrides) args.push_back(a);
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& a : args) argv.push_back(a.data());
    config.apply_cli_overrides(static_cast<int>(argv.size()), argv.data());
}

}  // namespace gpu_sim
