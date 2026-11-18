#pragma once

#include "gpu_sim/elf_loader.h"
#include "gpu_sim/config.h"
#include "gpu_sim/parse_number.h"
#include "runner/memory_dump.h"
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace gpu_sim {

class Backend {
public:
    virtual ~Backend() = default;

    // Runs `image`; returns a runner_exit code.
    virtual int run(const ProgramImage& image, SimConfig& config,
                    int argc, char* argv[]) = 0;
};

// nullptr for an unknown name.
std::unique_ptr<Backend> create_backend(const std::string& name);

// True when `arg` starts with `flag`; `value` gets the rest.
inline bool flag_value(const std::string& arg, const std::string& flag, std::string& value) {
    if (arg.compare(0, flag.size(), flag) != 0) return false;
    value = arg.substr(flag.size());
    return true;
}

// The flags every backend takes.
struct RunOptions {
    std::string lookup_table_path;
    uint64_t max_cycles = 0;
    std::vector<MemoryDumpSpec> memory_dumps;
    std::vector<std::string> data_preloads;
};

// Other arguments go to `extra_flag`; false after a diagnostic on a malformed flag.
inline bool parse_run_options(int argc, char* argv[], const SimConfig& config,
                              RunOptions& options,
                              const std::function<bool(const std::string&)>& extra_flag = {}) {
    std::string value;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (flag_value(arg, "--dump-mem=", value)) {
            MemoryDumpSpec spec;
            if (!parse_memory_dump_spec(value, config.external_memory_size_bytes, spec)) {
                return false;
            }
            options.memory_dumps.push_back(spec);
        } else if (flag_value(arg, "--data=", value)) {
            options.data_preloads.push_back(value);
        } else if (flag_value(arg, "--lookup-table=", value)) {
            options.lookup_table_path = value;
        } else if (flag_value(arg, "--max-cycles=", value)) {
            if (!parse_u64(value, options.max_cycles)) {
                std::cerr << "Error: invalid --max-cycles value: " << value << "\n";
                return false;
            }
        } else if (extra_flag && !extra_flag(arg)) {
            return false;
        }
    }
    return true;
}

inline bool parse_data_preload(const std::string& spec, std::string& path, uint32_t& addr) {
    const auto at_pos = spec.find('@');
    if (at_pos == std::string::npos) {
        std::cerr << "Error: --data requires format <file>@<addr>\n";
        return false;
    }
    path = spec.substr(0, at_pos);
    if (!parse_u32(spec.substr(at_pos + 1), addr)) {
        std::cerr << "Error: invalid address in --data: " << spec.substr(at_pos + 1) << "\n";
        return false;
    }
    return true;
}

} // namespace gpu_sim
