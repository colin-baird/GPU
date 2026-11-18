#include "runner/memory_dump.h"

#include "gpu_sim/parse_number.h"

#include <fstream>
#include <iostream>

namespace gpu_sim {

bool parse_memory_dump_spec(const std::string& value, uint32_t memory_size,
                            MemoryDumpSpec& spec) {
    const auto at_pos = value.rfind('@');
    if (at_pos == std::string::npos) {
        std::cerr << "Error: --dump-mem requires format <file>@<addr>:<len>: "
                  << value << "\n";
        return false;
    }
    const auto colon_pos = value.find(':', at_pos + 1);
    if (colon_pos == std::string::npos) {
        std::cerr << "Error: --dump-mem requires format <file>@<addr>:<len>: "
                  << value << "\n";
        return false;
    }
    spec.path = value.substr(0, at_pos);
    if (spec.path.empty()) {
        std::cerr << "Error: --dump-mem has an empty file path: " << value << "\n";
        return false;
    }
    const std::string addr_text = value.substr(at_pos + 1, colon_pos - at_pos - 1);
    const std::string len_text = value.substr(colon_pos + 1);
    if (!parse_u32(addr_text, spec.addr)) {
        std::cerr << "Error: invalid address in --dump-mem: " << addr_text << "\n";
        return false;
    }
    if (!parse_u32(len_text, spec.length)) {
        std::cerr << "Error: invalid length in --dump-mem: " << len_text << "\n";
        return false;
    }
    if (spec.length == 0) {
        std::cerr << "Error: --dump-mem length must be nonzero: " << value << "\n";
        return false;
    }
    // Range-checked here rather than at write time: an out-of-range request is
    // a config error, never a short or partially written file.
    const uint64_t end = static_cast<uint64_t>(spec.addr) + spec.length;
    if (end > static_cast<uint64_t>(memory_size)) {
        std::cerr << "Error: --dump-mem range [0x" << std::hex << spec.addr
                  << ", 0x" << end << ") exceeds external memory size 0x"
                  << memory_size << std::dec << "\n";
        return false;
    }
    return true;
}

bool write_memory_dumps(const std::vector<MemoryDumpSpec>& dumps,
                        const MemoryByteReader& read_byte) {
    for (const MemoryDumpSpec& spec : dumps) {
        std::ofstream out(spec.path, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::cerr << "Error: cannot open --dump-mem file for writing: "
                      << spec.path << "\n";
            return false;
        }
        for (uint32_t i = 0; i < spec.length; ++i) {
            const char byte = static_cast<char>(read_byte(spec.addr + i));
            out.write(&byte, 1);
        }
        out.flush();
        if (!out) {
            std::cerr << "Error: failed writing --dump-mem file: " << spec.path
                      << "\n";
            return false;
        }
    }
    return true;
}

} // namespace gpu_sim
