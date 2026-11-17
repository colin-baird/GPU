#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gpu_sim {

// One `--dump-mem=<file>@<addr>:<len>` request: `length` bytes of external
// memory starting at `addr`, written raw (no header, no padding) to `path`
// once the run completes cleanly. Every backend shares this parser and writer,
// so the flag means the same thing whichever machine ran the program.
struct MemoryDumpSpec {
    std::string path;
    uint32_t addr = 0;
    uint32_t length = 0;
};

// Parse a `--dump-mem` argument value into `spec`. Returns false, after a
// diagnostic on stderr, on any malformed field, a zero length, or a range that
// leaves external memory. Callers parse every spec before the run starts.
bool parse_memory_dump_spec(const std::string& value, uint32_t memory_size,
                            MemoryDumpSpec& spec);

// Reads one byte of a backend's external memory (the functional model's or an
// RTL harness's backing store).
using MemoryByteReader = std::function<uint8_t(uint32_t)>;

// Write every requested region, in flag order. Call only after a CLEAN
// outcome, so a panicked or timed-out run leaves no dump file behind.
bool write_memory_dumps(const std::vector<MemoryDumpSpec>& dumps,
                        const MemoryByteReader& read_byte);

} // namespace gpu_sim
