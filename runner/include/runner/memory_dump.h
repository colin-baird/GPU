#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gpu_sim {

// One `--dump-mem=<file>@<addr>:<len>` request: `length` bytes of external
// memory starting at `addr`, written raw (no header, no padding) to `path`
// once the run completes cleanly.
//
// Shared by every backend, so the flag means exactly the same thing whichever
// machine executed the program — that identity is what makes the cross-backend
// differential in tests/rtl_e2e/ a comparison of the programs rather than of
// the two dump paths.
struct MemoryDumpSpec {
    std::string path;
    uint32_t addr = 0;
    uint32_t length = 0;
};

// Parse a `--dump-mem` argument value into `spec`. Returns false — after
// printing a diagnostic to stderr — on any malformed field, a zero length, or
// a range that leaves external memory. Callers parse every spec BEFORE the run
// starts, so a typo costs no execution time and can never yield a truncated
// dump file.
bool parse_memory_dump_spec(const std::string& value, uint32_t memory_size,
                            MemoryDumpSpec& spec);

// Reads one byte of a backend's external memory. The indirection is what lets
// the perf_sim functional model and the RTL harness's backing store share one
// dump writer.
using MemoryByteReader = std::function<uint8_t(uint32_t)>;

// Write every requested region, in flag order. Call only after a CLEAN
// outcome: a panicked or timed-out run leaves no file behind, so a dump can
// never be mistaken for the result of a run that did not finish.
bool write_memory_dumps(const std::vector<MemoryDumpSpec>& dumps,
                        const MemoryByteReader& read_byte);

} // namespace gpu_sim
