// ============================================================================
// flat_memory_store.h — the `rtl_harness::BackingStore` adapter that points a
// Verilated harness's external memory straight at the simulator's FlatMemory.
//
// It lives on its own, apart from any one launch runner, because every harness
// in the family borrows a store the same way: the RTL master and the host code
// that runs between launches must address ONE set of bytes, with no copy step.
// A runner built against one harness therefore does not have to pull in
// another harness's header to get the adapter.
//
// Header-only, C++17. Depends only on `harness/common/backing_store.h`, which
// no harness owns.
// ============================================================================
#pragma once

#include "gpu_sim/functional/memory.h"

#include "backing_store.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace gpu_sim {

// The harness's external memory, backed by the model's FlatMemory — so the
// sim-side host code and the RTL master address one set of bytes.
//
// BOUNDS. FlatMemory is a SIZED array and the RTL master is a LINE-granular
// bus: a fill for an address near the top of memory reads a whole 32-byte line
// and grazes past the end, which FlatMemory's own accessors would throw on.
// Reads past the top return zero and writes past the top are dropped, matching
// the sparse ByteStore the harness otherwise runs against (and the simulator's
// own clamp-tolerant treatment of the memory beyond the configured size).
// An in-bounds architectural access is unaffected; a kernel that genuinely
// runs off the end of memory is caught by the model's own bounds panic on the
// simulator arm of the same chain.
class FlatMemoryStore final : public rtl_harness::BackingStore {
public:
    explicit FlatMemoryStore(FlatMemory& memory) : memory_(memory) {}

    void write(uint32_t addr, const uint8_t* src, std::size_t len) override {
        const std::size_t n = clamped_len(addr, len);
        if (n != 0) std::memcpy(memory_.data() + addr, src, n);
    }

    void read(uint32_t addr, uint8_t* dst, std::size_t len) const override {
        const std::size_t n = clamped_len(addr, len);
        if (n != 0) std::memcpy(dst, memory_.data() + addr, n);
        if (n < len) std::memset(dst + n, 0, len - n);
    }

    void write_byte(uint32_t addr, uint8_t value) override {
        if (addr < memory_.size()) memory_.data()[addr] = value;
    }

    uint32_t read_word(uint32_t addr) const override {
        uint8_t bytes[4];
        read(addr, bytes, 4);
        return static_cast<uint32_t>(bytes[0]) |
               (static_cast<uint32_t>(bytes[1]) << 8) |
               (static_cast<uint32_t>(bytes[2]) << 16) |
               (static_cast<uint32_t>(bytes[3]) << 24);
    }

private:
    std::size_t clamped_len(uint32_t addr, std::size_t len) const {
        const uint32_t size = memory_.size();
        if (addr >= size) return 0;
        return std::min<std::size_t>(len, size - addr);
    }

    FlatMemory& memory_;
};

}  // namespace gpu_sim
