// backing_store — the external-memory image behind a harness's Avalon
// slave(s), as a harness needs to see it: byte-granular reads and writes plus
// the little-endian word read the beat model asks for.
//
// `BackingStore` is an interface rather than a concrete class because the
// memory a launch runs against is not always the harness's own — a
// host-driven multi-launch chain shares ONE external memory across every
// launch and across the host code between them (the borrowed-store
// constructor argument on the harnesses), and a multi-SM harness serves all
// of its per-SM Avalon ports from the one shared store (the shared global
// address space, spec §5.4/§6.4). It lives here, outside any one harness, so
// the single-SM harness, the multi-SM harness and the runner's
// `FlatMemoryStore` adapter all share one definition.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace rtl_harness {

class BackingStore {
public:
    virtual ~BackingStore() = default;
    virtual void write(uint32_t addr, const uint8_t* src, std::size_t len) = 0;
    virtual void read(uint32_t addr, uint8_t* dst, std::size_t len) const = 0;
    virtual void write_byte(uint32_t addr, uint8_t value) = 0;
    // Little-endian 32-bit read, the width the Avalon beat model asks for.
    virtual uint32_t read_word(uint32_t addr) const = 0;
};

// A harness's own external-memory image: a sparse byte map, so a kernel may
// address the whole 32-bit space without the harness allocating it. Unwritten
// bytes read as zero, which is the power-up state of the DRAM model the
// simulator's `FixedLatencyMemory` presents too.
class ByteStore final : public BackingStore {
public:
    void write(uint32_t addr, const uint8_t* src, std::size_t len) override {
        for (std::size_t i = 0; i < len; i++) {
            write_byte(addr + static_cast<uint32_t>(i), src[i]);
        }
    }

    void read(uint32_t addr, uint8_t* dst, std::size_t len) const override {
        for (std::size_t i = 0; i < len; i++) {
            dst[i] = read_byte(addr + static_cast<uint32_t>(i));
        }
    }

    void write_byte(uint32_t addr, uint8_t value) override {
        std::vector<uint8_t>& page = pages_[addr >> kPageBits];
        if (page.empty()) page.assign(kPageSize, 0);
        page[addr & (kPageSize - 1)] = value;
    }

    uint32_t read_word(uint32_t addr) const override {
        return static_cast<uint32_t>(read_byte(addr)) |
               (static_cast<uint32_t>(read_byte(addr + 1)) << 8) |
               (static_cast<uint32_t>(read_byte(addr + 2)) << 16) |
               (static_cast<uint32_t>(read_byte(addr + 3)) << 24);
    }

    uint8_t read_byte(uint32_t addr) const {
        const auto it = pages_.find(addr >> kPageBits);
        if (it == pages_.end()) return 0;
        return it->second[addr & (kPageSize - 1)];
    }

private:
    static constexpr uint32_t kPageBits = 12;
    static constexpr uint32_t kPageSize = 1u << kPageBits;
    std::unordered_map<uint32_t, std::vector<uint8_t>> pages_;
};

}  // namespace rtl_harness
