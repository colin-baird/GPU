#pragma once

#include "gpu_sim/types.h"
#include "gpu_sim/sfu_descriptor.h"
#include <algorithm>
#include <array>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>

namespace gpu_sim {

// The external memory image. Storage comes from calloc, whose large blocks
// are fresh zero pages committed only when touched, so a sparse map -- a
// multi-SM placement that puts weights in HBM slice 1 at 512 MB and above --
// costs the bytes it writes, not the span it addresses.
class FlatMemory {
public:
    explicit FlatMemory(uint32_t size_bytes)
        : data_(static_cast<uint8_t*>(std::calloc(size_bytes == 0u ? 1u : size_bytes, 1u))),
          size_(size_bytes) {
        if (data_ == nullptr) throw std::bad_alloc();
    }

    uint32_t size() const { return size_; }

    uint8_t read8(Address addr) const {
        check_bounds(addr, 1);
        return data_[addr];
    }

    uint16_t read16(Address addr) const {
        check_bounds(addr, 2);
        uint16_t val;
        std::memcpy(&val, &data_[addr], 2);
        return val;  // Little-endian
    }

    uint32_t read32(Address addr) const {
        check_bounds(addr, 4);
        uint32_t val;
        std::memcpy(&val, &data_[addr], 4);
        return val;  // Little-endian
    }

    void write8(Address addr, uint8_t val) {
        check_bounds(addr, 1);
        data_[addr] = val;
    }

    void write16(Address addr, uint16_t val) {
        check_bounds(addr, 2);
        std::memcpy(&data_[addr], &val, 2);
    }

    void write32(Address addr, uint32_t val) {
        check_bounds(addr, 4);
        std::memcpy(&data_[addr], &val, 4);
    }

    // Non-throwing bounds predicate for the architectural load/store path, which checks
    // every active lane before committing any and panics with cause 0x7 (spec §4.8.4).
    // The read/write accessors throw instead, for host-side loaders.
    bool in_bounds(Address addr, uint32_t size) const {
        return addr < size_ && size <= size_ - addr;
    }

    // Bulk access for loading binaries
    uint8_t* data() { return data_.get(); }
    const uint8_t* data() const { return data_.get(); }

private:
    void check_bounds(Address addr, uint32_t size) const {
        if (addr >= size_ || size > size_ - addr) {
            throw std::out_of_range("Memory access out of bounds: addr=" +
                std::to_string(addr) + " size=" + std::to_string(size));
        }
    }

    struct FreeDeleter {
        void operator()(uint8_t* p) const { std::free(p); }
    };
    std::unique_ptr<uint8_t[], FreeDeleter> data_;
    uint32_t size_;
};

class InstructionMemory {
public:
    explicit InstructionMemory(uint32_t size_bytes)
        : instructions_(size_bytes / 4, 0) {}

    uint32_t read(Address pc) const {
        uint32_t index = pc / 4;
        if (index >= instructions_.size()) {
            throw std::out_of_range("Instruction fetch out of bounds: pc=" + std::to_string(pc));
        }
        return instructions_[index];
    }

    // Non-throwing bounds predicate for the committed-path fetch, which panics with
    // cause 0x8 past the end of instruction memory (spec §4.8.4).
    bool in_bounds(Address pc) const { return (pc / 4) < instructions_.size(); }

    // Read for the speculative timing fetch stage (spec §4.2, §4.8): a past-end PC
    // returns 0 (decodes to INVALID) without faulting. Such a word is squashed or never
    // issues; only the committed-path fetch, guarded by in_bounds(), panics.
    uint32_t read_relaxed(Address pc) const {
        uint32_t index = pc / 4;
        return index < instructions_.size() ? instructions_[index] : 0u;
    }

    void write(uint32_t index, uint32_t instruction) {
        if (index >= instructions_.size()) {
            throw std::out_of_range("Instruction write out of bounds: index=" + std::to_string(index));
        }
        instructions_[index] = instruction;
    }

    uint32_t num_instructions() const { return static_cast<uint32_t>(instructions_.size()); }

    // Bulk access for loading binaries
    uint32_t* data() { return instructions_.data(); }
    const uint32_t* data() const { return instructions_.data(); }
    uint32_t size_bytes() const { return static_cast<uint32_t>(instructions_.size() * 4); }

private:
    std::vector<uint32_t> instructions_;
};

// The SFU segment-table BRAM plus the sfu::kNumDescriptors function descriptors (spec
// sec 2.3). Each descriptor binds a function ID to a PRE/POST/symmetry configuration
// and a table region. Host image words [0, kTableWords) fill the table and words
// [kTableWords, kImageWords) the descriptors. A table-only load leaves every
// descriptor zero, which decodes as RAW (a plain TLOOKUP over the table).
class LookupTable {
public:
    explicit LookupTable(uint32_t num_entries)
        : entries_(num_entries, 0) {}

    // Segment-table read (spec sec 2.3.3): an out-of-range index wraps, on both the
    // TLOOKUP and PWL paths. The configured depth need not be a power of two, so the
    // wrap is a modulo; at the default depth of sfu::kTableWords it equals the
    // hardware's address-bit truncation.
    uint32_t read(uint32_t index) const {
        // SimConfig::validate pins lookup_table_entries >= 1; the guard keeps a
        // directly constructed empty table from dividing by zero.
        if (entries_.empty()) return 0;
        return entries_[index % entries_.size()];
    }

    void write(uint32_t index, uint32_t value) {
        // Host image decode (spec sec 2.3) is by absolute word index: the descriptors sit
        // at [kTableWords, kImageWords) whatever the configured table depth, and a table
        // write past that depth is dropped rather than wrapped.
        if (index >= sfu::kTableWords && index < sfu::kImageWords) {
            descriptors_[index - sfu::kTableWords] = value;
        } else if (index < entries_.size()) {
            entries_[index] = value;
        }
    }

    // Raw descriptor word for a function ID (0..kNumDescriptors-1). Out-of-
    // range IDs read as 0 (RAW), matching an unconfigured slot.
    uint32_t descriptor(uint32_t func_id) const {
        return func_id < descriptors_.size() ? descriptors_[func_id] : 0u;
    }
    void set_descriptor(uint32_t func_id, uint32_t value) {
        if (func_id < descriptors_.size()) descriptors_[func_id] = value;
    }

    uint32_t num_entries() const { return static_cast<uint32_t>(entries_.size()); }
    uint32_t* data() { return entries_.data(); }
    const uint32_t* data() const { return entries_.data(); }

private:
    std::vector<uint32_t> entries_;
    std::array<uint32_t, sfu::kNumDescriptors> descriptors_{};
};

// Per-SM shared-memory scratchpad backing store, byte-addressed like FlatMemory.
// Out-of-range reads return 0 and out-of-range writes are dropped; the scratchpad has
// no fault path.
// Neither CTRL.RESET nor a launch clears it (spec sec 6.6), so a kernel may read only
// bytes it wrote in the same launch. Construction and poison() fill every word with
// kPoisonWord so a read of unwritten scratchpad is visibly wrong.
class SharedMemory {
public:
    // The fill for every word whose contents are undefined to a kernel. Every
    // byte is non-zero, so an INT8 tile operand read from it is non-zero too.
    static constexpr uint32_t kPoisonWord = 0xDEADBEEFu;

    explicit SharedMemory(uint32_t num_words)
        : words_(num_words, kPoisonWord) {}

    uint32_t num_words() const { return static_cast<uint32_t>(words_.size()); }

    // 32-bit read; the low two address bits are ignored.
    uint32_t read32(uint32_t byte_addr) const {
        uint32_t word_idx = (byte_addr >> 2);
        if (word_idx >= words_.size()) {
            return 0;
        }
        return words_[word_idx];
    }

    // 32-bit write; the low two address bits are ignored.
    void write32(uint32_t byte_addr, uint32_t value) {
        uint32_t word_idx = (byte_addr >> 2);
        if (word_idx < words_.size()) {
            words_[word_idx] = value;
        }
    }

    // Byte read, for TMMA's packed-INT8 tile operands (spec sec 2.2).
    uint8_t read_byte(uint32_t byte_addr) const {
        uint32_t word = read32(byte_addr & ~0x3u);
        uint32_t shift = (byte_addr & 0x3u) * 8;
        return static_cast<uint8_t>((word >> shift) & 0xFFu);
    }

    // Byte write, used by the CPASYNC copy and by tests; SHST itself is word-only.
    void write_byte(uint32_t byte_addr, uint8_t value) {
        uint32_t word_idx = (byte_addr >> 2);
        if (word_idx >= words_.size()) {
            return;
        }
        uint32_t shift = (byte_addr & 0x3u) * 8;
        uint32_t mask = ~(0xFFu << shift);
        words_[word_idx] = (words_[word_idx] & mask) | (static_cast<uint32_t>(value) << shift);
    }

    void poison() {
        std::fill(words_.begin(), words_.end(), kPoisonWord);
    }

    // Bulk access for tests.
    uint32_t* data() { return words_.data(); }
    const uint32_t* data() const { return words_.data(); }

private:
    std::vector<uint32_t> words_;
};

} // namespace gpu_sim
