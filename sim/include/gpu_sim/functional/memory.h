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

    // Non-throwing bounds predicate (spec §4.8.4 point 8). The architectural
    // load/store path in FunctionalModel::execute() checks every active lane's
    // address with this BEFORE committing any lane's read/write, latching a
    // memory-out-of-bounds panic (cause 0x7) on violation rather than throwing.
    // Address-only and cheap — no data touched. The throwing check_bounds()
    // below remains for the host-side loaders (§5.4), which legitimately hard-
    // error on a bad image.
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

    // Non-throwing bounds predicate for the architectural fetch in
    // FunctionalModel::execute(), which latches a runaway-PC panic (cause 0x8,
    // spec §4.8.4) on a committed-path fetch past the end of instruction memory
    // instead of throwing. Address-only.
    bool in_bounds(Address pc) const { return (pc / 4) < instructions_.size(); }

    // Relaxed read for the SPECULATIVE timing fetch stage (spec §4.2, §4.8):
    // a wrong-path or past-end PC is normal speculation and must never fault or
    // crash. An out-of-range fetch returns 0x0 (decodes to INVALID) with no
    // architectural consequence — such a word is squashed by a redirect flush,
    // or the warp retires (ECALL/EBREAK) before it could issue. Only the
    // committed-path fetch in execute() (guarded by in_bounds() above) turns a
    // runaway PC into cause 0x8.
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

// The SFU segment-table BRAM plus the 16 function descriptors (spec sec 2.3).
// The table holds (base, slope) segment entries; the descriptors (a fixed
// 16-word side array, one per function ID) bind a function ID to a PRE/POST/
// symmetry configuration and a table region. The host image is a single DMA
// stream: words [0, kTableWords) populate the table and words
// [kTableWords, kImageWords) route to the descriptor array (see
// LookupTable::write). A plain (table-only) load leaves every descriptor zero,
// which decodes as RAW — i.e. legacy TLOOKUP behavior over the table region.
class LookupTable {
public:
    explicit LookupTable(uint32_t num_entries)
        : entries_(num_entries, 0) {}

    // Segment-table read (spec sec 2.3.3). The address into the table is the
    // low table-address bits of the index and nothing else: an out-of-range
    // index WRAPS rather than reading as zero, on both the raw TLOOKUP path
    // (rs1 + sext(imm12)) and the PWL path (table_base + segment index). The
    // hardware table is a fixed 2^k-word BRAM, so its wrap is a bit truncation;
    // here the depth is the configured lookup_table_entries, which need not be
    // a power of two, so the architected modulo is spelled out. At the
    // architected depth (kTableWords = 1024, the configuration default) the two
    // agree exactly.
    uint32_t read(uint32_t index) const {
        // SimConfig::validate pins lookup_table_entries >= 1; the guard keeps a
        // directly constructed empty table from dividing by zero.
        if (entries_.empty()) return 0;
        return entries_[index % entries_.size()];
    }

    void write(uint32_t index, uint32_t value) {
        // The descriptor words occupy the fixed image tail [kTableWords,
        // kImageWords), regardless of the configured table size — that is the
        // host-image decode rule (spec sec 2.3), not a function of the BRAM
        // depth. Table writes below that range land in the segment BRAM.
        // A write above the table depth is DROPPED, not wrapped: writes are the
        // host image-load path (quasi-static, before launch), whose decode is
        // by absolute image word index, not the runtime address path that
        // wraps.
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

// Per-SM shared-memory (scratchpad) backing store for SHLD/SHST. Word-indexed
// internally but the public API is byte-addressed for parity with FlatMemory
// (the functional model carries a byte address in evt.mem_addresses for both
// global and shared paths). Word-only, 4-byte aligned access; out-of-bounds
// reads return 0 and out-of-bounds writes are silently dropped (clamp-tolerant
// -- there is no architectural fault path for the scratchpad; the SFU segment
// table is clamp-tolerant too, but its out-of-range READS wrap rather than
// returning 0, because its address path is a bare BRAM address).
// The store has no kernel-arg seed and no architectural initial value: neither
// CTRL.RESET nor a kernel launch clears it (spec sec 6.6), so a kernel may read
// only bytes it wrote during the same launch. Construction and poison() fill
// every word with kPoisonWord rather than zero, so a kernel that reads
// unwritten scratchpad sees an obviously wrong value instead of a lucky zero.
class SharedMemory {
public:
    // The fill for every word whose contents are undefined to a kernel. Every
    // byte is non-zero, so an INT8 tile operand read from it is non-zero too.
    static constexpr uint32_t kPoisonWord = 0xDEADBEEFu;

    explicit SharedMemory(uint32_t num_words)
        : words_(num_words, kPoisonWord) {}

    uint32_t num_words() const { return static_cast<uint32_t>(words_.size()); }

    // Byte-addressed 32-bit read. Address must be 4-byte aligned; the low two
    // bits are masked. Out-of-range word index returns 0.
    uint32_t read32(uint32_t byte_addr) const {
        uint32_t word_idx = (byte_addr >> 2);
        if (word_idx >= words_.size()) {
            return 0;
        }
        return words_[word_idx];
    }

    // Byte-addressed 32-bit write. Address must be 4-byte aligned; the low two
    // bits are masked. Out-of-range word index is silently dropped.
    void write32(uint32_t byte_addr, uint32_t value) {
        uint32_t word_idx = (byte_addr >> 2);
        if (word_idx < words_.size()) {
            words_[word_idx] = value;
        }
    }

    // Byte-level read (sub-word access for TMMA's packed-INT8 tile streams,
    // spec sec 2.2). Extracts one byte from the containing word; out-of-range
    // word index returns 0, matching read32's clamp behavior.
    uint8_t read_byte(uint32_t byte_addr) const {
        uint32_t word = read32(byte_addr & ~0x3u);
        uint32_t shift = (byte_addr & 0x3u) * 8;
        return static_cast<uint8_t>((word >> shift) & 0xFFu);
    }

    // Byte-level write, symmetric with read_byte (test/staging convenience --
    // there is no architectural sub-word SHST). Read-modify-write the
    // containing word; out-of-range word index is silently dropped.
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

    // Bulk access for tests / future host-side seeding.
    uint32_t* data() { return words_.data(); }
    const uint32_t* data() const { return words_.data(); }

private:
    std::vector<uint32_t> words_;
};

} // namespace gpu_sim
