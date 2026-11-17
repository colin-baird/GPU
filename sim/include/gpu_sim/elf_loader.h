#pragma once

#include "gpu_sim/functional/functional_model.h"
#include <cstdint>
#include <string>
#include <vector>

namespace gpu_sim {

// A loadable segment from an ELF or raw binary.
struct ProgramSegment {
    Address vaddr = 0;
    std::vector<uint8_t> data;
};

// Model-independent representation of a parsed program binary.
struct ProgramImage {
    Address entry_pc = 0;
    std::vector<ProgramSegment> segments;
};

// Parse a program binary into a ProgramImage without loading into any model.
// Supports raw binary (flat sequence of 32-bit LE instruction words)
// and ELF32 RISC-V binaries.
ProgramImage load_program_image(const std::string& path);

// load_program_image() followed by load_image_into_model(). Returns the entry PC (0 for a
// raw binary, e_entry for an ELF).
uint32_t load_program(FunctionalModel& model, const std::string& path);

// Load a ProgramImage into a functional model's memories: a segment starting below the
// instruction-memory size goes to instruction memory, others to data memory. Throws on a
// segment that does not fit its memory or a misaligned instruction segment.
void load_image_into_model(FunctionalModel& model, const ProgramImage& image);

// Load a lookup table from a raw binary file (sequence of 32-bit LE values).
void load_lookup_table(FunctionalModel& model, const std::string& path);

// Parse an SFU segment-table + descriptor image (spec sec 2.3.3), a raw file of 32-bit LE
// words, into a standalone LookupTable. Words [0, kTableWords) fill the segment table and
// [kTableWords, kImageWords) the 16 descriptors; a table-only file leaves the descriptors
// zero (RAW). Throws past kImageWords. load_lookup_table() uses it, as do benches that need a
// host-side table for an sfu_evaluate() reference.
LookupTable load_lookup_table_image(const std::string& path);

// Load raw data into external memory at a given address.
void load_data(FunctionalModel& model, const std::string& path, uint32_t base_addr);

} // namespace gpu_sim
