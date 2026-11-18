// Targeted tests for the program-image / raw-data load paths.
//
// Spec anchors:
//   * perf_sim_arch.md ("elf_loader"): segments below instruction_mem_size
//     load into instruction memory, others into data memory.
//   * Loader contract (this changeset): a segment or data file that does not
//     fit the configured memories is REJECTED with an error -- never silently
//     clipped or dropped. Executing with missing program or data state is
//     strictly worse than failing the load.
#include "catch.hpp"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace gpu_sim;

namespace {

SimConfig make_config() {
    SimConfig c;
    c.num_warps = 1;
    c.instruction_mem_size_bytes = 1024;
    c.external_memory_size_bytes = 64 * 1024;
    return c;
}

ProgramSegment make_segment(uint32_t vaddr, std::vector<uint8_t> bytes) {
    ProgramSegment seg;
    seg.vaddr = vaddr;
    seg.data = std::move(bytes);
    return seg;
}

// Write `bytes` into a uniquely-named temporary file and return the path
// (mirrors test_config.cpp's write_temp_json helper).
std::string write_temp_file(const std::vector<uint8_t>& bytes) {
    char tmpl[] = "/tmp/gpu_sim_test_elf_loader_XXXXXX";
    int fd = mkstemp(tmpl);
    REQUIRE(fd >= 0);
    std::string path(tmpl);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    ::close(fd);
    return path;
}

void put16(std::vector<uint8_t>& bytes, size_t at, uint16_t v) {
    bytes[at] = static_cast<uint8_t>(v);
    bytes[at + 1] = static_cast<uint8_t>(v >> 8);
}

void put32(std::vector<uint8_t>& bytes, size_t at, uint32_t v) {
    for (int b = 0; b < 4; ++b) bytes[at + b] = static_cast<uint8_t>(v >> (8 * b));
}

// ELF header field offsets (ELF32).
constexpr size_t kEntry = 24, kPhoff = 28, kPhentsize = 42, kPhnum = 44;
constexpr size_t kEhdrSize = 52, kPhdrSize = 32;

// A well-formed ELF32 RISC-V file: entry 0x40, one PT_LOAD segment of two
// words (nop, ebreak) at vaddr 0x40, the program header table right after the
// ELF header and the segment bytes after the table.
std::vector<uint8_t> make_elf() {
    std::vector<uint8_t> bytes(kEhdrSize + kPhdrSize + 8, 0);
    bytes[0] = 0x7F; bytes[1] = 'E'; bytes[2] = 'L'; bytes[3] = 'F';
    bytes[4] = 1;   // ELFCLASS32
    bytes[5] = 1;   // ELFDATA2LSB
    bytes[6] = 1;   // EV_CURRENT
    put16(bytes, 16, 2);    // ET_EXEC
    put16(bytes, 18, 243);  // EM_RISCV
    put32(bytes, 20, 1);
    put32(bytes, kEntry, 0x40);
    put32(bytes, kPhoff, kEhdrSize);
    put16(bytes, 40, kEhdrSize);
    put16(bytes, kPhentsize, kPhdrSize);
    put16(bytes, kPhnum, 1);
    const size_t ph = kEhdrSize;
    const uint32_t seg_off = kEhdrSize + kPhdrSize;
    put32(bytes, ph + 0, 1);         // PT_LOAD
    put32(bytes, ph + 4, seg_off);   // p_offset
    put32(bytes, ph + 8, 0x40);      // p_vaddr
    put32(bytes, ph + 12, 0x40);     // p_paddr
    put32(bytes, ph + 16, 8);        // p_filesz
    put32(bytes, ph + 20, 8);        // p_memsz
    put32(bytes, seg_off, 0x00000013u);
    put32(bytes, seg_off + 4, 0x00100073u);
    return bytes;
}

} // namespace

TEST_CASE("ElfLoader: a well-formed ELF yields its entry and PT_LOAD segment",
          "[elf_loader]") {
    const std::string path = write_temp_file(make_elf());
    const ProgramImage image = load_program_image(path);
    std::remove(path.c_str());
    CHECK(image.entry_pc == 0x40u);
    REQUIRE(image.segments.size() == 1);
    CHECK(image.segments[0].vaddr == 0x40u);
    CHECK(image.segments[0].data.size() == 8);
}

TEST_CASE("ElfLoader: a malformed ELF is rejected, never loaded with segments missing",
          "[elf_loader]") {
    std::vector<uint8_t> bytes = make_elf();
    SECTION("file header cut short") {
        // Shorter than an ELF header but carrying the magic: not a raw binary.
        bytes.resize(20);
    }
    SECTION("program header table cut short") {
        bytes.resize(kEhdrSize + kPhdrSize / 2);
    }
    SECTION("program header table past the end of the file") {
        put32(bytes, kPhoff, 0xFFFFFFF0u);
    }
    SECTION("second program header past the end of the file") {
        put16(bytes, kPhnum, 2);
    }
    SECTION("e_phentsize smaller than a program header") {
        put16(bytes, kPhentsize, 16);
    }
    SECTION("e_phentsize zero") {
        put16(bytes, kPhentsize, 0);
    }
    const std::string path = write_temp_file(bytes);
    CHECK_THROWS_AS(load_program_image(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST_CASE("ElfLoader: fitting segments load into the correct memories",
          "[elf_loader]") {
    FunctionalModel model(make_config());
    ProgramImage image;
    image.entry_pc = 0;
    // Two instructions at PC 0, one data word at 0x800 (past the 1 KB
    // instruction region).
    image.segments.push_back(
        make_segment(0, {0x13, 0x00, 0x00, 0x00,      // nop (addi x0,x0,0)
                         0x73, 0x00, 0x10, 0x00}));   // ebreak
    image.segments.push_back(make_segment(0x800, {0xEF, 0xBE, 0xAD, 0xDE}));

    REQUIRE_NOTHROW(load_image_into_model(model, image));
    CHECK(model.instruction_memory().read(0) == 0x00000013u);
    CHECK(model.instruction_memory().read(4) == 0x00100073u);
    CHECK(model.memory().read32(0x800) == 0xDEADBEEFu);
}

TEST_CASE("ElfLoader: instruction segment past the instruction-memory "
          "boundary is rejected, not clipped",
          "[elf_loader]") {
    FunctionalModel model(make_config());  // 1 KB instruction memory
    ProgramImage image;
    // 8-byte segment starting 4 bytes below the boundary -- the old loader
    // silently clipped the second word.
    image.segments.push_back(
        make_segment(1020, {1, 0, 0, 0, 2, 0, 0, 0}));
    CHECK_THROWS_AS(load_image_into_model(model, image), std::runtime_error);
}

TEST_CASE("ElfLoader: data segment past the end of data memory is rejected, "
          "not dropped",
          "[elf_loader]") {
    FunctionalModel model(make_config());  // 64 KB data memory
    ProgramImage image;
    // Starts in-bounds, ends 4 bytes past the end -- the old loader silently
    // skipped the whole segment.
    image.segments.push_back(
        make_segment(64 * 1024 - 4, {1, 2, 3, 4, 5, 6, 7, 8}));
    CHECK_THROWS_AS(load_image_into_model(model, image), std::runtime_error);
}

TEST_CASE("ElfLoader: misaligned instruction segment vaddr is rejected",
          "[elf_loader]") {
    FunctionalModel model(make_config());
    ProgramImage image;
    image.segments.push_back(make_segment(2, {0x13, 0x00, 0x00, 0x00}));
    CHECK_THROWS_AS(load_image_into_model(model, image), std::runtime_error);
}

TEST_CASE("ElfLoader: trailing partial instruction word is zero-padded, "
          "not dropped",
          "[elf_loader]") {
    FunctionalModel model(make_config());
    ProgramImage image;
    // 6-byte segment: one full word + 2 trailing bytes.
    image.segments.push_back(
        make_segment(0, {0x13, 0x00, 0x00, 0x00, 0xAA, 0xBB}));
    REQUIRE_NOTHROW(load_image_into_model(model, image));
    CHECK(model.instruction_memory().read(0) == 0x00000013u);
    CHECK(model.instruction_memory().read(4) == 0x0000BBAAu);
}

TEST_CASE("ElfLoader: load_data rejects a file that does not fit",
          "[elf_loader]") {
    FunctionalModel model(make_config());  // 64 KB data memory
    const std::string path = write_temp_file({1, 2, 3, 4, 5, 6, 7, 8});

    SECTION("fits exactly at the end") {
        REQUIRE_NOTHROW(load_data(model, path, 64 * 1024 - 8));
        CHECK(model.memory().read8(64 * 1024 - 8) == 1);
        CHECK(model.memory().read8(64 * 1024 - 1) == 8);
    }
    SECTION("overruns the end") {
        CHECK_THROWS_AS(load_data(model, path, 64 * 1024 - 4),
                        std::runtime_error);
    }
    std::remove(path.c_str());
}

TEST_CASE("ElfLoader: load_lookup_table rejects a file larger than the table",
          "[elf_loader]") {
    SimConfig config = make_config();
    config.lookup_table_entries = 2;
    FunctionalModel model(config);
    const std::string path =
        write_temp_file({1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0});  // 3 entries
    CHECK_THROWS_AS(load_lookup_table(model, path), std::runtime_error);
    std::remove(path.c_str());
}
