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

} // namespace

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
