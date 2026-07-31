#include "catch.hpp"
#include "gpu_sim/config.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace gpu_sim;

namespace {

// Write `body` into a uniquely-named temporary file and return the path.
// Caller is responsible for the file's lifetime; we just create + return.
std::string write_temp_json(const std::string& body) {
    char tmpl[] = "/tmp/gpu_sim_test_config_XXXXXX";
    int fd = mkstemp(tmpl);
    REQUIRE(fd >= 0);
    std::string path(tmpl);
    // Append a .json extension on disk via rename so future readers see it.
    std::ofstream out(path);
    out << body;
    out.close();
    ::close(fd);
    return path;
}

// argv-style helper for CLI tests.
struct Argv {
    std::vector<std::string> storage;
    std::vector<char*>       ptrs;

    explicit Argv(std::initializer_list<std::string> args) : storage(args) {
        ptrs.reserve(storage.size());
        for (auto& s : storage) ptrs.push_back(s.data());
    }

    int    argc() const { return static_cast<int>(ptrs.size()); }
    char** argv()       { return ptrs.data(); }
};

} // namespace

TEST_CASE("SimConfig: default values for memory-backend knobs", "[config]") {
    SimConfig c;
    CHECK(c.memory_backend == "fixed");
    CHECK(c.dramsim3_config_path.empty());
    CHECK(c.dramsim3_output_dir == "/tmp/dramsim3");
    CHECK(c.fpga_clock_mhz == Approx(150.0));
    CHECK(c.dram_clock_mhz == Approx(400.0));
    CHECK(c.dramsim3_request_fifo_depth == 64u);
    CHECK(c.dramsim3_bytes_per_burst == 32u);
    REQUIRE_NOTHROW(c.validate());
}

TEST_CASE("SimConfig: default DRAMSim3 request FIFO depth equals worst case",
          "[config]") {
    // The default sizing is exactly (num_mshrs + copy_engine_max_inflight +
    // write_buffer_depth) * (cache_line_size_bytes /
    // dramsim3_bytes_per_burst) -- one term per read requester (spec §5.3.4)
    // plus the write buffer. Anything larger is wasteful; anything smaller
    // can drop requests under worst-case traffic. Reads off SimConfig
    // defaults to make the relationship explicit.
    SimConfig c;
    const uint32_t chunks_per_line =
        c.cache_line_size_bytes / c.dramsim3_bytes_per_burst;
    const uint32_t worst_case =
        (c.num_mshrs + c.copy_engine_max_inflight + c.write_buffer_depth) *
        chunks_per_line;
    REQUIRE(c.dramsim3_request_fifo_depth == worst_case);
}

TEST_CASE("SimConfig::from_json parses all DRAMSim3 knobs", "[config]") {
    const std::string json = R"({
        "num_warps": 4,
        "memory_backend": "dramsim3",
        "dramsim3_config_path": "sim/configs/dram/DDR3_4Gb_x16_800.ini",
        "dramsim3_output_dir": "/tmp/dramsim3-test",
        "fpga_clock_mhz": 200.0,
        "dram_clock_mhz": 533.3,
        "dramsim3_request_fifo_depth": 64,
        "dramsim3_bytes_per_burst": 32
    })";
    const std::string path = write_temp_json(json);

    SimConfig c = SimConfig::from_json(path);
    std::remove(path.c_str());

    CHECK(c.memory_backend == "dramsim3");
    CHECK(c.dramsim3_config_path == "sim/configs/dram/DDR3_4Gb_x16_800.ini");
    CHECK(c.dramsim3_output_dir == "/tmp/dramsim3-test");
    CHECK(c.fpga_clock_mhz == Approx(200.0));
    CHECK(c.dram_clock_mhz == Approx(533.3));
    CHECK(c.dramsim3_request_fifo_depth == 64u);
    CHECK(c.dramsim3_bytes_per_burst == 32u);
    REQUIRE_NOTHROW(c.validate());
}

TEST_CASE("SimConfig::validate rejects unknown memory_backend", "[config]") {
    SimConfig c;
    c.memory_backend = "rambus";
    REQUIRE_THROWS_AS(c.validate(), std::invalid_argument);
}

TEST_CASE("SimConfig::validate rejects non-positive clocks", "[config]") {
    SimConfig c;
    c.fpga_clock_mhz = 0.0;
    REQUIRE_THROWS_AS(c.validate(), std::invalid_argument);

    SimConfig d;
    d.dram_clock_mhz = -1.0;
    REQUIRE_THROWS_AS(d.validate(), std::invalid_argument);
}

TEST_CASE("SimConfig::validate requires line size to be multiple of burst",
          "[config]") {
    SimConfig c;
    // Default line=128 with burst=48 isn't a multiple — invalid.
    c.dramsim3_bytes_per_burst = 48;
    REQUIRE_THROWS_AS(c.validate(), std::invalid_argument);

    // 128 % 32 == 0 is fine.
    c.dramsim3_bytes_per_burst = 32;
    REQUIRE_NOTHROW(c.validate());
}

TEST_CASE("SimConfig::validate rejects undersized DRAMSim3 request FIFO",
          "[config]") {
    SimConfig c;
    c.memory_backend = "dramsim3";
    // (num_mshrs + copy_engine_max_inflight + write_buffer_depth) *
    // chunks_per_line = (4+8+4)*4 = 64.
    c.dramsim3_request_fifo_depth = 32;
    REQUIRE_THROWS_AS(c.validate(), std::invalid_argument);

    // Exactly the minimum is acceptable.
    c.dramsim3_request_fifo_depth = 64;
    REQUIRE_NOTHROW(c.validate());

    // The check is gated on memory_backend; under "fixed" it doesn't fire.
    SimConfig f;
    f.memory_backend = "fixed";
    f.dramsim3_request_fifo_depth = 1;
    REQUIRE_NOTHROW(f.validate());
}

TEST_CASE("SimConfig::apply_cli_overrides sets DRAMSim3 knobs", "[config]") {
    Argv av({
        "prog",
        "--memory-backend=dramsim3",
        "--dramsim3-config-path=/etc/dram.ini",
        "--dramsim3-output-dir=/tmp/out",
        "--fpga-clock-mhz=120.5",
        "--dram-clock-mhz=800.0",
        "--dramsim3-request-fifo-depth=64",
        "--dramsim3-bytes-per-burst=32",
    });

    SimConfig c;
    c.apply_cli_overrides(av.argc(), av.argv());

    CHECK(c.memory_backend == "dramsim3");
    CHECK(c.dramsim3_config_path == "/etc/dram.ini");
    CHECK(c.dramsim3_output_dir == "/tmp/out");
    CHECK(c.fpga_clock_mhz == Approx(120.5));
    CHECK(c.dram_clock_mhz == Approx(800.0));
    CHECK(c.dramsim3_request_fifo_depth == 64u);
    CHECK(c.dramsim3_bytes_per_burst == 32u);
    REQUIRE_NOTHROW(c.validate());
}

TEST_CASE("SimConfig::apply_cli_overrides ignores backend-owned flags",
          "[config]") {
    // Backend-parsed flags (--trace-file, --lookup-table, --max-cycles in
    // perf_sim_backend) share argv with the config parser. Unknown keys with
    // non-numeric values must be skipped, not hijacked into the numeric
    // parser -- forcing a value like --trace-file's through it would throw
    // std::invalid_argument.
    Argv av({
        "prog",
        "--trace-file=/tmp/out.json",
        "--lookup-table=tables.bin",
        "--num-warps=4",
    });

    SimConfig c;
    REQUIRE_NOTHROW(c.apply_cli_overrides(av.argc(), av.argv()));
    CHECK(c.num_warps == 4u);  // known keys still apply

    // A KNOWN numeric key with a garbage value must still throw.
    Argv bad({"prog", "--num-warps=lots"});
    SimConfig b;
    REQUIRE_THROWS_AS(b.apply_cli_overrides(bad.argc(), bad.argv()),
                      std::invalid_argument);
}

TEST_CASE("SimConfig::apply_cli_overrides sets divergence_stack_depth",
          "[config]") {
    Argv av({"prog", "--divergence-stack-depth=8"});
    SimConfig c;
    c.apply_cli_overrides(av.argc(), av.argv());
    CHECK(c.divergence_stack_depth == 8u);
}

TEST_CASE("SimConfig: tensor_fifo_depth capped at 255 (8-bit outstanding "
          "counter)",
          "[config]") {
    // The scheduler's FIFO-occupancy gate is the only bound on a single
    // warp's outstanding-tensor count, and the scoreboard's per-warp
    // counter is uint8_t -- a depth of 256+ could wrap it and release
    // TMEMRD/TWAIT early (spec sec 3 parameter table: legal range [1, 255]).
    SimConfig c;
    c.tensor_fifo_depth = 255;
    REQUIRE_NOTHROW(c.validate());
    c.tensor_fifo_depth = 256;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c.tensor_fifo_depth = 0;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
}

TEST_CASE("SimConfig::validate rejects num_sfu_lanes that does not divide WARP_SIZE",
          "[config][sfu]") {
    // Spec §2.3.4: num_sfu_lanes must divide WARP_SIZE (like num_multiply_lanes)
    // so the ceil(WARP_SIZE/lanes) drain-group arithmetic is exact. A value that
    // does not divide, is zero, or exceeds WARP_SIZE must be rejected with a
    // clean std::invalid_argument, not silently accepted.
    SimConfig c;
    c.num_sfu_lanes = 2;   // default, divides 32
    REQUIRE_NOTHROW(c.validate());
    c.num_sfu_lanes = 4;   // divides 32
    REQUIRE_NOTHROW(c.validate());
    c.num_sfu_lanes = 3;   // does NOT divide 32
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c.num_sfu_lanes = 0;   // degenerate
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    c.num_sfu_lanes = WARP_SIZE + 1;  // wider than the warp
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
}

TEST_CASE("SimConfig: divergence_stack_depth is parsed from JSON, not just "
          "the CLI",
          "[config]") {
    // Guards against divergence_stack_depth being parsed by
    // apply_cli_overrides but absent from from_json's key table, which would
    // silently ignore a JSON config that sets it.
    const std::string path = write_temp_json(R"({
        "divergence_stack_depth": 7,
        "num_warps": 2
    })");
    SimConfig c = SimConfig::from_json(path);
    CHECK(c.divergence_stack_depth == 7u);
    CHECK(c.num_warps == 2u);
    std::remove(path.c_str());
}
