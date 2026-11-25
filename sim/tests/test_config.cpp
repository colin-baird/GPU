#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/parse_number.h"
#include "temp_json.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace gpu_sim;

namespace {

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
    CHECK(c.dramsim3_request_fifo_depth == 96u);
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
        "dramsim3_request_fifo_depth": 96,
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
    CHECK(c.dramsim3_request_fifo_depth == 96u);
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

TEST_CASE("SimConfig::validate rejects a zero burst size before any rule divides by it",
          "[config]") {
    for (const char* backend : {"fixed", "dramsim3", "hbm_f2"}) {
        INFO(backend);
        SimConfig c;
        c.memory_backend = backend;
        c.dramsim3_bytes_per_burst = 0;
        REQUIRE_THROWS_WITH(c.validate(), "dramsim3_bytes_per_burst must be > 0");
    }
}

TEST_CASE("SimConfig::validate rejects undersized DRAMSim3 request FIFO",
          "[config]") {
    SimConfig c;
    c.memory_backend = "dramsim3";
    c.dramsim3_config_path = "dram.ini";
    // (num_mshrs + copy_engine_max_inflight + write_buffer_depth) *
    // chunks_per_line = (4+16+4)*4 = 96.
    c.dramsim3_request_fifo_depth = 32;
    REQUIRE_THROWS_AS(c.validate(), std::invalid_argument);

    // Exactly the minimum is acceptable.
    c.dramsim3_request_fifo_depth = 96;
    REQUIRE_NOTHROW(c.validate());

    // The check is gated on memory_backend; under "fixed" it doesn't fire.
    SimConfig f;
    f.memory_backend = "fixed";
    f.dramsim3_request_fifo_depth = 1;
    REQUIRE_NOTHROW(f.validate());
}

TEST_CASE("SimConfig::validate requires an ini under memory_backend dramsim3",
          "[config]") {
    // Without the rule the run fails later, inside the backend's constructor.
    using Catch::Matchers::Contains;
    Argv av({"prog", "--memory-backend=dramsim3"});
    SimConfig c;
    c.apply_cli_overrides(av.argc(), av.argv());
    CHECK_THROWS_WITH(c.validate(), Contains("dramsim3_config_path"));

    c.dramsim3_config_path = "dram.ini";
    CHECK_NOTHROW(c.validate());

    SimConfig f;
    CHECK(f.dramsim3_config_path.empty());
    CHECK_NOTHROW(f.validate());
}

TEST_CASE("SimConfig::apply_cli_overrides sets DRAMSim3 knobs", "[config]") {
    Argv av({
        "prog",
        "--memory-backend=dramsim3",
        "--dramsim3-config-path=/etc/dram.ini",
        "--dramsim3-output-dir=/tmp/out",
        "--fpga-clock-mhz=120.5",
        "--dram-clock-mhz=800.0",
        "--dramsim3-request-fifo-depth=96",
        "--dramsim3-bytes-per-burst=32",
    });

    SimConfig c;
    c.apply_cli_overrides(av.argc(), av.argv());

    CHECK(c.memory_backend == "dramsim3");
    CHECK(c.dramsim3_config_path == "/etc/dram.ini");
    CHECK(c.dramsim3_output_dir == "/tmp/out");
    CHECK(c.fpga_clock_mhz == Approx(120.5));
    CHECK(c.dram_clock_mhz == Approx(800.0));
    CHECK(c.dramsim3_request_fifo_depth == 96u);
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

TEST_CASE("SimConfig: an unsigned value is decimal or 0x hex, consumed whole, below 2^32",
          "[config][parse]") {
    // A prefix parse reads 0x100 as 0 and 4x as 4, and a cast truncates 2^32 to 0.
    Argv ok({"prog", "--start-pc=0x100", "--arg0=4294967295", "--arg1=0XfF",
             "--mem-channel-latency-cycles=0x19,32"});
    SimConfig c;
    c.apply_cli_overrides(ok.argc(), ok.argv());
    CHECK(c.start_pc == 0x100u);
    CHECK(c.kernel_args[0] == 0xFFFFFFFFu);
    CHECK(c.kernel_args[1] == 0xFFu);
    CHECK(c.mem_channel_latency_cycles == std::vector<uint32_t>{25, 32});

    for (const char* bad : {"--num-warps=4x", "--num-warps=-1", "--num-warps=+4",
                            "--num-warps= 4", "--num-warps=0x", "--num-warps=",
                            "--external-memory-size-bytes=4294967296",
                            "--start-pc=0x100000000", "--num-warps=4.0",
                            "--mem-channel-latency-cycles=25,32x"}) {
        INFO(bad);
        Argv av({"prog", bad});
        SimConfig b;
        CHECK_THROWS_AS(b.apply_cli_overrides(av.argc(), av.argv()), std::invalid_argument);
    }

    const std::string json = write_temp_json(
        "{\n  \"start_pc\": 0x100,\n  \"mem_channel_latency_cycles\": [0x10, 17]\n}\n");
    const SimConfig j = SimConfig::from_json(json);
    std::remove(json.c_str());
    CHECK(j.start_pc == 0x100u);
    CHECK(j.mem_channel_latency_cycles == std::vector<uint32_t>{16, 17});
    for (const char* bad : {"\"num_warps\": 4x", "\"num_warps\": \"4x\"",
                            "\"external_memory_size_bytes\": 4294967296",
                            "\"num_warps\": -1"}) {
        INFO(bad);
        const std::string path = write_temp_json(std::string("{\n  ") + bad + "\n}\n");
        CHECK_THROWS_AS(SimConfig::from_json(path), std::invalid_argument);
        std::remove(path.c_str());
    }
}

TEST_CASE("parse_u32 and parse_u64 share the config grammar at their own widths",
          "[config][parse]") {
    uint32_t u32 = 7;
    uint64_t u64 = 7;
    CHECK(parse_u32("0xFFFFFFFF", u32));
    CHECK(u32 == 0xFFFFFFFFu);
    CHECK(parse_u32("010", u32));
    CHECK(u32 == 10u);
    CHECK(parse_u64("18446744073709551615", u64));
    CHECK(u64 == UINT64_MAX);
    CHECK(parse_u64("0x100000000", u64));
    CHECK(u64 == 0x100000000ull);
    for (const char* bad : {"", "5x", "-1", "+1", " 5", "5 ", "0x", "0x1g", "1e3",
                            "4294967296"}) {
        INFO(bad);
        u32 = 7;
        CHECK_FALSE(parse_u32(bad, u32));
        CHECK(u32 == 7u);
    }
    for (const char* bad : {"18446744073709551616", "0x10000000000000000", "5x", "-1"}) {
        INFO(bad);
        u64 = 7;
        CHECK_FALSE(parse_u64(bad, u64));
        CHECK(u64 == 7u);
    }
}

TEST_CASE("SimConfig: a clock value is consumed whole", "[config][parse]") {
    Argv ok({"prog", "--fpga-clock-mhz=250.5", "--axi-clock-mhz=4.5e2"});
    SimConfig c;
    c.apply_cli_overrides(ok.argc(), ok.argv());
    CHECK(c.fpga_clock_mhz == Approx(250.5));
    CHECK(c.axi_clock_mhz == Approx(450.0));

    Argv bad({"prog", "--fpga-clock-mhz=250MHz"});
    SimConfig b;
    CHECK_THROWS_AS(b.apply_cli_overrides(bad.argc(), bad.argv()), std::invalid_argument);
    const std::string path = write_temp_json("{\n  \"dram_clock_mhz\": 900x\n}\n");
    CHECK_THROWS_AS(SimConfig::from_json(path), std::invalid_argument);
    std::remove(path.c_str());
}

TEST_CASE("SimConfig: a boolean is true, 1, false or 0 in JSON and on the command line",
          "[config][parse]") {
    // Anything else reading as false would turn a mistyped "yes" into the opposite setting.
    const std::string path = write_temp_json(
        "{\n  \"trace_enabled\": 1,\n  \"functional_only\": \"true\",\n"
        "  \"tmemrd_hazard_fatal\": 0,\n  \"l1_banked_line_port\": false\n}\n");
    const SimConfig j = SimConfig::from_json(path);
    std::remove(path.c_str());
    CHECK(j.trace_enabled);
    CHECK(j.functional_only);
    CHECK_FALSE(j.tmemrd_hazard_fatal);
    CHECK_FALSE(j.l1_banked_line_port);

    Argv ok({"prog", "--shared-mem-dual-port=0", "--trace-enabled=true",
             "--tmemrd-hazard-fatal=false", "--functional-only=1"});
    SimConfig c;
    c.apply_cli_overrides(ok.argc(), ok.argv());
    CHECK_FALSE(c.shared_mem_dual_port);
    CHECK(c.trace_enabled);
    CHECK_FALSE(c.tmemrd_hazard_fatal);
    CHECK(c.functional_only);

    for (const char* bad : {"yes", "TRUE", "on", "", "2"}) {
        INFO(bad);
        Argv av({"prog", std::string("--tmemrd-hazard-fatal=") + bad});
        SimConfig b;
        CHECK_THROWS_AS(b.apply_cli_overrides(av.argc(), av.argv()), std::invalid_argument);
        const std::string p =
            write_temp_json(std::string("{\n  \"shared_mem_dual_port\": ") + bad + "\n}\n");
        CHECK_THROWS_AS(SimConfig::from_json(p), std::invalid_argument);
        std::remove(p.c_str());
    }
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

TEST_CASE("SimConfig: tensor_sum_pipeline_depth defaults to 2, is read from JSON "
          "and the CLI, and is bounded like its sibling array depths",
          "[config]") {
    // The adder-tree depth is the third term of the in-array latency (spec
    // sec 4.6.1). A key missing from either source table would silently run
    // a swept depth at the default.
    SimConfig defaults;
    CHECK(defaults.tensor_sum_pipeline_depth == 2u);

    const std::string path = write_temp_json(R"({
        "tensor_sum_pipeline_depth": 3
    })");
    SimConfig from_file = SimConfig::from_json(path);
    CHECK(from_file.tensor_sum_pipeline_depth == 3u);
    std::remove(path.c_str());

    Argv av({"prog", "--tensor-sum-pipeline-depth=1"});
    SimConfig from_cli;
    from_cli.apply_cli_overrides(av.argc(), av.argv());
    CHECK(from_cli.tensor_sum_pipeline_depth == 1u);

    // The same typo bound as tensor_mac_pipeline_depth and
    // tensor_array_input_stage_depth: [0, 64].
    SimConfig c;
    c.tensor_sum_pipeline_depth = 0;
    REQUIRE_NOTHROW(c.validate());
    c.tensor_sum_pipeline_depth = 64;
    REQUIRE_NOTHROW(c.validate());
    c.tensor_sum_pipeline_depth = 65;
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);
}

TEST_CASE("SimConfig: the in-array latency has a floor and the input stage "
          "stays inside the slot hold window",
          "[config]") {
    // L = input stage + MAC pipe + adder tree (spec sec 4.6.1). It must be at
    // least 3, or the three-cycle TMEMRD lookahead misses a tile's first
    // accumulate read, and above tensor_stage_readout_depth, or the RTL drain
    // arms a tile's walk on the chain point of the TMEMZ ahead of it.
    SimConfig c;
    REQUIRE_NOTHROW(c.validate());  // 1 + 3 + 2 = 6 against a readout depth of 3

    c.tensor_mac_pipeline_depth = 1;
    c.tensor_sum_pipeline_depth = 2;  // L = 4: the floor at readout depth 3
    REQUIRE_NOTHROW(c.validate());
    c.tensor_sum_pipeline_depth = 1;  // L = 3 == readout depth
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);

    c.tensor_stage_readout_depth = 2;  // L = 3 > 2, and L >= 3
    REQUIRE_NOTHROW(c.validate());
    c.tensor_stage_readout_depth = 1;
    c.tensor_mac_pipeline_depth = 0;
    c.tensor_sum_pipeline_depth = 1;  // L = 2 > 1, but below the lookahead
    CHECK_THROWS_AS(c.validate(), std::invalid_argument);

    // The weight commit at S + 1 + input stage must not pass the slot's
    // release at S + tensor_array_dim.
    SimConfig d;
    d.tensor_array_input_stage_depth = d.tensor_array_dim - 1;
    REQUIRE_NOTHROW(d.validate());
    d.tensor_array_input_stage_depth = d.tensor_array_dim;
    CHECK_THROWS_AS(d.validate(), std::invalid_argument);
}

TEST_CASE("SimConfig::validate bounds the read-id budget by the transport's "
          "id field",
          "[config][copy]") {
    // Spec sec 5.3.4: the L1 owns ids [0, num_mshrs) and the copy engine
    // [num_mshrs, num_mshrs + copy_engine_max_inflight), both carried in the
    // one kMemReadIdBits-wide field the RTL transport is built with. A sum
    // past 2^kMemReadIdBits would wrap an id onto the other requester's range
    // in hardware, so the model must refuse it rather than run it.
    const uint32_t ids = 1u << SimConfig::kMemReadIdBits;
    using Catch::Matchers::Contains;

    SimConfig defaults;
    REQUIRE_NOTHROW(defaults.validate());
    CHECK(defaults.num_mshrs + defaults.copy_engine_max_inflight <= ids);

    SECTION("a budget that exactly fills the field is legal") {
        SimConfig c;
        c.num_mshrs = ids / 2;
        c.copy_engine_max_inflight = ids / 2;
        CHECK_NOTHROW(c.validate());
    }
    SECTION("one id past the field is rejected through the MSHR term") {
        SimConfig c;
        c.num_mshrs = ids / 2 + 1;
        c.copy_engine_max_inflight = ids / 2;
        CHECK_THROWS_WITH(c.validate(), Contains("kMemReadIdBits"));
    }
    SECTION("a line-buffer budget as wide as the field leaves no MSHR ids") {
        SimConfig c;
        c.num_mshrs = 1;
        c.copy_engine_max_inflight = ids;
        CHECK_THROWS_WITH(c.validate(), Contains("kMemReadIdBits"));
    }
    SECTION("the sum is not computed in a width that can wrap") {
        // 0xFFFFFFFF + 1 wraps to 0 in uint32_t, which a 32-bit sum would
        // accept as fitting.
        SimConfig c;
        c.num_mshrs = 0xFFFFFFFFu;
        c.copy_engine_max_inflight = 1;
        CHECK_THROWS_WITH(c.validate(), Contains("kMemReadIdBits"));
    }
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

// ---------------------------------------------------------------------------
// Environment seeds for the scratchpad geometry / charge model (spec §5.7).
//
// Both seeds are read from SimConfig's DEFAULT MEMBER INITIALIZERS, so they
// are evaluated once per SimConfig construction -- which is what lets the
// self-contained benches pick an override up with no per-bench wiring, and
// also what makes them testable by constructing a SimConfig under a given
// environment. Every case below sets the variable, constructs, and restores
// the previous value, so the tests are order-independent.
// ---------------------------------------------------------------------------

namespace {

// Set an environment variable for the duration of a scope and restore the
// previous value (or its absence) on exit.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        const char* prev = ::getenv(name);
        if (prev != nullptr) {
            had_previous_ = true;
            previous_ = prev;
        }
        if (value == nullptr) {
            ::unsetenv(name);
        } else {
            ::setenv(name, value, /*overwrite=*/1);
        }
    }
    ~ScopedEnv() {
        if (had_previous_) {
            ::setenv(name_, previous_.c_str(), /*overwrite=*/1);
        } else {
            ::unsetenv(name_);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    bool had_previous_ = false;
    std::string previous_;
};

constexpr const char* kBanksEnv = "GPU_SIM_SHARED_MEM_BANKS";
constexpr const char* kFixedMappingEnv = "GPU_SIM_SMEM_FIXED_MAPPING";

}  // namespace

TEST_CASE("smem_banks_env_default: unset seeds the spec §5.7 default of 16",
          "[config][shared_memory]") {
    ScopedEnv guard(kBanksEnv, nullptr);
    CHECK(smem_banks_env_default() == 16u);
    // The seed is what SimConfig's default member initializer reads, so a
    // freshly constructed config carries it.
    SimConfig c;
    CHECK(c.shared_mem_banks == 16u);
}

TEST_CASE("smem_banks_env_default: honors a legal power-of-two override",
          "[config][shared_memory]") {
    // 32 is the value the RTL replay capture fixtures pin to keep their
    // traces aligned with the 32-bank RTL scratchpad.
    {
        ScopedEnv guard(kBanksEnv, "32");
        CHECK(smem_banks_env_default() == 32u);
        SimConfig c;
        CHECK(c.shared_mem_banks == 32u);
        CHECK_NOTHROW(c.validate());
    }
    for (const char* v : {"1", "2", "4", "8", "16"}) {
        ScopedEnv guard(kBanksEnv, v);
        SimConfig c;
        CHECK(c.shared_mem_banks == static_cast<uint32_t>(std::atoi(v)));
        CHECK_NOTHROW(c.validate());
    }
}

TEST_CASE("smem_banks_env_default: unparsable, zero, and out-of-range values "
          "fall back to 16",
          "[config][shared_memory]") {
    // §5.7 bounds the bank count at "power-of-two, <= WARP_SIZE", so 64 is
    // out of range on a 32-lane warp; 0 would divide by zero in the phase
    // count; trailing junk means the operator mistyped the value and must not
    // be silently truncated to its numeric prefix.
    for (const char* v : {"", "abc", "0", "64", "16x", " 16", "-8", "1e3"}) {
        ScopedEnv guard(kBanksEnv, v);
        INFO("GPU_SIM_SHARED_MEM_BANKS=\"" << v << "\"");
        CHECK(smem_banks_env_default() == 16u);
    }
}

TEST_CASE("smem_banks_env_default: a non-power-of-two seed never reaches a "
          "validated SimConfig",
          "[config][shared_memory]") {
    // §5.7 requires a power-of-two bank count -- the phase count
    // WARP_SIZE/banks and the bank mask banks-1 are both meaningless
    // otherwise. Whether the seed itself rejects the value or validate()
    // does, no live SimConfig may carry a non-power-of-two.
    for (const char* v : {"3", "5", "12", "24"}) {
        ScopedEnv guard(kBanksEnv, v);
        INFO("GPU_SIM_SHARED_MEM_BANKS=\"" << v << "\"");
        SimConfig c;
        const uint32_t banks = c.shared_mem_banks;
        const bool power_of_two = banks != 0 && (banks & (banks - 1)) == 0;
        if (power_of_two) {
            CHECK(banks == 16u);
        } else {
            CHECK_THROWS_AS(c.validate(), std::invalid_argument);
        }
    }
}

TEST_CASE("smem_fixed_mapping_env_default: the phased datapath charge is the "
          "default and only \"0\" disables it",
          "[config][shared_memory]") {
    {
        ScopedEnv guard(kFixedMappingEnv, nullptr);
        CHECK(smem_fixed_mapping_env_default());
        SimConfig c;
        CHECK(c.shared_mem_fixed_mapping);
    }
    {
        ScopedEnv guard(kFixedMappingEnv, "0");
        CHECK_FALSE(smem_fixed_mapping_env_default());
        SimConfig c;
        CHECK_FALSE(c.shared_mem_fixed_mapping);
    }
    // Every other value -- including an empty string and near-misses of "0"
    // -- leaves the architectural default in force. The flag is an opt-OUT of
    // the spec model, so anything that is not exactly the documented opt-out
    // token must keep it on rather than guess.
    for (const char* v : {"", "1", "true", "00", "0 ", " 0", "no", "false"}) {
        ScopedEnv guard(kFixedMappingEnv, v);
        INFO("GPU_SIM_SMEM_FIXED_MAPPING=\"" << v << "\"");
        CHECK(smem_fixed_mapping_env_default());
    }
}

TEST_CASE("scratchpad env seeds are independent of one another",
          "[config][shared_memory]") {
    // Adversarial against a shared parse helper: narrowing the banks must not
    // disturb the charge model, and disabling the charge model must not
    // disturb the geometry.
    ScopedEnv banks(kBanksEnv, "8");
    ScopedEnv fixed(kFixedMappingEnv, "0");
    SimConfig c;
    CHECK(c.shared_mem_banks == 8u);
    CHECK_FALSE(c.shared_mem_fixed_mapping);
    CHECK_NOTHROW(c.validate());
}

TEST_CASE("num_ldst_units_env_default: unset seeds the spec §5.1 default of 8",
          "[config][env]") {
    unsetenv("GPU_SIM_NUM_LDST_UNITS");
    CHECK(num_ldst_units_env_default() == 8);
    SimConfig config;
    CHECK(config.num_ldst_units == 8);
}

TEST_CASE("num_ldst_units_env_default: honors a legal override and falls back "
          "on garbage", "[config][env]") {
    // Legal values sweep the AGEN cadence: ceil(32 / n) cycles per warp
    // memory op.
    for (const char* v : {"32", "16", "4", "2", "1"}) {
        setenv("GPU_SIM_NUM_LDST_UNITS", v, 1);
        CHECK(num_ldst_units_env_default() == std::stoul(v));
    }
    // Unparsable / zero / out-of-range fall back to the default rather than
    // constructing an invalid machine.
    for (const char* v : {"0", "33", "eight", ""}) {
        setenv("GPU_SIM_NUM_LDST_UNITS", v, 1);
        CHECK(num_ldst_units_env_default() == 8);
    }
    unsetenv("GPU_SIM_NUM_LDST_UNITS");
}

// ---------------------------------------------------------------------------
// sim_threads: the simulation thread count, seeded from GPU_SIM_THREADS
// through the field's default initializer.
// ---------------------------------------------------------------------------

namespace {
constexpr const char* kSimThreadsEnv = "GPU_SIM_THREADS";
}  // namespace

TEST_CASE("sim_threads_env_default: unset and empty seed 4", "[config][env][threads]") {
    {
        ScopedEnv guard(kSimThreadsEnv, nullptr);
        CHECK(sim_threads_env_default() == 4u);
        SimConfig c;
        CHECK(c.sim_threads == 4u);
        CHECK_NOTHROW(c.validate());
    }
    {
        ScopedEnv guard(kSimThreadsEnv, "");
        CHECK(sim_threads_env_default() == 4u);
        CHECK(SimConfig().sim_threads == 4u);
    }
}

TEST_CASE("sim_threads_env_default: honors legal counts through the field's "
          "initializer", "[config][env][threads]") {
    // `check` exports 1: a seed that ignored the variable would run the whole
    // regression on the multi-thread path.
    for (const char* v : {"1", "8", "32", "2"}) {
        INFO("GPU_SIM_THREADS=" << v);
        ScopedEnv guard(kSimThreadsEnv, v);
        CHECK(sim_threads_env_default() == std::stoul(v));
        SimConfig c;
        CHECK(c.sim_threads == std::stoul(v));
        CHECK_NOTHROW(c.validate());
    }
}

TEST_CASE("sim_threads_env_default: zero, out-of-range and unparsable seeds fall "
          "back to 4", "[config][env][threads]") {
    // A fallback that let 0 or 33 through would construct a SimConfig that
    // validate() rejects, from the environment alone.
    for (const char* v : {"0", "33", "abc", "8x", "-1", "4294967300"}) {
        INFO("GPU_SIM_THREADS=" << v);
        ScopedEnv guard(kSimThreadsEnv, v);
        CHECK(sim_threads_env_default() == 4u);
        SimConfig c;
        CHECK(c.sim_threads == 4u);
        CHECK_NOTHROW(c.validate());
    }
}

TEST_CASE("SimConfig::validate bounds sim_threads to [1, 32]", "[config][threads]") {
    ScopedEnv guard(kSimThreadsEnv, nullptr);
    for (uint32_t ok : {1u, 32u}) {
        SimConfig c;
        c.sim_threads = ok;
        CHECK_NOTHROW(c.validate());
    }
    for (uint32_t bad : {0u, 33u}) {
        INFO("sim_threads=" << bad);
        SimConfig c;
        c.sim_threads = bad;
        CHECK_THROWS_AS(c.validate(), std::invalid_argument);
    }
}

TEST_CASE("SimConfig::apply_cli_overrides: --sim-threads beats the environment seed",
          "[config][env][threads]") {
    // The environment only seeds the default initializer; an explicit flag
    // set afterwards must win, or a ctest that pins a thread count on the
    // command line would silently run at check's exported 1.
    ScopedEnv guard(kSimThreadsEnv, "8");
    Argv av({"prog", "--sim-threads=2"});
    SimConfig c;
    REQUIRE(c.sim_threads == 8u);
    c.apply_cli_overrides(av.argc(), av.argv());
    CHECK(c.sim_threads == 2u);
    CHECK_NOTHROW(c.validate());

    // An out-of-range flag reaches validate() rather than being clamped.
    Argv bad({"prog", "--sim-threads=0"});
    SimConfig b;
    b.apply_cli_overrides(bad.argc(), bad.argv());
    CHECK(b.sim_threads == 0u);
    CHECK_THROWS_AS(b.validate(), std::invalid_argument);
}

TEST_CASE("SimConfig::from_json reads sim_threads", "[config][threads]") {
    ScopedEnv guard(kSimThreadsEnv, "1");
    const std::string path = write_temp_json("{\n    \"sim_threads\": 16\n}\n");
    const SimConfig c = SimConfig::from_json(path);
    std::remove(path.c_str());
    CHECK(c.sim_threads == 16u);
}

TEST_CASE("SimConfig::effective_sim_threads is 1 under the text trace and sim_threads otherwise",
          "[config][threads]") {
    // The per-cycle text trace is written by every SM from inside its tick;
    // on more than one thread the SMs' lines would interleave, so the run
    // drops to one thread whatever sim_threads says.
    ScopedEnv guard(kSimThreadsEnv, "1");
    for (uint32_t t : {1u, 2u, 4u, 12u, 32u}) {
        SimConfig c;
        c.sim_threads = t;
        CAPTURE(t);
        CHECK(c.effective_sim_threads() == t);
        c.trace_enabled = true;
        CHECK(c.effective_sim_threads() == 1u);
        // The setting itself is left alone: only the count a run uses drops.
        CHECK(c.sim_threads == t);
    }
    SECTION("through the command line, in either flag order") {
        Argv a({"prog", "--trace", "--sim-threads=8"});
        Argv b({"prog", "--sim-threads=8", "--trace"});
        Argv t({"prog", "--sim-threads=8", "--trace-text"});
        for (Argv* av_ptr : {&a, &b, &t}) {
            Argv& av = *av_ptr;
            SimConfig c;
            c.apply_cli_overrides(av.argc(), av.argv());
            CHECK(c.sim_threads == 8u);
            CHECK(c.trace_enabled);
            CHECK(c.effective_sim_threads() == 1u);
        }
        Argv plain({"prog", "--sim-threads=8"});
        SimConfig c;
        c.apply_cli_overrides(plain.argc(), plain.argv());
        CHECK(c.effective_sim_threads() == 8u);
    }
}
