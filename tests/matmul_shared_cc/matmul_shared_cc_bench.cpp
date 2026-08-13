// Tensor-core matmul benchmark -- C (kernel_cc) port. This is a near-verbatim
// copy of tests/matmul_shared/matmul_shared_bench.cpp -- same C = A * B
// contract, test vectors, data layout, and verification -- pointed at the
// C-compiled kernel ELF (MATMUL_SHARED_CC_KERNEL_ELF) so the two can be A/B
// compared for functional and cycle parity. The only differences from the
// assembly bench are the kernel ELF macro, the "matmul_shared_cc" JSON label,
// and the error-prefix string.
//
// The kernel computes C via the weight-stationary 16x16 systolic array
// (TMMA) on a 64x128 SM output tile (at the default 8 warps): the warps form a
// 2x4 grid (n_blocks = min(num_warps,4) columns x m_bands = num_warps/n_blocks
// rows), each warp owning a 32(M)x32(N) sub-tile and reducing K in K_s=64
// strips. A/B strips are cooperatively staged into a double-buffered region of
// the shared scratchpad. A and B are both plain row-major INT8 in global memory
// -- no host-side transposition or tiling is needed, since the kernel stages
// arbitrary 16x16 sub-tiles directly out of a row-major source with copy-engine
// 2D-strided TILE descriptors (see mm_stage_a_auto/mm_stage_b in
// matmul_legacy.c; MM_SIMT_STAGE=1 builds the pre-engine SIMT stager,
// which writes byte-identical scratchpad contents).
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include "../common/copy_boundary_capture.h"
#include "../common/memory_boundary_capture.h"
#include "../common/tensor_boundary_capture.h"

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

// Tensor-core geometry constants; must match matmul_legacy.c. The warps
// form an n_blocks x m_bands grid (n_blocks = min(num_warps,4), m_bands =
// num_warps/n_blocks), each warp computing a 32(M)x32(N) sub-tile and reducing
// K in K_s=64 strips. The SM output tile is (32*m_bands) x (32*n_blocks).
constexpr uint32_t kSubTile = 32;       // per-warp sub-tile edge (M and N)
constexpr uint32_t kKStrip = 64;        // cooperative K-strip round (4 k-tiles)
constexpr uint32_t kMaxNBlocks = 4;     // n_blocks = min(num_warps, 4)
constexpr uint32_t kABaseDefault = 0x00002000;
// SMEM layout (mm_common.h): two decoupled, independently ping-ponged
// regions at fixed offsets -- A [0,16384) = 2 parities x 8192-B super-strips
// (64 M-rows x 128 K-cols) and B [16384,32768) = 2 parities x 8192 B (n_blocks B
// strips of 2,048 B each). The fixed 2*8192 (A) + 2*8192 (B) = 32 KB layout
// is exactly full at 8 warps; smaller warp counts leave the regions partly used.
constexpr uint32_t kSmemFootprintBytes = 32768u;   // 2x8192 A + 2x8192 B (fixed)
// --narrow (matmul_narrow.c) widens the B region to THREE parities so its round
// loop can hold two rounds of staging in flight, so its map is 2x8192 A +
// 3x8192 B and its launches raise the scratchpad to 10,240 words.
constexpr uint32_t kSmemFootprintNarrowBytes = 40960u;
constexpr uint32_t kSmemWordsNarrow = kSmemFootprintNarrowBytes / 4u;

// Warp grid derived from the resident-warp count (must match kernel_main).
uint32_t n_blocks_for(uint32_t num_warps) {
    return num_warps < kMaxNBlocks ? num_warps : kMaxNBlocks;
}
uint32_t m_bands_for(uint32_t num_warps) {
    return num_warps / n_blocks_for(num_warps);
}

struct Shape {
    uint32_t m = 128;
    uint32_t n = 128;
    uint32_t k = 128;

    uint32_t a_base = kABaseDefault;
    uint32_t b_base = 0;
    uint32_t c_base = 0;

    uint32_t a_bytes_per_row() const { return k; }
    uint32_t c_bytes_per_row() const {
        return n * static_cast<uint32_t>(sizeof(int32_t));
    }

    void recompute_bases() {
        const uint32_t a_bytes = m * k;
        const uint32_t b_bytes = k * n;
        auto align_up = [](uint32_t x, uint32_t align) {
            return (x + align - 1) & ~(align - 1);
        };
        b_base = align_up(a_base + a_bytes, 0x100);
        c_base = align_up(b_base + b_bytes, 0x100);
    }
};

struct Options {
    uint32_t num_warps = MAX_WARPS;
    uint32_t memory_latency = SimConfig{}.external_memory_latency_cycles;
    uint64_t max_cycles = 5000000;
    bool json_output = false;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path = "";
    // The copy engine's 128-B line buffers (the operand-tile fetcher's
    // residency budget: a buffer is held from its read's issue until its row
    // is written). 0 = leave the SimConfig default. The
    // DRAMSim3 request FIFO is re-sized to match, since its validated minimum
    // is (num_mshrs + copy_engine_max_inflight + write_buffer_depth) *
    // chunks_per_line.
    uint32_t copy_engine_inflight = 0;
    std::string trace_file_path = "";
    std::string kernel_elf = MATMUL_SHARED_CC_KERNEL_ELF;
    bool mt16 = false;  // --mt16: kernel built with MM_MT16 (16-row sub-tiles)
    // --wspec: kernel built with MM_WARP_SPEC (warp 0 steers the whole SM tile,
    // warps 1..7 drain the previous TMEM parity). The warps no longer form an
    // output grid, so the SM tile is the fixed 64x128 of spec 9.1 regardless of
    // the warp count -- but the role split needs exactly 1 steering + 7 fleet
    // warps, so num_warps must be 8 and the tile rule collapses to M % 64 == 0,
    // N % 128 == 0 (which is what the grid rule already yields at 8 warps).
    bool wspec = false;
    // --narrow: kernel built from matmul_narrow.c (the warp-specialized NARROW-M
    // shape: warp 0 steers a fixed 16x128 SM tile, warps 1..3 drain the previous
    // TMEM parity). The warps form no output grid, so the M rule is the relaxed
    // 16-row one --mt16 already expresses; the role split needs exactly
    // 1 steering + 3 fleet warps, so num_warps must be 4.
    bool narrow = false;
    Shape shape;
};

struct MatmulCase {
    std::vector<int8_t> a;
    std::vector<int8_t> b;
    std::vector<int32_t> reference;
};

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " [--num-warps=<1-" << MAX_WARPS << ">] [--memory-latency=<cycles>] [--max-cycles=<N>]\n"
              << "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<file.ini>]\n"
              << "         [--m=<rows>] [--n=<cols>] [--k=<reduction>] [--kernel-elf=<path>]\n"
              << "         [--mt16] [--wspec] [--narrow] [--copy-engine-inflight=<N>]\n";
    std::cerr << "Defaults: --num-warps=" << MAX_WARPS
              << " --memory-latency=" << SimConfig{}.external_memory_latency_cycles << " --max-cycles=5000000 --memory-backend=fixed\n";
    std::cerr << "Constraints: num_warps in {1,2,3,4,8}; M % (32*m_bands) == 0, "
                 "N % (32*n_blocks) == 0, K % " << kKStrip << " == 0\n"
              << "  (n_blocks = min(num_warps,4), m_bands = num_warps/n_blocks; "
                 "at 8 warps: M % 64, N % 128).\n"
              << "  --wspec (matmul_gemm.c kernel): num_warps == 8, fixed 64x128 SM tile "
                 "(M % 64 == 0, N % 128 == 0).\n"
              << "  --narrow (matmul_narrow.c kernel): num_warps == 4, fixed 16x128 SM tile "
                 "(M % 16 == 0, N % 128 == 0).\n";
}

uint32_t parse_u32(const std::string& value, const std::string& name) {
    try {
        return static_cast<uint32_t>(std::stoul(value, nullptr, 0));
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
}

uint64_t parse_u64(const std::string& value, const std::string& name) {
    try {
        return std::stoull(value, nullptr, 0);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
}

Options parse_options(int argc, char* argv[]) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        }
        if (arg.rfind("--num-warps=", 0) == 0) {
            options.num_warps = parse_u32(arg.substr(12), "num-warps");
            continue;
        }
        if (arg.rfind("--memory-latency=", 0) == 0) {
            options.memory_latency = parse_u32(arg.substr(17), "memory-latency");
            continue;
        }
        if (arg.rfind("--max-cycles=", 0) == 0) {
            options.max_cycles = parse_u64(arg.substr(13), "max-cycles");
            continue;
        }
        if (arg == "--json") {
            options.json_output = true;
            continue;
        }
        if (arg.rfind("--memory-backend=", 0) == 0) {
            options.memory_backend = arg.substr(17);
            continue;
        }
        if (arg.rfind("--copy-engine-inflight=", 0) == 0) {
            options.copy_engine_inflight =
                static_cast<uint32_t>(std::stoul(arg.substr(23), nullptr, 0));
            continue;
        }
        if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            options.dramsim3_config_path = arg.substr(23);
            continue;
        }
        if (arg.rfind("--trace-file=", 0) == 0) {
            options.trace_file_path = arg.substr(13);
            continue;
        }
        if (arg.rfind("--m=", 0) == 0) {
            options.shape.m = parse_u32(arg.substr(4), "m");
            continue;
        }
        if (arg.rfind("--n=", 0) == 0) {
            options.shape.n = parse_u32(arg.substr(4), "n");
            continue;
        }
        if (arg.rfind("--k=", 0) == 0) {
            options.shape.k = parse_u32(arg.substr(4), "k");
            continue;
        }
        if (arg.rfind("--kernel-elf=", 0) == 0) {
            options.kernel_elf = arg.substr(13);
            continue;
        }
        if (arg == "--mt16") {
            options.mt16 = true;
            continue;
        }
        if (arg == "--wspec") {
            options.wspec = true;
            continue;
        }
        if (arg == "--narrow") {
            options.narrow = true;
            continue;
        }
        throw std::invalid_argument("unknown argument: " + arg);
    }

    if (options.num_warps < 1 || options.num_warps > MAX_WARPS) {
        throw std::invalid_argument("--num-warps must be in [1, " +
                                    std::to_string(MAX_WARPS) + "]");
    }
    // The warp grid is n_blocks x m_bands with n_blocks = min(num_warps,4) and
    // m_bands = num_warps/n_blocks; num_warps must partition evenly into the
    // grid (num_warps % n_blocks == 0), i.e. one of {1,2,3,4,8}.
    const uint32_t n_blocks = n_blocks_for(options.num_warps);
    const uint32_t m_bands = m_bands_for(options.num_warps);
    if (options.num_warps % n_blocks != 0u) {
        throw std::invalid_argument(
            "--num-warps=" + std::to_string(options.num_warps) +
            " does not tile the warp grid; accepted values are {1, 2, 3, 4, 8}");
    }
    // SM tile M = 32*m_bands (16*m_bands for an MM_MT16 kernel build, whose
    // per-warp sub-tile is 16 rows; its hot staging paths need num_warps >= 4).
    // --narrow reuses the same relaxed 16-row M rule: its fixed 16x128 SM tile
    // is exactly what the grid rule yields at 4 warps with a 16-row sub-tile
    // (m_bands 1, n_blocks 4).
    const uint32_t sub_m = (options.mt16 || options.narrow) ? kSubTile / 2 : kSubTile;
    const uint32_t tile_m = sub_m * m_bands;
    const uint32_t tile_n = kSubTile * n_blocks;  // SM tile N = 32*n_blocks
    if (options.mt16 && options.num_warps < 4u) {
        throw std::invalid_argument("--mt16 requires --num-warps >= 4");
    }
    if ((options.wspec ? 1 : 0) + (options.mt16 ? 1 : 0) +
            (options.narrow ? 1 : 0) > 1) {
        throw std::invalid_argument(
            "--wspec, --mt16 and --narrow are mutually exclusive execution shapes");
    }
    // MM_WARP_SPEC needs exactly one steering warp plus a seven-warp epilog
    // fleet. Its SM tile is the fixed 64x128, which the grid rule below already
    // produces at 8 warps (m_bands 2, n_blocks 4), so this is the only extra
    // constraint the shape imposes.
    if (options.wspec && options.num_warps != 8u) {
        throw std::invalid_argument(
            "--wspec requires --num-warps=8 (1 steering warp + 7 epilog-fleet "
            "warps); the SM tile is a fixed 64x128");
    }
    if (options.narrow && options.num_warps != 4u) {
        throw std::invalid_argument(
            "--narrow requires --num-warps=4 (1 steering warp + 3 epilog-fleet "
            "warps); the SM tile is a fixed 16x128");
    }
    if (options.shape.m % tile_m != 0u) {
        throw std::invalid_argument(
            "--m must be a multiple of " + std::to_string(sub_m) + "*m_bands (= " +
            std::to_string(tile_m) +
            ") so the warp sub-tiles tile evenly across M");
    }
    if (options.shape.n % tile_n != 0u) {
        throw std::invalid_argument(
            "--n must be a multiple of 32*n_blocks (= " + std::to_string(tile_n) +
            ") so the 32-column warp sub-tiles tile evenly across N");
    }
    if (options.shape.k % kKStrip != 0u) {
        throw std::invalid_argument("--k must be a multiple of " +
                                    std::to_string(kKStrip));
    }
    // The fixed decoupled A+B staging layout must fit the scratchpad the launch
    // configures. It is warp-count-independent (fixed region offsets): the
    // two-parity map exactly fills the default 32 KB at 8 warps, and --narrow's
    // three-B-parity map exactly fills the 40 KB its launch requests.
    const uint32_t smem_bytes =
        options.narrow ? kSmemWordsNarrow * 4u : SimConfig{}.shared_mem_size_words * 4u;
    if ((options.narrow ? kSmemFootprintNarrowBytes : kSmemFootprintBytes) > smem_bytes) {
        throw std::invalid_argument(
            "staging footprint exceeds the shared scratchpad");
    }
    options.shape.recompute_bases();

    return options;
}

int8_t make_a_value(uint32_t row, uint32_t col) {
    const uint32_t value = (row * 17u + col * 5u + 3u) % 15u;
    return static_cast<int8_t>(static_cast<int32_t>(value) - 7);
}

int8_t make_b_value(uint32_t row, uint32_t col) {
    const uint32_t value = (row * 13u + col * 7u + 1u) % 15u;
    return static_cast<int8_t>(static_cast<int32_t>(value) - 7);
}

uint32_t pack_int8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3) {
    return static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
}

MatmulCase build_case(const Shape& shape) {
    MatmulCase test_case;
    test_case.a.resize(shape.m * shape.k);
    test_case.b.resize(shape.k * shape.n);
    test_case.reference.assign(shape.m * shape.n, 0);

    for (uint32_t row = 0; row < shape.m; ++row) {
        for (uint32_t col = 0; col < shape.k; ++col) {
            test_case.a[row * shape.k + col] = make_a_value(row, col);
        }
    }

    for (uint32_t row = 0; row < shape.k; ++row) {
        for (uint32_t col = 0; col < shape.n; ++col) {
            test_case.b[row * shape.n + col] = make_b_value(row, col);
        }
    }

    for (uint32_t row = 0; row < shape.m; ++row) {
        for (uint32_t col = 0; col < shape.n; ++col) {
            int32_t accum = 0;
            for (uint32_t k = 0; k < shape.k; ++k) {
                accum += static_cast<int32_t>(test_case.a[row * shape.k + k]) *
                         static_cast<int32_t>(test_case.b[k * shape.n + col]);
            }
            test_case.reference[row * shape.n + col] = accum;
        }
    }

    return test_case;
}

void load_a_matrix(const std::vector<int8_t>& a, const Shape& shape,
                   FlatMemory& memory) {
    for (uint32_t row = 0; row < shape.m; ++row) {
        for (uint32_t k = 0; k < shape.k; k += 4) {
            const uint32_t packed = pack_int8x4(
                a[row * shape.k + k + 0],
                a[row * shape.k + k + 1],
                a[row * shape.k + k + 2],
                a[row * shape.k + k + 3]);
            const uint32_t addr = shape.a_base + row * shape.a_bytes_per_row() + k;
            memory.write32(addr, packed);
        }
    }
}

// B is plain row-major INT8, identical in shape to load_a_matrix applied to a
// (K x N) matrix: the kernel's cooperative staging (mm_stage_b) reads arbitrary
// 16x16 sub-tiles directly out of a row-major source at runtime -- one copy-engine
// TILE descriptor per k-tile group -- so no host-side transposition or
// block-major packing is needed for the tensor-core kernel.
void load_b_matrix(const std::vector<int8_t>& b, const Shape& shape,
                   FlatMemory& memory) {
    for (uint32_t row = 0; row < shape.k; ++row) {
        for (uint32_t col = 0; col < shape.n; col += 4) {
            const uint32_t packed = pack_int8x4(
                b[row * shape.n + col + 0],
                b[row * shape.n + col + 1],
                b[row * shape.n + col + 2],
                b[row * shape.n + col + 3]);
            const uint32_t addr = shape.b_base + row * shape.n + col;
            memory.write32(addr, packed);
        }
    }
}

void clear_c_matrix(const Shape& shape, FlatMemory& memory) {
    for (uint32_t row = 0; row < shape.m; ++row) {
        for (uint32_t col = 0; col < shape.n; ++col) {
            const uint32_t addr = shape.c_base + row * shape.c_bytes_per_row() +
                                  col * sizeof(uint32_t);
            memory.write32(addr, 0);
        }
    }
}

bool all_warps_inactive(const FunctionalModel& model, uint32_t num_warps) {
    for (uint32_t warp = 0; warp < num_warps; ++warp) {
        if (model.is_warp_active(warp)) {
            return false;
        }
    }
    return true;
}

void dump_timeout_snapshot(const TimingModel& timing) {
    const auto& snapshot_opt = timing.current_cycle_snapshot();
    if (!snapshot_opt.has_value()) {
        return;
    }

    const auto& snapshot = *snapshot_opt;
    std::cerr << "Last cycle snapshot at cycle " << snapshot.cycle << ":\n";
    std::cerr << "  opcoll busy=" << snapshot.opcoll_busy
              << " alu busy=" << snapshot.alu_busy
              << " mul busy=" << snapshot.mul_busy
              << " div busy=" << snapshot.div_busy
              << " sfu busy=" << snapshot.sfu_busy
              << " ldst busy=" << snapshot.ldst_busy
              << " ldst fifo=" << snapshot.ldst_fifo_depth
              << " mshrs=" << snapshot.active_mshrs
              << " write buffer=" << snapshot.write_buffer_depth << "\n";

    for (uint32_t warp = 0; warp < snapshot.num_warps; ++warp) {
        const auto& warp_state = snapshot.warps[warp];
        if (!warp_state.active) {
            continue;
        }

        std::cerr << "  warp " << warp
                  << " state=" << to_string(warp_state.state)
                  << " rest=" << to_string(warp_state.rest_reason)
                  << " pc=0x" << std::hex << warp_state.pc << std::dec
                  << " rd=x" << static_cast<int>(warp_state.dest_reg) << "\n";
    }
}

bool verify_output(const FunctionalModel& model, const Shape& shape,
                   const std::vector<int32_t>& reference) {
    uint32_t mismatch_count = 0;

    for (uint32_t row = 0; row < shape.m; ++row) {
        for (uint32_t col = 0; col < shape.n; ++col) {
            const uint32_t addr = shape.c_base + row * shape.c_bytes_per_row() +
                                  col * sizeof(uint32_t);
            const int32_t observed = static_cast<int32_t>(model.memory().read32(addr));
            const int32_t expected = reference[row * shape.n + col];
            if (observed == expected) {
                continue;
            }

            if (mismatch_count < 8) {
                std::cerr << "Mismatch at row " << row
                          << ", col " << col
                          << ": expected " << expected
                          << ", observed " << observed << "\n";
            }
            ++mismatch_count;
        }
    }

    if (mismatch_count == 0) {
        return true;
    }

    std::cerr << "Total mismatches: " << mismatch_count << "\n";
    return false;
}

void print_summary(const Options& options, const TimingModel& timing, const Stats& stats) {
    const Shape& s = options.shape;
    const double macs = static_cast<double>(s.m) * s.n * s.k;
    const double cycles = static_cast<double>(timing.cycle_count());
    const double macs_per_cycle = macs / cycles;

    std::cout << "Matmul (tensor-core, shared-staged, C kernel_cc) verified\n";
    std::cout << "  dimensions: " << s.m << "x" << s.n << "x" << s.k << "\n";
    std::cout << "  resident warps: " << options.num_warps << "\n";
    std::cout << "  memory backend: " << options.memory_backend << "\n";
    std::cout << "  external memory latency: " << options.memory_latency << " cycles\n";
    std::cout << "  cycles: " << timing.cycle_count() << "\n";
    std::cout << "  issued instructions: " << stats.total_instructions_issued << "\n";
    std::cout << "  fetch skips: " << stats.fetch_skip_count
              << " (backpressure=" << stats.fetch_skip_backpressure
              << " all_full=" << stats.fetch_skip_all_full << ")\n";
    std::cout << "  scheduler idle: " << stats.scheduler_idle_cycles
              << " (frontend=" << stats.scheduler_frontend_stall_cycles
              << " backend=" << stats.scheduler_stall_backend_cycles << ")\n";
    std::cout << "  MACs/cycle: " << macs_per_cycle << "\n";
    std::cout << "  cache hits/misses: " << stats.cache_hits
              << "/" << stats.cache_misses << "\n";
    std::cout << "  total line requests: " << stats.total_line_requests << "\n";
    std::cout << "  external reads/writes: " << stats.external_memory_reads
              << "/" << stats.external_memory_writes << "\n";
    std::cout << "  shared loads/stores: " << stats.shared_mem_loads
              << "/" << stats.shared_mem_stores << "\n";
    std::cout << "  shared bank conflicts: " << stats.shared_mem_bank_conflicts << "\n";
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);

        SimConfig config;
        config.num_warps = options.num_warps;
        // The narrow shape's three-B-parity staging map is 40 KB (see
        // kSmemFootprintNarrowBytes); every other shape runs the default 32 KB.
        if (options.narrow) config.shared_mem_size_words = kSmemWordsNarrow;
        config.external_memory_latency_cycles = options.memory_latency;
        config.memory_backend = options.memory_backend;
        config.dramsim3_config_path = options.dramsim3_config_path;
        if (options.copy_engine_inflight != 0) {
            config.copy_engine_max_inflight = options.copy_engine_inflight;
            const uint32_t chunks_per_line =
                config.cache_line_size_bytes / config.dramsim3_bytes_per_burst;
            config.dramsim3_request_fifo_depth =
                (config.num_mshrs + config.copy_engine_max_inflight +
                 config.write_buffer_depth) * chunks_per_line;
        }
        config.kernel_args[0] = options.shape.a_base;
        config.kernel_args[1] = options.shape.b_base;
        config.kernel_args[2] = options.shape.c_base;
        config.kernel_args[3] = options.shape.m;
        config.kernel_args[4] = options.shape.n;
        config.kernel_args[5] = options.shape.k;
        config.validate();

        FunctionalModel model(config);
        config.start_pc = load_program(model, options.kernel_elf.c_str());

        const MatmulCase test_case = build_case(options.shape);
        load_a_matrix(test_case.a, options.shape, model.memory());
        load_b_matrix(test_case.b, options.shape, model.memory());
        clear_c_matrix(options.shape, model.memory());
        model.init_kernel(config);

        Stats stats;
        TimingTraceOptions trace_options{options.trace_file_path};
        // This bench builds its own TimingModel rather than going through
        // run_launch(), so it hooks the boundary captures itself.
        apply_tensor_boundary_capture(trace_options);
        apply_memory_boundary_capture(trace_options);
        apply_copy_boundary_capture(trace_options);
        TimingModel timing(config, model, stats, trace_options);
        timing.run(options.max_cycles);

        if (!all_warps_inactive(model, config.num_warps)) {
            std::cerr << "Kernel did not complete within " << options.max_cycles
                      << " cycles\n";
            dump_timeout_snapshot(timing);
            return 2;
        }

        if (model.is_panicked()) {
            std::cerr << "Kernel panicked at pc=0x" << std::hex << model.panic_pc()
                      << " cause=" << std::dec << model.panic_cause() << "\n";
            return 3;
        }

        // Tile staging is off the SIMT path entirely (copy-engine descriptors),
        // and under MM_SIMT_STAGE the cooperative staging loads legitimately
        // span multiple cache lines per warp-access -- each staged row segment
        // is a separate row-stride-S global address, not a single coalesced
        // line -- so this benchmark does not assert fully coalesced traffic.
        // Correctness is checked below.

        if (!verify_output(model, options.shape, test_case.reference)) {
            return 5;
        }

        if (options.json_output) {
            std::ostringstream ss;
            stats.report_json(ss, config.num_warps);
            std::string json = ss.str();
            auto pos = json.rfind('}');
            json.insert(pos, ",\n  \"benchmark\": \"matmul_shared_cc\""
                             ",\n  \"macs_per_cycle\": " +
                             ([&]{
                                 std::ostringstream v;
                                 v << std::setprecision(6)
                                   << (static_cast<double>(options.shape.m) *
                                       options.shape.n * options.shape.k)
                                      / static_cast<double>(timing.cycle_count());
                                 return v.str();
                             })());
            std::cout << json;
        } else {
            print_summary(options, timing, stats);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "matmul_shared_cc_bench error: " << e.what() << "\n";
        return 1;
    }
}
