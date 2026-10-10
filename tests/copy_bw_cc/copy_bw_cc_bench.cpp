// ============================================================================
// copy_bw_cc_bench.cpp — supply-side bandwidth probe for the copy engine (the
// operand tile fetcher).
//
// Runs kernel_cc/examples/copy_bw_kernel.c, which streams global memory into
// the scratchpad through the async copy engine and has NO consumer: no tensor
// array, no SIMT loads, no epilog. That is the point. In a matmul the systolic
// array paces the fetcher, so the bandwidth measured there is demand-limited
// and reveals little about memory; here the only constraints are the engine's
// line-buffer budget (--copy-engine-inflight, which bounds resident lines --
// a buffer is held until its row is written, spec sec 4.6.2) and the external
// memory model, which is what makes a concurrency-vs-bandwidth sweep
// meaningful.
//
// Reports achieved read bandwidth, mean external read latency, and the implied
// average line reads in flight (Little's law: reads/cycle x latency) so a
// DRAM-throughput limit can be told apart from a memory-level-parallelism one.
// ============================================================================
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace gpu_sim;

namespace {

struct Options {
    uint32_t descriptors = 512;
    uint32_t rows = 16;         // R: rows per descriptor
    uint32_t row_bytes = 128;   // L: bytes per row (TILE mode needs L % 16 == 0)
    uint32_t stride = 128;      // S: global row stride
    uint32_t store_words = 0;   // per-lane stores on warps 1.. (0 = none)
    uint32_t num_warps = 8;
    uint32_t copy_engine_inflight = 0;   // 0 = SimConfig default
    uint32_t num_mshrs = 0;              // 0 = SimConfig default
    uint64_t max_cycles = 50'000'000;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    double fpga_clock_mhz = 150.0;
    bool json_output = false;
};

// Global source base. Kept clear of the low pages so the stream never walks
// off the end of the modelled external memory at the default descriptor count.
constexpr uint32_t kGlobalSrcBase = 1u << 20;
constexpr uint32_t kSmemDstBase = 0;

Options parse_options(int argc, char* argv[]) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto val = [&](size_t n) { return arg.substr(n); };
        if (arg == "--help") {
            std::cerr
                << "Usage: " << argv[0]
                << " [--descriptors=N] [--rows=R] [--row-bytes=L] [--stride=S]\n"
                   "         (a row must fit the engine's line buffers: the cache lines it\n"
                   "          covers may not exceed --copy-engine-inflight, spec 2.7.2 --\n"
                   "          L <= 1924 at the 16-buffer default, and the sweep must raise the\n"
                   "          budget before it raises L)\n"
                   "         [--num-warps=N] [--copy-engine-inflight=N] [--num-mshrs=N]\n"
                   "                            (inflight must be a power of two)\n"
                   "         [--store-words=N]   (per-lane stores on warps 1.., 0 = none)\n"
                   "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<f.ini>]\n"
                   "         [--fpga-clock-mhz=<MHz>] [--max-cycles=N] [--json]\n";
            std::exit(0);
        } else if (arg.rfind("--descriptors=", 0) == 0) {
            o.descriptors = static_cast<uint32_t>(std::stoul(val(14)));
        } else if (arg.rfind("--rows=", 0) == 0) {
            o.rows = static_cast<uint32_t>(std::stoul(val(7)));
        } else if (arg.rfind("--row-bytes=", 0) == 0) {
            o.row_bytes = static_cast<uint32_t>(std::stoul(val(12)));
        } else if (arg.rfind("--stride=", 0) == 0) {
            o.stride = static_cast<uint32_t>(std::stoul(val(9)));
        } else if (arg.rfind("--store-words=", 0) == 0) {
            o.store_words = static_cast<uint32_t>(std::stoul(val(14)));
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            o.num_warps = static_cast<uint32_t>(std::stoul(val(12)));
        } else if (arg.rfind("--copy-engine-inflight=", 0) == 0) {
            o.copy_engine_inflight = static_cast<uint32_t>(std::stoul(val(23)));
        } else if (arg.rfind("--num-mshrs=", 0) == 0) {
            o.num_mshrs = static_cast<uint32_t>(std::stoul(val(12)));
        } else if (arg.rfind("--max-cycles=", 0) == 0) {
            o.max_cycles = std::stoull(val(13));
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            o.memory_backend = val(17);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            o.dramsim3_config_path = val(23);
        } else if (arg.rfind("--fpga-clock-mhz=", 0) == 0) {
            o.fpga_clock_mhz = std::stod(val(17));
        } else if (arg == "--json") {
            o.json_output = true;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    return o;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const Options o = parse_options(argc, argv);

        SimConfig config;
        config.num_warps = o.num_warps;
        config.memory_backend = o.memory_backend;
        config.dramsim3_config_path = o.dramsim3_config_path;
        config.fpga_clock_mhz = o.fpga_clock_mhz;
        if (o.num_mshrs != 0) config.num_mshrs = o.num_mshrs;
        if (o.copy_engine_inflight != 0) {
            config.copy_engine_max_inflight = o.copy_engine_inflight;
        }
        // The DRAMSim3 request FIFO's validated minimum scales with the three
        // clients' summed outstanding capacity, so it has to track the swept
        // inflight budget or validate() rejects the run.
        const uint32_t chunks_per_line =
            config.cache_line_size_bytes / config.dramsim3_bytes_per_burst;
        config.dramsim3_request_fifo_depth =
            (config.num_mshrs + config.copy_engine_max_inflight +
             config.write_buffer_depth) * chunks_per_line;
        config.kernel_args[0] = kGlobalSrcBase;
        config.kernel_args[1] = kSmemDstBase;
        config.kernel_args[2] = o.descriptors;
        // Pack {rows, row_bytes, TILE} exactly as GPU_CP_SHAPE_PACK does, so
        // the sixth argument slot is free for the store-traffic knob.
        constexpr uint32_t kModeTile = 1u;
        config.kernel_args[3] = (kModeTile << 28) | ((o.rows & 0xFFFu) << 16) |
                                (o.row_bytes & 0xFFFFu);
        config.kernel_args[4] = o.stride;
        config.kernel_args[5] = o.store_words;
        config.validate();

        // A ROW MUST FIT THE LINE-BUFFER FILE (spec 2.7.2). This bench is the
        // one place the shape and the budget are BOTH swept from the command
        // line, so an out-of-bound pair is a plausible typo rather than a
        // kernel bug -- and its symptom would otherwise be a PANIC_COPY_DESC
        // from a kernel that reads as correct. The check is the functional
        // model's own, over the worst row: the sweep uses a uniform stride, so
        // the row offset is periodic and probing the first period is exact.
        {
            const uint32_t line = config.cache_line_size_bytes;
            const uint32_t period = line / std::gcd(o.stride % line, line);
            uint32_t worst_lines = 0;
            for (uint32_t r = 0; r < std::min(o.rows, period); ++r) {
                worst_lines = std::max(
                    worst_lines,
                    isa::copy_row_lines(kGlobalSrcBase + r * o.stride,
                                        o.row_bytes, line));
            }
            if (worst_lines > config.copy_engine_max_inflight) {
                std::cerr << "copy_bw_cc_bench: --row-bytes=" << o.row_bytes
                          << " at --stride=" << o.stride << " spans "
                          << worst_lines << " cache lines in its worst row, "
                             "over the engine's --copy-engine-inflight="
                          << config.copy_engine_max_inflight
                          << " line buffers (spec 2.7.2). Raise the budget or "
                             "shorten the row.\n";
                return 1;
            }
        }

        FunctionalModel model(config);
        config.start_pc = load_program(model, COPY_BW_CC_KERNEL_ELF);
        model.init_kernel(config);

        Stats stats;
        TimingModel timing(config, model, stats);
        timing.run(o.max_cycles);
        const uint64_t cycles = timing.cycle_count();

        if (model.is_panicked()) {
            std::cerr << "copy_bw_cc_bench: kernel panicked\n";
            return 1;
        }
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            if (model.is_warp_active(w)) {
                std::cerr << "copy_bw_cc_bench: warp " << w
                          << " did not drain within " << o.max_cycles << " cycles\n";
                return 1;
            }
        }

        const double line_bytes = static_cast<double>(config.cache_line_size_bytes);
        const double read_bytes =
            static_cast<double>(stats.external_memory_reads) * line_bytes;
        const double bytes_per_cycle = read_bytes / static_cast<double>(cycles);
        const double gbps = bytes_per_cycle * o.fpga_clock_mhz * 1e6 / 1e9;
        const double mean_lat =
            stats.external_read_latency_count > 0
                ? static_cast<double>(stats.external_read_latency_total) /
                      static_cast<double>(stats.external_read_latency_count)
                : 0.0;
        const double in_flight =
            static_cast<double>(stats.external_memory_reads) /
            static_cast<double>(cycles) * mean_lat;
        // Bytes the descriptors asked for, before any line-granularity rounding.
        const double requested_bytes = static_cast<double>(o.descriptors) *
                                       static_cast<double>(o.rows) *
                                       static_cast<double>(o.row_bytes);

        if (o.json_output) {
            std::cout << "{\n"
                      << "  \"copy_engine_max_inflight\": "
                      << config.copy_engine_max_inflight << ",\n"
                      << "  \"num_mshrs\": " << config.num_mshrs << ",\n"
                      << "  \"cycles\": " << cycles << ",\n"
                      << "  \"external_memory_reads\": "
                      << stats.external_memory_reads << ",\n"
                      << "  \"external_memory_writes\": "
                      << stats.external_memory_writes << ",\n"
                      << "  \"store_words\": " << o.store_words << ",\n"
                      << "  \"copy_line_reads\": " << stats.copy_line_reads << ",\n"
                      << "  \"copy_descriptors_completed\": "
                      << stats.copy_descriptors_completed << ",\n"
                      << "  \"copy_engine_busy_cycles\": "
                      << stats.copy_engine_busy_cycles << ",\n"
                      << "  \"copy_mem_wait_cycles\": "
                      << stats.copy_mem_wait_cycles << ",\n"
                      << "  \"cpwait_stall_cycles\": " << stats.cpwait_stall_cycles
                      << ",\n"
                      << "  \"mean_read_latency\": " << mean_lat << ",\n"
                      << "  \"lines_in_flight\": " << in_flight << ",\n"
                      << "  \"read_bytes_per_cycle\": " << bytes_per_cycle << ",\n"
                      << "  \"read_gbps\": " << gbps << ",\n"
                      << "  \"requested_bytes\": " << requested_bytes << ",\n"
                      << "  \"copy_engine_busy_cycles\": "
                      << stats.copy_engine_busy_cycles << ",\n"
                      << "  \"copy_inflight_histogram\": [";
            for (size_t b = 0; b < Stats::kCopyInflightHistBins; ++b) {
                if (b > 0) std::cout << ", ";
                std::cout << stats.copy_inflight_histogram[b];
            }
            std::cout << "]\n"
                      << "}\n";
        } else {
            std::cout << "copy-engine bandwidth probe (no consumer)\n"
                      << "  backend: " << o.memory_backend
                      << "   fabric: " << o.fpga_clock_mhz << " MHz\n"
                      << "  copy_engine_max_inflight: "
                      << config.copy_engine_max_inflight
                      << "   num_mshrs: " << config.num_mshrs << "\n"
                      << "  descriptors: " << o.descriptors << " x (" << o.rows
                      << " rows x " << o.row_bytes << " B, stride " << o.stride
                      << ")\n"
                      << "  cycles: " << cycles << "\n"
                      << "  external line reads: " << stats.external_memory_reads
                      << "   copy engine line reads: " << stats.copy_line_reads
                      << "\n"
                      << "  requested bytes: " << std::fixed << std::setprecision(0)
                      << requested_bytes << "\n"
                      << "  mean read latency: " << std::setprecision(1) << mean_lat
                      << " cycles   lines in flight: " << std::setprecision(2)
                      << in_flight << "\n"
                      << "  external line writes: " << stats.external_memory_writes
                      << "\n"
                      << "  READ BANDWIDTH: " << std::setprecision(2)
                      << bytes_per_cycle << " B/cycle = " << gbps << " GB/s\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "copy_bw_cc_bench error: " << e.what() << "\n";
        return 2;
    }
}
