// ============================================================================
// gpt2_prefill_chain.h — the shared GPT-2 prefill launch-chain infrastructure,
// factored out of gpt2_prefill_cc_bench.cpp so BOTH the prefill bench and the
// decode bench (tests/gpt2_decode_cc/) drive the identical 13-stage
// transformer-block chain against one persistent FunctionalModel.
//
// What lives here (mode-agnostic): option parsing, file helpers, cycle-class
// accounting (Agg / Cls), the per-layer runtime-constant / buffer / ELF
// descriptors (LayerRT / BlockBufs / BlockDims / ChainElfs), the single-launch
// wrapper (do_launch), the 13-stage block chain (run_block), and the golden
// compare helper. What stays in each bench .cpp: real weight loading + gating,
// the synthetic-small config + C++ golden, and main().
//
// QKV HOOK: run_block takes an optional `after_qkv` callback invoked right after
// the qkv requant stage (stage 3), when the int8 qkv buffer holds Q|K|V for all
// T rows. The decode bench uses it to harvest K/V columns into the KV cache; the
// prefill bench passes nothing (default no-op), so its behavior is unchanged.
//
// Header-only, C++17. Names live in namespace gpt2_chain.
// ============================================================================
#ifndef GPT2_PREFILL_CHAIN_H
#define GPT2_PREFILL_CHAIN_H

#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"

#include "../../kernel_cc/include/gpu_slot.h"
#include "../common/elementwise_row_args.h"
#include "../common/launch_sequencer.h"
#include "../common/sim_overrides.h"
#include "../matmul_shared_cc/matmul_fused_params.h"
#include "attention_head_params.h"
#include "gpt2_attn_decomposed.h"
#include "gpt2_layout.h"
#include "requant_epilog_params.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpt2_chain {

using namespace gpu_sim;

// ---- exit codes ------------------------------------------------------------
constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitIncomplete = 2;
constexpr int kExitPanic = 3;
constexpr int kExitMismatch = 4;
constexpr int kExitSkip = 77;

constexpr double kFabricMHz = 150.0;  // DE-10 fabric clock default (tools/roofline_matmul.py);
                                      // --fpga-clock-mhz overrides it per run

// LN fixed-point layout (recipe-locked: n>=128, in_bits=16 -> p=16, Q=28).
constexpr uint32_t kLnP = 16;
constexpr uint32_t kLnQ = 28;
constexpr uint8_t kFidRsqrt = 3;
constexpr uint8_t kFidExp2Neg = 1;
constexpr uint8_t kFidRecipNorm = 11;
constexpr uint8_t kFidGelu = 5;

// ---- options ---------------------------------------------------------------
struct Options {
    bool real_mode = false;
    // Run the chain's matmul stages on the MM_SHADOW_EPILOG builds: the fused
    // writeback epilog of SM tile N executes while the array streams tile
    // N+1's already-enqueued TMMAs, out of the warp's second TMEM accumulator
    // parity. Results must be bit-identical to the default builds; only the
    // schedule differs.
    bool shadow_matmul = false;
    // Run the chain's matmul stages on the MM_WARP_SPEC builds: warp 0 steers
    // the whole 64x128 SM tile (all descriptors, all TMEMZ/TMMA, all waits)
    // while warps 1..7 run the fused writeback epilog of the PREVIOUS TMEM
    // parity inside the array's compute window. Results must be bit-identical
    // to the default builds; only the schedule and the TMEM map differ.
    // MM_WARP_SPEC is a fixed 1-steering + 7-fleet shape, so it is valid only
    // at num_warps == 8 (the caller SKIPs otherwise).
    bool wspec_matmul = false;
    // The DATA-PARALLEL MATMUL ORACLE flag. It reverts BOTH warp-specialized
    // slots to their data-parallel builds: the 64x128 chain matmuls back to the
    // data-parallel ELFs (the opt-out for real mode's shape-aware default, see
    // the resolve step at the end of parse_options) AND the narrow-M slot back
    // to the data-parallel MM_MT16 build. The two arms are bit-identical by
    // contract, so this flag only ever changes the schedule.
    bool no_wspec_matmul = false;
    // Force the DECOMPOSED prefill-attention arm at T == 64. The arm is
    // SHAPE-aware:
    // T == 64 keeps the fused single-launch `attention_head` (production, and
    // the strongest bit-exact oracle) and T > 64 takes the decomposed path, so
    // this flag exists only to run the A/B gate at the oracle's shape. It must
    // never change the T == 64 production cycle count when unset.
    bool decomposed_attn = false;
    uint32_t num_warps = MAX_WARPS;
    // SMs the chain runs on (spec §6.8). At N > 1 every launch runs on the
    // lockstep multi-SM machine (launch_sequencer.h): the kernels shard their
    // work over the SM-global warp grid by their sm_id strap, and the launch
    // boundary is the grid-wide barrier between stages.
    uint32_t num_sms = 1;
    // Put the read-only matmul weights in HBM slice 1, private to each SM
    // under hbm_f2's `local` slice map (GPT2_WEIGHT_SLICE_BASE, gpt2_layout.h),
    // instead of slice 0, the one pseudo-channel every SM shares. On by
    // default exactly where it changes anything -- a multi-SM chain on hbm_f2
    // -- and forced either way by --place-weights / --no-place-weights.
    bool place_weights = false;
    uint64_t max_cycles = 200'000'000;
    std::string memory_backend = "fixed";
    std::string dramsim3_config_path;
    // Fabric clock in MHz. Only the DRAMSim3 backend reads it — it sets the
    // DRAM:fabric tick ratio, so a lower fabric clock buys shorter memory
    // latency measured in fabric cycles and a larger per-cycle bandwidth
    // ceiling, at the cost of wall-clock time per cycle. Compute-side cycle
    // counts are clock-invariant.
    double fpga_clock_mhz = 150.0;
    std::string artifacts_dir;
    // Every memory-path knob the bench does not interpret itself (the
    // is_sim_override_arg() set: `--hbm-*`, `--mem-*`, the clock flags),
    // replayed through SimConfig::apply_cli_overrides by apply_sim_overrides()
    // with the parsed backend, so the hbm_f2 clock rule applies here exactly
    // as on the runner.
    std::vector<std::string> sim_overrides;
};

// Apply the pass-through knobs (and the parsed backend) onto a SimConfig the
// bench has otherwise filled in.
inline void apply_sim_overrides(SimConfig& config, const Options& opt) {
    gpu_sim::apply_sim_overrides(config, opt.memory_backend, opt.sim_overrides);
    config.num_sms = opt.num_sms;
    // A multi-SM chain's attention slot rounds live above the bench's own map
    // (GPT2_ATTN_SLOT_BASE, gpt2_layout.h).
    if (opt.num_sms > 1u && config.external_memory_size_bytes < GPT2_ATTN_SLOT_END) {
        config.external_memory_size_bytes = GPT2_ATTN_SLOT_END;
    }
}

inline Options parse_options(int argc, char* argv[], const char* default_artifacts_dir) {
    Options o;
    o.artifacts_dir = default_artifacts_dir;
    bool fpga_clock_named = false;
    int place_named = -1;   // -1 = the backend/SM-count default
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cerr << "Usage: " << argv[0]
                      << " [--real] [--num-warps=N] [--num-sms=N] [--max-cycles=N]\n"
                      << "         [--place-weights | --no-place-weights]\n"
                      << "         [--memory-backend=<fixed|dramsim3>] [--dramsim3-config-path=<file>]\n"
                      << "         [--artifacts-dir=<dir>] [--shadow-matmul] [--wspec-matmul] [--no-wspec-matmul]\n"
                      << "         [--decomposed-attn] [--fpga-clock-mhz=<MHz>]\n"
                      << "         [--memory-backend=hbm_f2 [--hbm-*=<v>] [--mem-*=<v>]\n"
                      << "          [--dram-clock-mhz=<MHz>] [--axi-clock-mhz=<MHz>]]\n"
                      << "  --no-wspec-matmul: the data-parallel matmul oracle — reverts every\n"
                      << "    warp-specialized matmul slot (the chain matmuls AND the narrow-M\n"
                      << "    lm_head/decode slot) to its bit-identical data-parallel build.\n";
            std::exit(0);
        } else if (arg == "--real") {
            o.real_mode = true;
        } else if (arg == "--decomposed-attn") {
            o.decomposed_attn = true;
        } else if (arg == "--shadow-matmul") {
            o.shadow_matmul = true;
        } else if (arg == "--wspec-matmul") {
            o.wspec_matmul = true;
        } else if (arg == "--no-wspec-matmul") {
            o.no_wspec_matmul = true;
        } else if (arg.rfind("--num-warps=", 0) == 0) {
            o.num_warps = static_cast<uint32_t>(std::stoul(arg.substr(12), nullptr, 0));
        } else if (arg.rfind("--num-sms=", 0) == 0) {
            o.num_sms = static_cast<uint32_t>(std::stoul(arg.substr(10), nullptr, 0));
        } else if (arg == "--place-weights") {
            place_named = 1;
        } else if (arg == "--no-place-weights") {
            place_named = 0;
        } else if (arg.rfind("--max-cycles=", 0) == 0) {
            o.max_cycles = std::stoull(arg.substr(13), nullptr, 0);
        } else if (arg.rfind("--memory-backend=", 0) == 0) {
            o.memory_backend = arg.substr(17);
        } else if (arg.rfind("--fpga-clock-mhz=", 0) == 0) {
            o.fpga_clock_mhz = std::stod(arg.substr(17));
            fpga_clock_named = true;
            o.sim_overrides.push_back(arg);
        } else if (arg.rfind("--dramsim3-config-path=", 0) == 0) {
            o.dramsim3_config_path = arg.substr(23);
        } else if (arg.rfind("--artifacts-dir=", 0) == 0) {
            o.artifacts_dir = arg.substr(16);
        } else if (is_sim_override_arg(arg)) {
            o.sim_overrides.push_back(arg);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    // The hbm_f2 clock rule, for the tokens/s line: the deployment SM clock
    // unless one was named.
    if (o.memory_backend == "hbm_f2" && !fpga_clock_named) o.fpga_clock_mhz = 250.0;
    // matmul_shared tiles the warp grid only at {1,2,3,4,8}.
    const bool ok = o.num_warps == 1 || o.num_warps == 2 || o.num_warps == 3 ||
                    o.num_warps == 4 || o.num_warps == 8;
    if (!ok) {
        throw std::invalid_argument(
            "--num-warps must be in {1,2,3,4,8} (matmul_shared warp-grid constraint)");
    }
    o.place_weights = place_named >= 0 ? place_named == 1
                                       : (o.num_sms > 1u && o.memory_backend == "hbm_f2");
    // The kernel ABI reserves stack blocks for 64 SM-global warps
    // (gpu_memory_map.h): 8 SMs x 8 warps.
    if (o.num_sms < 1u || o.num_sms > 8u) {
        throw std::invalid_argument("--num-sms must be in [1, 8]");
    }
    if (o.shadow_matmul && o.wspec_matmul) {
        throw std::invalid_argument(
            "--shadow-matmul and --wspec-matmul are mutually exclusive execution shapes");
    }
    // SHAPE-AWARE DEFAULT: real mode's M=64/K=768 projections measured
    // -13.7%/layer under the warp-specialized fused matmuls (real prefill
    // 48.115M -> 43.756M, bit-exact), so --real at 8 warps defaults to wspec;
    // the synthetic chain's K=128 shapes sit BELOW the measured window
    // boundary (+4.0%) and keep the data-parallel ELFs. --no-wspec-matmul
    // restores the data-parallel real-mode chain (the A/B arm); --wspec-matmul
    // still opts the synth chain in for its CI gate.
    if (o.real_mode && o.num_warps == 8u && !o.no_wspec_matmul &&
        !o.shadow_matmul) {
        o.wspec_matmul = true;
    }
    if (o.no_wspec_matmul) {
        o.wspec_matmul = false;
    }
    return o;
}

// ---- matmul execution-shape arm --------------------------------------------
// The chain's matmul ELFs come in three interchangeable (bit-identical by
// contract) execution shapes: the data-parallel default, the MM_SHADOW_EPILOG
// ablation arm (--shadow-matmul), and the MM_WARP_SPEC steering-warp/
// epilog-fleet arm (--wspec-matmul; the real-mode 8-warp default, see
// parse_options). The NARROW-M slot is its own axis on top of those: the
// warp-specialized 16x128 build by default, the data-parallel MM_MT16 build
// under --no-wspec-matmul. matmul_elfs() resolves Options to one consistent ELF
// set so every chain consumer (the prefill flagship AND the decode harness's prefill
// portion) runs the same best-available arm. Benches define the *_ELF macros
// via target_compile_definitions; the #ifndef fallbacks keep this header
// standalone-compilable.
#ifndef MATMUL_SHARED_ELF
#define MATMUL_SHARED_ELF "matmul_shared_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_PLAIN_ELF
#define MATMUL_FUSED_PLAIN_ELF "matmul_fused_plain_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_GELU_ELF
#define MATMUL_FUSED_GELU_ELF "matmul_fused_gelu_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_RESID_ELF
#define MATMUL_FUSED_RESID_ELF "matmul_fused_resid_cc_kernel.elf"
#endif
#ifndef MATMUL_MT16_ELF
#define MATMUL_MT16_ELF "matmul_shared_mt16_cc_kernel.elf"
#endif
#ifndef MATMUL_NARROW_ELF
#define MATMUL_NARROW_ELF "matmul_narrow_cc_kernel.elf"
#endif
// The fused-epilog builds of both narrow-M shapes (the decode step's
// projections; matmul_fused_params.h, arg3's M = the live row count).
#ifndef MATMUL_FUSED_PLAIN_MT16_ELF
#define MATMUL_FUSED_PLAIN_MT16_ELF "matmul_fused_plain_mt16_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_GELU_MT16_ELF
#define MATMUL_FUSED_GELU_MT16_ELF "matmul_fused_gelu_mt16_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_RESID_MT16_ELF
#define MATMUL_FUSED_RESID_MT16_ELF "matmul_fused_resid_mt16_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_PLAIN_NARROW_ELF
#define MATMUL_FUSED_PLAIN_NARROW_ELF "matmul_fused_plain_narrow_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_GELU_NARROW_ELF
#define MATMUL_FUSED_GELU_NARROW_ELF "matmul_fused_gelu_narrow_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_RESID_NARROW_ELF
#define MATMUL_FUSED_RESID_NARROW_ELF "matmul_fused_resid_narrow_cc_kernel.elf"
#endif

#ifndef MATMUL_SHARED_SHADOW_ELF
#define MATMUL_SHARED_SHADOW_ELF "matmul_shared_shadow_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_PLAIN_SHADOW_ELF
#define MATMUL_FUSED_PLAIN_SHADOW_ELF "matmul_fused_plain_shadow_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_GELU_SHADOW_ELF
#define MATMUL_FUSED_GELU_SHADOW_ELF "matmul_fused_gelu_shadow_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_RESID_SHADOW_ELF
#define MATMUL_FUSED_RESID_SHADOW_ELF "matmul_fused_resid_shadow_cc_kernel.elf"
#endif
#ifndef MATMUL_MT16_SHADOW_ELF
#define MATMUL_MT16_SHADOW_ELF "matmul_shared_mt16_shadow_cc_kernel.elf"
#endif
#ifndef MATMUL_SHARED_WSPEC_ELF
#define MATMUL_SHARED_WSPEC_ELF "matmul_shared_wspec_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_PLAIN_WSPEC_ELF
#define MATMUL_FUSED_PLAIN_WSPEC_ELF "matmul_fused_plain_wspec_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_GELU_WSPEC_ELF
#define MATMUL_FUSED_GELU_WSPEC_ELF "matmul_fused_gelu_wspec_cc_kernel.elf"
#endif
#ifndef MATMUL_FUSED_RESID_WSPEC_ELF
#define MATMUL_FUSED_RESID_WSPEC_ELF "matmul_fused_resid_wspec_cc_kernel.elf"
#endif

// The matmul ELFs the chain launches, default / MM_SHADOW_EPILOG /
// MM_WARP_SPEC. `narrow` is the NARROW-M slot (M padded to 16: the decode-step
// projections and the last-token lm_head), which its callers always launch on a
// 4-warp grid, and `narrow_fused_*` are that same shape's fused-epilog builds
// (empty where the arm has none); every other field is a 64-row SM-tile build
// launched on the caller's own warp grid.
struct MatmulElfs {
    const char* shared;
    const char* narrow;
    const char* fused_plain;
    const char* fused_gelu;
    const char* fused_resid;
    const char* narrow_fused_plain = "";
    const char* narrow_fused_gelu = "";
    const char* narrow_fused_resid = "";
};
inline MatmulElfs matmul_elfs(const Options& opt) {
    if (opt.shadow_matmul) {
        // The shadow ablation has no narrow-M counterpart — MM_SHADOW_EPILOG is
        // an axis of the data-parallel loop only — so this arm's narrow-M slot
        // is the MM_MT16 shadow build, which has no fused builds.
        return {MATMUL_SHARED_SHADOW_ELF, MATMUL_MT16_SHADOW_ELF,
                MATMUL_FUSED_PLAIN_SHADOW_ELF, MATMUL_FUSED_GELU_SHADOW_ELF,
                MATMUL_FUSED_RESID_SHADOW_ELF};
    }
    // NARROW-M SLOT. The warp-specialized 16x128 build (matmul_narrow.c: 1
    // steering + 3 fleet warps) is the default on every modelled-memory backend
    // (dramsim3 and hbm_f2 alike); it needs exactly 4
    // resident warps, which is what its callers launch it with whenever the
    // chain's own grid has at least 4 (below that the slot is unreachable —
    // the callers fall back to the 64-row build). The selection is
    // BACKEND-AWARE because the two builds' merits invert with memory
    // latency: the wspec form exists to keep the copy engine's descriptor
    // queue full across DRAM-latency-scale fetch times, and pays a per-round
    // array drain for it, so under the fixed-latency backend — where the
    // fetch is never the constraint — the data-parallel MM_MT16 build is the
    // faster one and stays the default there. --no-wspec-matmul selects the
    // bit-identical data-parallel oracle on every backend.
    const bool narrow_wspec =
        !opt.no_wspec_matmul && opt.num_warps >= 4u && opt.memory_backend != "fixed";
    const char* narrow = narrow_wspec ? MATMUL_NARROW_ELF : MATMUL_MT16_ELF;
    const char* nf_plain = narrow_wspec ? MATMUL_FUSED_PLAIN_NARROW_ELF : MATMUL_FUSED_PLAIN_MT16_ELF;
    const char* nf_gelu = narrow_wspec ? MATMUL_FUSED_GELU_NARROW_ELF : MATMUL_FUSED_GELU_MT16_ELF;
    const char* nf_resid = narrow_wspec ? MATMUL_FUSED_RESID_NARROW_ELF : MATMUL_FUSED_RESID_MT16_ELF;
    if (opt.wspec_matmul) {
        return {MATMUL_SHARED_WSPEC_ELF, narrow,
                MATMUL_FUSED_PLAIN_WSPEC_ELF, MATMUL_FUSED_GELU_WSPEC_ELF,
                MATMUL_FUSED_RESID_WSPEC_ELF, nf_plain, nf_gelu, nf_resid};
    }
    return {MATMUL_SHARED_ELF, narrow, MATMUL_FUSED_PLAIN_ELF,
            MATMUL_FUSED_GELU_ELF, MATMUL_FUSED_RESID_ELF, nf_plain, nf_gelu, nf_resid};
}

// MM_WARP_SPEC is 1 steering warp + 7 epilog-fleet warps: the role split, the
// 64x128 SM tile and the barrier-count invariant all assume exactly 8 resident
// warps. SKIP rather than mis-run at any other count.
inline bool wspec_warp_gate(const Options& opt) {
    if (!opt.wspec_matmul || opt.num_warps == 8u) return true;
    std::cout << "SKIP: --wspec-matmul requires --num-warps=8 (1 steering + 7 fleet); got "
              << opt.num_warps << "\n";
    return false;
}

// ---- file helpers ----------------------------------------------------------
inline uint64_t file_size_or_absent(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return f.is_open() ? static_cast<uint64_t>(f.tellg()) : 0;
}

inline std::vector<uint8_t> read_file(const std::string& path, size_t expect) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) throw std::runtime_error("cannot open " + path);
    const size_t bytes = static_cast<size_t>(f.tellg());
    if (bytes != expect) {
        throw std::runtime_error("size mismatch on " + path + ": got " +
                                 std::to_string(bytes) + " expected " + std::to_string(expect));
    }
    f.seekg(0);
    std::vector<uint8_t> buf(bytes);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    return buf;
}

// Transpose the artifact's row-major [out][in] int8 weight slice at byte offset
// `off` into a row-major [in][out] region at dst (matmul_shared reads B as plain
// row-major [K][N]). Generic weight-prep used by both the prefill and decode
// real drivers (the HPS-DMA weight-prep analog, not simulated fabric traffic).
inline void load_weight_transposed(const std::string& bin, uint32_t off, uint32_t out_f,
                                   uint32_t in_f, uint32_t dst, FlatMemory& mem) {
    std::ifstream f(bin, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("cannot open " + bin);
    std::vector<int8_t> src(static_cast<size_t>(out_f) * in_f);
    f.seekg(off);
    f.read(reinterpret_cast<char*>(src.data()), static_cast<std::streamsize>(src.size()));
    for (uint32_t o = 0; o < out_f; ++o) {
        const int8_t* r = &src[static_cast<size_t>(o) * in_f];
        for (uint32_t i = 0; i < in_f; ++i) {
            mem.write8(dst + i * out_f + o, static_cast<uint8_t>(r[i]));
        }
    }
}

// ---- cycle-class accounting ------------------------------------------------
enum class Cls { Matmul, Attention, Epilog, LN, Resid, NumClasses };
constexpr int kNumCls = static_cast<int>(Cls::NumClasses);
inline const char* cls_name(Cls c) {
    switch (c) {
        case Cls::Matmul: return "matmul";
        case Cls::Attention: return "attention";
        case Cls::Epilog: return "epilog";
        case Cls::LN: return "LN";
        case Cls::Resid: return "resid";
        default: return "?";
    }
}

struct Agg {
    uint64_t cycles = 0, issued = 0;
    uint64_t tensor_tile = 0, twait = 0, barriers = 0, divergent = 0;
    std::array<uint64_t, kNumCls> cls_cycles{};
    std::array<uint64_t, kNumCls> cls_div{};
    void add(const LaunchResult& lr, Cls c) {
        cycles += lr.cycles;
        issued += lr.stats.total_instructions_issued;
        tensor_tile += lr.stats.tensor_tile_cycles;
        twait += lr.stats.twait_stall_cycles;
        barriers += lr.stats.barrier_arrivals;
        divergent += lr.stats.divergent_branches;
        cls_cycles[static_cast<int>(c)] += lr.cycles;
        cls_div[static_cast<int>(c)] += lr.stats.divergent_branches;
    }
};

// Fold a completed stage/step Agg into a running total (cycles + per-class).
inline void fold(Agg& tot, const Agg& a) {
    tot.cycles += a.cycles;
    tot.issued += a.issued;
    tot.tensor_tile += a.tensor_tile;
    tot.twait += a.twait;
    tot.barriers += a.barriers;
    tot.divergent += a.divergent;
    for (int ci = 0; ci < kNumCls; ++ci) tot.cls_cycles[ci] += a.cls_cycles[ci];
}

// Per-class cycle table: absolute cycles and share of the aggregate.
inline void print_class_split(const Agg& a) {
    for (int ci = 0; ci < kNumCls; ++ci) {
        const double pct = a.cycles ? 100.0 * static_cast<double>(a.cls_cycles[ci]) /
                                          static_cast<double>(a.cycles)
                                    : 0.0;
        std::cout << "    " << std::left << std::setw(10) << cls_name(static_cast<Cls>(ci))
                  << std::right << std::setw(14) << a.cls_cycles[ci] << std::fixed
                  << std::setprecision(1) << std::setw(7) << pct << "%\n";
    }
}

// ---- packed-arg row counts for the elementwise stages -----------------------
// The three elementwise block kernels take their ROW COUNT at run time, so one
// ELF per width serves prefill (T rows), single-token decode (1) and batched
// decode (B). The pack helpers live in tests/common/elementwise_row_args.h
// (shared with the block bench); re-exported here so every chain consumer
// names them the same way.
using gpt2_rows::ln_arg4;
using gpt2_rows::ra_arg5;

// ---- shared per-layer chain descriptors ------------------------------------
// Absolute DRAM addresses + scalars for one layer, resolved from either the
// manifest (real) or host-generated constant buffers (synth).
struct LayerRT {
    uint32_t ln1_mln, ln1_bq, ln1_s, ln1_eps;
    uint32_t qkv_wt, qkv_bias, qkv_m, qkv_s;
    int32_t  score_m; uint32_t score_s, ctx_s, ctx_m;
    uint32_t proj_wt, proj_bias, proj_m, proj_s;
    int32_t  resid1_m16h, resid1_m16a; uint32_t resid1_s16;
    uint32_t ln2_mln, ln2_bq, ln2_s, ln2_eps;
    uint32_t fc1_wt, fc1_bias, fc1_m, fc1_s;
    uint32_t gelu_m, gelu_s;
    uint32_t fc2_wt, fc2_bias, fc2_m, fc2_s;
    int32_t  resid2_m16h, resid2_m16a; uint32_t resid2_s16;
};

struct BlockBufs {
    uint32_t resid_cur, resid1, post_ln, qkvC, qkv, qHead, kHead, vHead, ctxHead,
             ctx, projC, attn_out, fc1C, gelu, fc2C, mlp_out, attn_params, rq_params;
};

// One head slot of the multi-SM fused attention arm (attention_head_params.h
// arg5, a gpu_slot.h slot round): this head's Q, K, V and context rows and its
// params block, at the same offsets in every slot, 1 << kHeadSlotShift apart
// from GPT2_ATTN_SLOT_BASE. A round of up to num_sms heads is ONE launch.
constexpr uint32_t kHeadSlotQ = 0u * ATTN_T * ATTN_HD;
constexpr uint32_t kHeadSlotK = 1u * ATTN_T * ATTN_HD;
constexpr uint32_t kHeadSlotV = 2u * ATTN_T * ATTN_HD;
constexpr uint32_t kHeadSlotCtx = 3u * ATTN_T * ATTN_HD;
constexpr uint32_t kHeadSlotParams = 4u * ATTN_T * ATTN_HD;
constexpr uint32_t kHeadSlotShift = 15u;
static_assert(kHeadSlotParams + 64u <= (1u << kHeadSlotShift),
              "a fused-arm head slot overruns its stride");
static_assert(GPT2_ATTN_SLOT_BASE + 8u * (1u << kHeadSlotShift) <= GPT2_ATTN_SLOT_END,
              "eight fused-arm head slots must fit the attention slot region");
// One layer's shape. `T` is the REAL token-row count (the elementwise stages'
// runtime row count, the per-head slice count, the causal length); `t_pad_m` is
// that count padded up to the matmul_shared SM-tile M contract, which is what
// every matmul launch in the block uses as its M. They are equal at the flagship
// T = 64 (and at every 64-multiple), so the padded rows only exist for
// arbitrary-length prompts. Padded rows are computed but never consumed: the
// elementwise stages stop at T, so a padded row's content is whatever the
// previous stage left there — exact by construction, because no real row's
// value depends on any other row.
struct BlockDims { uint32_t C, QKV_N, FF, T, t_pad_m, n_head, hd; };
struct ChainElfs {
    std::string ln, attn, matmul, rq_plain, rq_gelu, resid;
    // FUSED-EPILOG matmul variants (MM_FUSE builds of matmul_shared;
    // matmul_fused_params.h). When mm_fplain is non-empty, run_block uses the
    // fused chain: qkv -> mm_fplain (matmul+requant, int8 out), proj/fc2 ->
    // mm_fresid (matmul+requant+resid_add16, int16 out; the int8 delta is not
    // materialized), fc1 -> mm_fgelu (matmul+GELU chain, int8 out) — deleting
    // the standalone epilog/resid launches and the int32-C round trips. The
    // classic fields above remain for the unfused chain (and gpt2_block_cc's
    // stage-granular gating).
    std::string mm_fplain, mm_fgelu, mm_fresid;
};

// Optional post-qkv-requant hook (see header comment). Invoked once per layer,
// right after the int8 qkv buffer (bufs.qkv) is fully written.
using QkvHook = std::function<void()>;

// The DECOMPOSED prefill-attention arm's descriptors (gpt2_attn_decomposed.h).
// run_block takes a POINTER to one: null selects the fused single-launch
// `attention_head` arm, which is what T == 64 production uses.
struct AttnDecomp {
    gpt2_attn::DecompDims dims;
    gpt2_attn::DecompBufs bufs;
    gpt2_attn::DecompElfs elfs;
};

// Shape-aware arm selection: the fused `attention_head` kernel is built for
// EXACTLY ATTN_T (64) rows — its [T][T] score matrix is SMEM-resident and its
// TMEM map is exactly full at that shape — so every other length must decompose,
// longer ones because the fused kernel cannot hold them and shorter ones because
// it cannot express them. At T == 64 the fused arm wins and the decomposed path
// is the A/B gate only (--decomposed-attn).
inline bool use_decomposed_attn(const Options& opt, uint32_t t_len) {
    return t_len != ATTN_T || opt.decomposed_attn;
}

// The attention arm as the chain will run it, for the benches' banners: the
// arm, and on a multi-SM chain whether heads go in head-slot rounds (the same
// rule run_block applies).
inline std::string attention_arm_label(bool decomposed, uint32_t num_sms, uint32_t n_head) {
    if (num_sms <= 1u) return decomposed ? "DECOMPOSED (4 launches/head)" : "fused (1 launch/head)";
    const std::string n = std::to_string(num_sms);
    if (!decomposed) return "fused, head-slot rounds (1 launch per round of up to " + n + " heads)";
    if (n_head >= num_sms) {
        return "DECOMPOSED, head-slot rounds (4 launches per round of up to " + n + " heads)";
    }
    return "DECOMPOSED (4 launches/head, each split over " + n + " SMs)";
}

// The decomposed arm's two extra kernels. Benches supply the paths via
// target_compile_definitions; the #ifndef fallbacks keep the header standalone.
#ifndef SOFTMAX_CAUSAL_ELF
#define SOFTMAX_CAUSAL_ELF "softmax_causal_cc_kernel.elf"
#endif
#ifndef ATTN_CTX_EPILOG_ELF
#define ATTN_CTX_EPILOG_ELF "attn_ctx_epilog_cc_kernel.elf"
#endif

// Build the DECOMPOSED prefill-attention arm's descriptors. `mm_s` is the S
// matmul's arm — whatever matmul_shared build the chain resolved, wspec
// included, since N = T_padN is 128-granular. The P.V matmul is pinned to the
// DATA-PARALLEL build because N = head_dim = 64 forces a 2-warp SM tile.
// Shared by the prefill flagship and the decode benches' prefill
// (gpt2_decode_prefill.h), which needs the identical arm at prompt lengths
// past 64.
inline AttnDecomp make_attn_decomp(uint32_t t_len, uint32_t t_pad_m, uint32_t t_pad_n,
                                   uint32_t hd, const gpt2_attn::DecompBufs& bufs,
                                   const std::string& mm_s) {
    AttnDecomp a;
    a.dims = {t_len, t_pad_m, t_pad_n, hd};
    a.bufs = bufs;
    a.elfs = {mm_s, MATMUL_SHARED_ELF, SOFTMAX_CAUSAL_ELF, ATTN_CTX_EPILOG_ELF};
    return a;
}

// The decomposed arm's S matmul inherits the caller's warp grid, so the grid's
// SM tile must divide (T_padM, T_padN). Report + SKIP rather than mis-run.
inline bool decomposed_gate(const Options& opt, const AttnDecomp& a) {
    if (gpt2_attn::decomposed_warp_gate(opt.num_warps, a.dims)) {
        return true;
    }
    std::cout << "SKIP: the decomposed attention arm needs a matmul_shared warp grid "
                 "whose SM tile divides (T_padM=" << a.dims.t_pad_m << ", T_padN="
              << a.dims.t_pad_n << "); got --num-warps=" << opt.num_warps << "\n";
    return false;
}

inline bool g_failed = false;

// ---- fused-epilog matmul host helpers (matmul_fused_params.h) -------------
// GPT2_NO_FUSE=1 forces every chain onto its classic unfused stages, for A/B
// measurement.
inline bool fuse_epilogs_enabled() { return std::getenv("GPT2_NO_FUSE") == nullptr; }
// The param block a fused build reads once per output tile, written at
// `params` (the chains reuse their requant param block; both layouts fit).
inline void write_mmf_params(FlatMemory& mem, uint32_t params, uint32_t y, uint32_t bias,
                             uint32_t m, uint32_t gm, uint32_t h, int32_t m16h,
                             int32_t m16a) {
    mem.write32(params + MMF_PARAM_Y, y);
    mem.write32(params + MMF_PARAM_BIAS, bias);
    mem.write32(params + MMF_PARAM_M, m);
    mem.write32(params + MMF_PARAM_GM, gm);
    mem.write32(params + MMF_PARAM_H, h);
    mem.write32(params + MMF_PARAM_M16H, static_cast<uint32_t>(m16h));
    mem.write32(params + MMF_PARAM_M16A, static_cast<uint32_t>(m16a));
}
// hi: shift must be in [33,63] (high-word specialization); lo: [1,31]
// (two-word funnel) — the matmul_fused_params.h per-mode contract.
inline uint32_t mmf_shift_hi(uint32_t s, const char* what) {
    if (s < MMF_SHIFT_HI_MIN || s > 63u) {
        throw std::runtime_error(std::string("fused-epilog shift ") + what +
                                 " violates the [33,63] contract");
    }
    return s;
}
inline uint32_t mmf_shift_lo(uint32_t s, const char* what) {
    if (s < 1u || s > MMF_SHIFT_LO_MAX) {
        throw std::runtime_error(std::string("fused-epilog shift ") + what +
                                 " violates the [1,31] contract");
    }
    return s;
}
// arg3 of a fused build: M | sA << 16 | sB << 24.
inline uint32_t mmf_pack(uint32_t m, uint32_t sa, uint32_t sb) {
    if (m > MMF_M_MASK || sa > MMF_SHIFT_MASK || sb > MMF_SHIFT_MASK) {
        throw std::runtime_error("mmf_pack: M/shift out of packed-arg range");
    }
    return m | (sa << MMF_SHIFT_A_LSB) | (sb << MMF_SHIFT_B_LSB);
}

// Run one launch, accumulate into agg (class c), return completed && !panicked.
inline bool do_launch(FunctionalModel& model, SimConfig& config, const std::string& elf,
                      const std::array<uint32_t, 6>& args, uint64_t max_cycles, Cls c,
                      Agg& agg, const char* stage) {
    const LaunchStep step{elf, args, max_cycles};
    const LaunchResult lr = run_launch(model, config, step);
    agg.add(lr, c);
    if (std::getenv("GPT2_STAGE_CYCLES") != nullptr) {
        // The tensor-side counters most useful for judging warp-specialization
        // work: tile = the array floor, twait = warp time parked on the
        // completion gate, fills = staging fills started and the bank-row
        // fetch cycles they cost, fifo_full = issue blocked by
        // orchestrator-FIFO occupancy.
        std::cerr << "    [stage] " << stage << ": " << lr.cycles << " cyc, "
                  << lr.stats.total_instructions_issued << " issued, tile "
                  << lr.stats.tensor_tile_cycles << ", mul_busy "
                  << lr.stats.mul_stats.busy_cycles << ", sfu_busy "
                  << lr.stats.sfu_stats.busy_cycles << ", twait "
                  << lr.stats.twait_stall_cycles << ", fills "
                  << lr.stats.tensor_stage_fills << "/"
                  << lr.stats.tensor_stage_fetch_cycles
                  << ", fifo_full " << lr.stats.tensor_fifo_full_stall_cycles
                  << ", peak " << lr.stats.tensor_outstanding_peak << "\n";
    }
    if (!lr.completed || lr.panicked) {
        std::cerr << "  stage '" << stage << "': kernel "
                  << (lr.panicked ? "panicked" : "did not complete") << "\n";
        g_failed = true;
        return false;
    }
    return true;
}

// The 13-stage block chain for ONE layer, writing the next residual into
// bufs.resid_cur. Returns per-layer cycles via `agg`. `after_qkv`, if set, is
// invoked right after the qkv requant stage (bufs.qkv holds int8 Q|K|V).
inline void run_block(FunctionalModel& model, SimConfig& config, const Options& opt,
                      const BlockDims& d, const BlockBufs& b, const ChainElfs& elf,
                      const LayerRT& L, Agg& agg, const QkvHook& after_qkv = {},
                      const AttnDecomp* dec = nullptr) {
    const uint32_t T = d.T, C = d.C, QKV_N = d.QKV_N, FF = d.FF;
    // Matmul M: the PADDED row count (see BlockDims). Elementwise stages keep T.
    const uint32_t MM_M = d.t_pad_m;
    if (MM_M < T) {
        throw std::invalid_argument("BlockDims.t_pad_m must be >= T");
    }
    auto& mem = model.memory();
    auto write_rq = [&](uint32_t bias, uint32_t m, uint32_t gm) {
        mem.write32(b.rq_params + RQ_PARAM_BIAS, bias);
        mem.write32(b.rq_params + RQ_PARAM_M, m);
        mem.write32(b.rq_params + RQ_PARAM_GELU_M, gm);
    };
    // Fused-epilog matmul plumbing (matmul_fused_params.h): the param block
    // reuses b.rq_params (both layouts fit kParam; a launch reads it once).
    const bool fused = !elf.mm_fplain.empty() && fuse_epilogs_enabled();
    // 1 ln1: resid_cur(i16) -> post_ln(i8)
    do_launch(model, config, elf.ln,
              {b.resid_cur, b.post_ln, L.ln1_mln, L.ln1_bq, ln_arg4(L.ln1_s, T), L.ln1_eps},
              opt.max_cycles, Cls::LN, agg, "ln1");
    if (fused) {
        // 2+3 fused qkv matmul+requant: post_ln . qkvW -> qkv(i8)
        write_mmf_params(mem, b.rq_params, b.qkv, L.qkv_bias, L.qkv_m, 0, 0, 0, 0);
        do_launch(model, config, elf.mm_fplain,
                  {b.post_ln, L.qkv_wt, b.rq_params, mmf_pack(MM_M, mmf_shift_hi(L.qkv_s, "qkv_s"), 0), QKV_N, C},
                  opt.max_cycles, Cls::Matmul, agg, "qkv matmul+requant");
    } else {
        // 2 qkv matmul: post_ln . qkvW -> qkvC(i32)
        do_launch(model, config, elf.matmul, {b.post_ln, L.qkv_wt, b.qkvC, MM_M, QKV_N, C},
                  opt.max_cycles, Cls::Matmul, agg, "qkv matmul");
        // 3 qkv requant -> qkv(i8)
        write_rq(L.qkv_bias, L.qkv_m, 0);
        do_launch(model, config, elf.rq_plain, {b.qkvC, b.qkv, b.rq_params, QKV_N, L.qkv_s, T},
                  opt.max_cycles, Cls::Epilog, agg, "qkv requant");
    }
    // qkv HOOK: bufs.qkv now holds int8 Q|K|V for all T rows (decode K/V harvest).
    if (after_qkv) after_qkv();
    // 4 attention x n_head: qkv -> ctx(i8). The host gathers each head's
    // Q/K/V columns out of the qkv rows and scatters its context back.
    auto gather_head = [&](uint32_t h, uint32_t q_dst, uint32_t k_dst, uint32_t v_dst) {
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t row = t * QKV_N;
            for (uint32_t di = 0; di < d.hd; ++di) {
                mem.write8(q_dst + t * d.hd + di, mem.read8(b.qkv + row + 0u * C + h * d.hd + di));
                mem.write8(k_dst + t * d.hd + di, mem.read8(b.qkv + row + 1u * C + h * d.hd + di));
                mem.write8(v_dst + t * d.hd + di, mem.read8(b.qkv + row + 2u * C + h * d.hd + di));
            }
        }
    };
    auto scatter_ctx = [&](uint32_t h, uint32_t ctx_src) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t di = 0; di < d.hd; ++di) {
                mem.write8(b.ctx + t * C + h * d.hd + di, mem.read8(ctx_src + t * d.hd + di));
            }
        }
    };
    auto write_attn_params = [&](uint32_t params, uint32_t h) {
        mem.write32(params + ATTN_PARAM_SCORE_M, static_cast<uint32_t>(L.score_m));
        mem.write32(params + ATTN_PARAM_SCORE_S, L.score_s);
        mem.write32(params + ATTN_PARAM_CX_S, L.ctx_s);
        mem.write32(params + ATTN_PARAM_CX_M_BASE, L.ctx_m + h * d.hd * 4u);
    };
    // HEAD-PARALLEL attention (multi-SM): rounds of up to num_sms heads, SM s
    // on head slot s of a gpu_slot.h slot round (GPT2_ATTN_SLOT_BASE). The
    // fused arm is one launch per round, the decomposed arm four. The fused
    // kernel cannot split a head, so it always runs in rounds. The decomposed
    // arm's kernels can (column tiles, rows), so with fewer heads than SMs --
    // where a round would idle SMs -- it keeps one head per launch, split over
    // the whole machine. GPT-2's 12 heads take rounds on any SM count up to 8.
    const uint32_t n_sms = config.num_sms;
    const bool head_rounds = n_sms > 1u && (dec == nullptr || d.n_head >= n_sms);
    for (uint32_t h0 = 0; head_rounds && h0 < d.n_head; h0 += n_sms) {
        const uint32_t active = std::min(n_sms, d.n_head - h0);
        if (dec != nullptr) {
            const gpt2_attn::SlotLayout sl = gpt2_attn::slot_layout(dec->dims);
            for (uint32_t s = 0; s < active; ++s) {
                const uint32_t slot = GPT2_ATTN_SLOT_BASE + (s << sl.shift);
                gather_head(h0 + s, slot + sl.q, b.kHead, b.vHead);
                gpt2_attn::stage_slot(mem, slot, sl, dec->dims, b.kHead, b.vHead,
                                      L.ctx_m + (h0 + s) * d.hd * 4u);
            }
            const gpt2_attn::DecompConsts k{L.score_m, L.score_s, 0u, L.ctx_s};
            std::vector<LaunchResult> lrs;
            const bool ok = gpt2_attn::run_round(model, config, opt.max_cycles, dec->dims,
                                                 dec->elfs, k, sl, GPT2_ATTN_SLOT_BASE, active,
                                                 &lrs);
            for (const LaunchResult& lr : lrs) agg.add(lr, Cls::Attention);
            if (!ok) {
                std::cerr << "  stage 'attention (decomposed round, "
                          << gpt2_attn::stage_name(static_cast<gpt2_attn::Stage>(lrs.size() - 1u))
                          << ")': kernel failed\n";
                g_failed = true;
                return;
            }
            for (uint32_t s = 0; s < active; ++s) {
                scatter_ctx(h0 + s, GPT2_ATTN_SLOT_BASE + (s << sl.shift) + sl.ctx);
            }
            continue;
        }
        for (uint32_t s = 0; s < active; ++s) {
            const uint32_t slot = GPT2_ATTN_SLOT_BASE + (s << kHeadSlotShift);
            gather_head(h0 + s, slot + kHeadSlotQ, slot + kHeadSlotK, slot + kHeadSlotV);
            write_attn_params(slot + kHeadSlotParams, h0 + s);
        }
        const uint32_t s0 = GPT2_ATTN_SLOT_BASE;
        if (!do_launch(model, config, elf.attn,
                       {s0 + kHeadSlotQ, s0 + kHeadSlotK, s0 + kHeadSlotV, s0 + kHeadSlotCtx,
                        s0 + kHeadSlotParams, GPU_SLOT_WORD(0u, kHeadSlotShift, active)},
                       opt.max_cycles, Cls::Attention, agg, "attention")) {
            return;
        }
        for (uint32_t s = 0; s < active; ++s) {
            scatter_ctx(h0 + s, s0 + (s << kHeadSlotShift) + kHeadSlotCtx);
        }
    }
    for (uint32_t h = 0; !head_rounds && h < d.n_head; ++h) {
        gather_head(h, b.qHead, b.kHead, b.vHead);
        if (dec != nullptr) {
            // DECOMPOSED arm: four launches (S / softmax / P.V / ctx epilog)
            // over DRAM-resident scores, all accounted to the attention class.
            const gpt2_attn::DecompConsts k{L.score_m, L.score_s,
                                            L.ctx_m + h * d.hd * 4u, L.ctx_s};
            std::vector<LaunchResult> lrs;
            const bool ok = gpt2_attn::run_head(model, config, opt.max_cycles, dec->dims,
                                                dec->bufs, dec->elfs, k, b.qHead, b.kHead,
                                                b.vHead, b.ctxHead, &lrs);
            for (const LaunchResult& lr : lrs) {
                agg.add(lr, Cls::Attention);
            }
            if (!ok) {
                std::cerr << "  stage 'attention (decomposed, "
                          << gpt2_attn::stage_name(
                                 static_cast<gpt2_attn::Stage>(lrs.size() - 1u))
                          << ")': kernel failed\n";
                g_failed = true;
                return;
            }
        } else {
            write_attn_params(b.attn_params, h);
            if (!do_launch(model, config, elf.attn,
                           {b.qHead, b.kHead, b.vHead, b.ctxHead, b.attn_params, 0},
                           opt.max_cycles, Cls::Attention, agg, "attention")) {
                return;
            }
        }
        scatter_ctx(h, b.ctxHead);
    }
    if (fused) {
        // 5+6+7 fused proj matmul+requant+resid1: ctx . projW (+resid_cur
        // carry) -> resid1(i16); the int8 delta is not materialized.
        write_mmf_params(mem, b.rq_params, b.resid1, L.proj_bias, L.proj_m, 0,
                  b.resid_cur, L.resid1_m16h, L.resid1_m16a);
        do_launch(model, config, elf.mm_fresid,
                  {b.ctx, L.proj_wt, b.rq_params, mmf_pack(MM_M, mmf_shift_hi(L.proj_s, "proj_s"), mmf_shift_lo(L.resid1_s16, "resid1_s16")), C, C},
                  opt.max_cycles, Cls::Matmul, agg, "proj matmul+requant+resid1");
    } else {
        // 5 proj matmul: ctx . projW -> projC(i32)
        do_launch(model, config, elf.matmul, {b.ctx, L.proj_wt, b.projC, MM_M, C, C},
                  opt.max_cycles, Cls::Matmul, agg, "proj matmul");
        // 6 proj requant -> attn_out(i8)
        write_rq(L.proj_bias, L.proj_m, 0);
        do_launch(model, config, elf.rq_plain, {b.projC, b.attn_out, b.rq_params, C, L.proj_s, T},
                  opt.max_cycles, Cls::Epilog, agg, "proj requant");
        // 7 resid add 1: resid_cur + attn_out -> resid1(i16)
        do_launch(model, config, elf.resid,
                  {b.resid_cur, b.attn_out, b.resid1,
                   static_cast<uint32_t>(L.resid1_m16h), static_cast<uint32_t>(L.resid1_m16a),
                   ra_arg5(L.resid1_s16, T)},
                  opt.max_cycles, Cls::Resid, agg, "resid1");
    }
    // 8 ln2: resid1 -> post_ln(i8)
    do_launch(model, config, elf.ln,
              {b.resid1, b.post_ln, L.ln2_mln, L.ln2_bq, ln_arg4(L.ln2_s, T), L.ln2_eps},
              opt.max_cycles, Cls::LN, agg, "ln2");
    if (fused) {
        // 9+10 fused fc1 matmul+GELU chain: post_ln . fc1W -> gelu(i8)
        write_mmf_params(mem, b.rq_params, b.gelu, L.fc1_bias, L.fc1_m, L.gelu_m, 0, 0, 0);
        do_launch(model, config, elf.mm_fgelu,
                  {b.post_ln, L.fc1_wt, b.rq_params, mmf_pack(MM_M, mmf_shift_lo(L.fc1_s, "fc1_s"), mmf_shift_hi(L.gelu_s, "gelu_s")), FF, C},
                  opt.max_cycles, Cls::Matmul, agg, "fc1 matmul+gelu");
        // 11+12+13 fused fc2 matmul+requant+resid2: gelu . fc2W (+resid1
        // carry) -> resid_cur(i16) [next layer input]
        write_mmf_params(mem, b.rq_params, b.resid_cur, L.fc2_bias, L.fc2_m, 0,
                  b.resid1, L.resid2_m16h, L.resid2_m16a);
        do_launch(model, config, elf.mm_fresid,
                  {b.gelu, L.fc2_wt, b.rq_params, mmf_pack(MM_M, mmf_shift_hi(L.fc2_s, "fc2_s"), mmf_shift_lo(L.resid2_s16, "resid2_s16")), C, FF},
                  opt.max_cycles, Cls::Matmul, agg, "fc2 matmul+requant+resid2");
        return;
    }
    // 9 fc1 matmul: post_ln . fc1W -> fc1C(i32)
    do_launch(model, config, elf.matmul, {b.post_ln, L.fc1_wt, b.fc1C, MM_M, FF, C},
              opt.max_cycles, Cls::Matmul, agg, "fc1 matmul");
    // 10 fc1 gelu -> gelu(i8)
    write_rq(L.fc1_bias, L.fc1_m, L.gelu_m);
    {
        const uint32_t shifts = L.fc1_s | (L.gelu_s << 16);
        do_launch(model, config, elf.rq_gelu, {b.fc1C, b.gelu, b.rq_params, FF, shifts, T},
                  opt.max_cycles, Cls::Epilog, agg, "fc1 gelu");
    }
    // 11 fc2 matmul: gelu . fc2W -> fc2C(i32)
    do_launch(model, config, elf.matmul, {b.gelu, L.fc2_wt, b.fc2C, MM_M, C, FF},
              opt.max_cycles, Cls::Matmul, agg, "fc2 matmul");
    // 12 fc2 requant -> mlp_out(i8)
    write_rq(L.fc2_bias, L.fc2_m, 0);
    do_launch(model, config, elf.rq_plain, {b.fc2C, b.mlp_out, b.rq_params, C, L.fc2_s, T},
              opt.max_cycles, Cls::Epilog, agg, "fc2 requant");
    // 13 resid add 2: resid1 + mlp_out -> resid_cur(i16) [next layer input]
    do_launch(model, config, elf.resid,
              {b.resid1, b.mlp_out, b.resid_cur,
               static_cast<uint32_t>(L.resid2_m16h), static_cast<uint32_t>(L.resid2_m16a),
               ra_arg5(L.resid2_s16, T)},
              opt.max_cycles, Cls::Resid, agg, "resid2");
}

template <typename T>
inline uint32_t compare_region(FunctionalModel& model, uint32_t base,
                               const std::vector<uint8_t>& golden, uint32_t count,
                               const char* name) {
    uint32_t mism = 0;
    const T* g = reinterpret_cast<const T*>(golden.data());
    for (uint32_t i = 0; i < count; ++i) {
        T got = sizeof(T) == 1 ? static_cast<T>(model.memory().read8(base + i))
                               : static_cast<T>(model.memory().read16(base + i * 2u));
        if (got != g[i]) {
            if (mism < 4) {
                std::cerr << "  " << name << " mismatch at " << i << ": golden "
                          << static_cast<int64_t>(g[i]) << " got " << static_cast<int64_t>(got) << "\n";
            }
            ++mism;
        }
    }
    return mism;
}

}  // namespace gpt2_chain

#endif  // GPT2_PREFILL_CHAIN_H
