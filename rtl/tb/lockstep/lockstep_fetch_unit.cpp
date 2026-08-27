// Random lockstep cosim for fetch_unit against the timing model's
// `gpu_sim::FetchStage` (ladder rung L3, rtl/CLAUDE.md).
//
// ONE process holds the Verilated `fetch_unit` AND a live `FetchStage`, drives
// both from the identical per-cycle stimulus, and compares every declared
// signal on every cycle: the fetch->decode register (valid, warp, PC and
// instruction word), every warp's next-fetch address, and every warp's
// residency bit, over a constrained-random drive of random buffer occupancy,
// backpressure storms, redirects (including onto the warp standing in the
// fetch register and onto the warp the scan is about to select), retirements,
// launches, and an image full of branches, JALs, JALRs and illegal words.
//
// THE TWO SIDES CLOSE THE FETCH LOOP DIFFERENTLY, and the comparison below is
// STRICT, so it reports that difference rather than absorbing it. The timing
// model reads the image combinationally and updates a warp's PC in the same
// tick it fetches; the RTL reads through a one-cycle image, guesses `pc + 4`
// for the next fetch of that warp, and corrects the guess one cycle after the
// word arrives — squashing the fetches issued off the stale value. There is no
// value on the RTL side that means the same thing as the model's `pc_` in the
// window between the guess and the correction, and no per-cycle allowance
// would make one; the difference is a property of the two designs, not of the
// harness. This file is therefore maintained to COMPILE and RUN against the
// unit's current ports, and its divergence report is the record of where the
// two descriptions part company.
//
// ---------------------------------------------------------------------------
// WHY THIS FILE DOES NOT USE `LockstepHarness`
//
// The generic harness in this directory owns a `stall` pin and freezes both
// sides on it. `fetch_unit` has no such pin, and its absence is deliberate and
// architectural (spec §4.2: "the frontend, which is not in the freeze domain,
// applies the flush on that first (non-repeat) cycle"). The
// per-cycle structure, the strict-equality discipline and the one-line
// first-divergence report below are the harness's; the freeze machinery is
// what does not apply. Everything else this directory shares is shared: the
// command line (`--seed` / `--iterations` / `--mutate`), the divergence line's
// shape, and the support library that reaches the sim's own model objects.
//
// ---------------------------------------------------------------------------
// THE COMPARATOR'S SELF-CHECK
//
// A lockstep that passes proves nothing until a broken run is shown to fail
// it. Two of the four shared perturbations apply here; the two freeze-keyed
// ones (`ref-shift`, `freeze-skew`) key on the global freeze `LockstepHarness`
// owns and this boundary has no stall wire, so they are refused rather than
// silently accepted as no-ops.
//
// ---------------------------------------------------------------------------
// WHAT IS COMPARED, AND WHERE
//
// 1. THE PER-WARP ADDRESS. The RTL's `nxt_q[w]` is the address warp w's next
//    fetch will drive, which is the role the model's `WarpState::pc_` plays.
//    They are compared raw, with no correction: any window in which the two
//    descriptions hold different values is exactly what this harness is for.
//
//    Comparison happens at the TOP of each cycle, on state both sides have
//    committed, before this cycle's transients are driven — so no same-cycle
//    input can influence what is being compared.
//
// 2. THE IMAGE'S EDGE. `InstructionMemory::read_relaxed()` returns 0 for a PC
//    past the end of the image; the RTL takes the low word-index bits and
//    therefore ALIASES back into it. Both answers are architecturally inert on
//    the speculative path and the difference is confined to the runaway-fetch
//    case detected at issue, which neither of these units has a port for. The
//    stimulus below keeps every PC inside the image so the corner is not
//    exercised HERE — it belongs to the L1 suite, which pins the RTL's aliasing
//    directly. The image's guard regions (see `build_image`) are what make the
//    constraint hold for fall-through as well as for taken control flow.
//
// RESIDENCY. §6.6 leaves the RTL all-inactive and a launch pulse starts it;
// `WarpState` has no launch face, so the model's `active_`/`pc_` are seeded
// inactive at t=0 and the same launch pulse is applied to both sides at the
// same rank — after `evaluate()`, so the launched warp is first eligible on
// the following cycle exactly as the RTL's edge-committed residency bit makes
// it.
#include "lockstep_support.h"

#include "fetch_tb_common.h"

#include "Vfetch_unit.h"
#include "Vfetch_unit___024root.h"
#include "verilated.h"

#include "gpu_sim/functional/memory.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/fetch_stage.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using fetch_tb::addi;
using fetch_tb::branch;
using fetch_tb::ebreak;
using fetch_tb::ecall;
using fetch_tb::jal;
using fetch_tb::jalr;
using fetch_tb::lui;

using rtl_lockstep::Divergence;
using rtl_lockstep::LockstepOptions;
using rtl_lockstep::Mutation;
using rtl_lockstep::mutation_name;
using rtl_lockstep::parse_lockstep_options;
using rtl_lockstep::report_divergence;

constexpr int kNumWarps = 8;
constexpr int kDepth = 3;          // fetch_unit's IB_DEPTH default (§4.2)
constexpr int kWords = 2048;       // fetch_unit's IMEM_WORDS default (§4.1)

// The window random control flow may live in and target, and the guard regions
// around it. See resolution 2 in the header: with immediates bounded by
// `kMaxImm` bytes, no PC reachable from the window leaves the image, and the
// guard words are unconditional jumps back into the window so fall-through
// cannot walk off the top either.
constexpr uint32_t kWinLoWord = 64;
constexpr uint32_t kWinHiWord = 1983;
constexpr uint32_t kWinLoPc = 4u * kWinLoWord;
constexpr uint32_t kWinHiPc = 4u * kWinHiWord;
constexpr int32_t kMaxImm = 252;

std::string hex(uint32_t v) {
    std::ostringstream os;
    os << "0x" << std::hex << v;
    return os.str();
}

class FrontEndLockstep {
public:
    // `busy_duty` is the backpressure density in eighths, so a sweep of seeds
    // covers everything from an almost-free front end (where back-to-back
    // same-warp fetch through the sequential guess dominates) to one that is stalled
    // most cycles (where the hold and its guard dominate).
    FrontEndLockstep(uint32_t seed, uint32_t busy_duty, Mutation mutation)
        : imem_(4u * kWords), rng_(seed), busy_duty_(busy_duty),
          mutation_(mutation) {
        build_image(seed);
        for (int w = 0; w < kNumWarps; w++) warps_.emplace_back(kDepth);
        fetch_ = std::make_unique<gpu_sim::FetchStage>(
            kNumWarps, warps_.data(), imem_, predictor_, stats_);
        reset();
    }

    // Runs `cycles` cycles and returns the FIRST divergence, or nullopt.
    std::optional<Divergence> run(uint64_t cycles) {
        for (uint64_t c = 0; c < cycles; c++) {
            dut_.eval();
            if (const auto d = compare()) return d;
            drive_and_step();
        }
        dut_.eval();
        return compare();
    }

    uint64_t comparisons() const { return comparisons_; }
    uint64_t fetches() const { return fetches_; }
    uint64_t holds() const { return holds_; }
    uint64_t redirects() const { return redirects_; }
    uint64_t doomed_words() const { return doomed_; }
    bool mutation_fired() const { return mutation_fired_; }

private:
    // ---- the image -----------------------------------------------------
    // A mix of every class the predecode discriminates, inside the window;
    // unconditional jumps back into the window outside it.
    void build_image(uint32_t seed) {
        image_.assign(kWords, addi(1, 1));
        std::mt19937 gen(seed ^ 0x5EEDu);
        for (uint32_t i = kWinLoWord; i <= kWinHiWord; i++) {
            const uint32_t pc = 4u * i;
            const uint32_t r = gen();
            const int32_t off = static_cast<int32_t>(r % (2u * kMaxImm + 1u)) - kMaxImm;
            switch (r % 10u) {
                case 0: case 1:
                    image_[i] = branch((r >> 8) % 8u, off & ~1);
                    break;
                case 2:
                    image_[i] = jal(off & ~1);
                    break;
                case 3:
                    image_[i] = jalr((r >> 8) % 8u, (r >> 16) % 32u);
                    break;
                case 4:
                    image_[i] = 0u;  // INVALID
                    break;
                case 5:
                    image_[i] = ((r >> 4) & 1u) ? ecall() : ebreak();
                    break;
                case 6:
                    image_[i] = lui((r >> 8) % 32u, (r >> 13) % 0x100000u);
                    break;
                default:
                    image_[i] = addi((r >> 8) % 32u, r % 4096u);
                    break;
            }
            (void)pc;
        }
        for (uint32_t i = 0; i < kWinLoWord; i++) {
            image_[i] = jal(static_cast<int32_t>(kWinLoPc) - static_cast<int32_t>(4u * i));
        }
        for (uint32_t i = kWinHiWord + 1; i < static_cast<uint32_t>(kWords); i++) {
            image_[i] = jal(static_cast<int32_t>(kWinLoPc) - static_cast<int32_t>(4u * i));
        }
        for (int i = 0; i < kWords; i++) imem_.write(static_cast<uint32_t>(i), image_[i]);
    }

    void reset() {
        fetch_tb::reset_fetch_unit(dut_);

        fetch_->reset();
        // §6.6's all-inactive power-up, mirrored onto the model, which has no
        // reset of its own for these two registers.
        for (int w = 0; w < kNumWarps; w++) {
            warps_[w].pc_.initialize(0);
            warps_[w].active_.initialize(false);
            warps_[w].instr_buffer.reset();
        }
        fetch_->set_deactivation_request(&deact_wire_);
        active_model_ = 0;
        cycle_ = 0;
        launch_pending_ = true;
        prev_out_valid_ = false;
        prev_predicted_taken_ = false;
        prev_predicted_next_ = 0;
    }

    // ---- one cycle -----------------------------------------------------
    void drive_and_step() {
        // ---- stimulus, generated once and given to both sides ----------
        fetch_tb::idle_fetch_pins(dut_);
        bool lch_valid = false;
        uint32_t lch_warps = 0;
        uint32_t lch_pc = 0;
        bool deact_valid = false;
        uint32_t deact_warp = 0;
        bool rdr_valid = false;
        uint32_t rdr_warp = 0;
        uint32_t rdr_target = 0;
        bool busy = false;
        uint32_t pend_warp = 0;
        std::array<uint32_t, kNumWarps> occ{};

        if (launch_pending_) {
            // The kernel launch (§6.2 step 4): every warp starts at START_PC.
            lch_valid = true;
            lch_warps = 0xFFu;
            lch_pc = aligned_window_pc();
            launch_pending_ = false;
        } else {
            for (int w = 0; w < kNumWarps; w++) {
                occ[w] = rng_() % (kDepth + 1);
            }
            busy = (rng_() % 8u) < busy_duty_;
            if (busy) pend_warp = rng_() % kNumWarps;
            if ((rng_() % 7u) == 0u) {
                rdr_valid = true;
                // Deliberately biased onto the warp standing in the fetch
                // register and onto the warp the scan would take next, which
                // is where §4.2 point 3's same-cycle apply is load-bearing.
                rdr_warp = (dut_.fd_valid_q && (rng_() % 3u) == 0u)
                               ? dut_.fd_warp_q
                               : rng_() % kNumWarps;
                rdr_target = aligned_window_pc();
            }
            if ((rng_() % 101u) == 0u) {
                const uint32_t w = rng_() % kNumWarps;
                if ((active_model_ >> w) & 1u) {
                    deact_valid = true;
                    deact_warp = w;
                }
            } else if ((rng_() % 89u) == 0u) {
                const uint32_t w = rng_() % kNumWarps;
                // §6.2 launches from idle. A relaunch on top of an in-flight
                // fetch is not a sequence the host interface can produce and
                // the spec does not define its outcome, so it is not driven.
                const bool in_register = dut_.fd_valid_q && dut_.fd_warp_q == w;
                if (!((active_model_ >> w) & 1u) && !in_register) {
                    lch_valid = true;
                    lch_warps = 1u << w;
                    lch_pc = aligned_window_pc();
                }
            }
        }

        // ---- drive the RTL ---------------------------------------------
        uint32_t occ_bits = 0;
        for (int w = 0; w < kNumWarps; w++) {
            occ_bits |= fetch_tb::occ_of(w, static_cast<int>(occ[w]), kDepth);
        }
        dut_.occ_q = occ_bits;
        dut_.busy_q = busy ? 1 : 0;
        dut_.pend_oh_q = busy ? static_cast<uint8_t>(1u << pend_warp) : 0;
        if (rdr_valid) fetch_tb::drive_redirect(dut_, static_cast<int>(rdr_warp), rdr_target);
        if (deact_valid) fetch_tb::drive_deact(dut_, static_cast<int>(deact_warp));
        dut_.lch_valid = lch_valid ? 1 : 0;
        dut_.lch_warps = static_cast<uint8_t>(lch_warps);
        dut_.lch_pc = lch_pc;

        // DUT_INPUT_DROP: one redirect is withheld from the DUT while the
        // model still receives it, which is what proves the DUT is being
        // driven rather than agreeing by construction. A redirect is the
        // input with the largest observable consequence, so the perturbation
        // cannot be absorbed.
        if (mutation_ == Mutation::DUT_INPUT_DROP && !mutation_fired_ &&
            rdr_valid) {
            fetch_tb::clear_redirect(dut_);
            mutation_fired_ = true;
        }

        // ---- drive the model with the identical vector -----------------
        for (int w = 0; w < kNumWarps; w++) {
            warps_[w].instr_buffer.flush();
            gpu_sim::BufferEntry e{};
            e.warp_id = static_cast<uint32_t>(w);
            for (uint32_t i = 0; i < occ[w]; i++) warps_[w].instr_buffer.push(e);
        }
        fetch_->set_decode_ready_override(!busy);
        fetch_->set_decode_pending_warp_override(
            busy ? std::optional<uint32_t>(pend_warp) : std::nullopt);
        fetch_->set_redirect_request_override(rdr_valid, rdr_warp, rdr_target);
        std::array<bool, gpu_sim::MAX_WARPS> deact_bits{};
        if (deact_valid) deact_bits[deact_warp] = true;
        deact_wire_.drive(deact_bits);

        // ---- census, taken from the driven state -----------------------
        dut_.eval();
        const bool doomed = dut_.fd_valid_q && !dut_.fd_live;
        if (dut_.im_ren && !dut_.skip_all_full) fetches_++;
        if (dut_.skip_backpressure) holds_++;
        if (rdr_valid) redirects_++;
        if (doomed) doomed_++;

        // ---- step the model one cycle ----------------------------------
        for (int w = 0; w < kNumWarps; w++) warps_[w].seed_next();
        fetch_->evaluate();
        // §6.2 step 4 and §6.5 land at THIS edge and are not visible to the
        // scan that just ran — the same rank the RTL's residency bits and PC
        // file writes have, and the same priority (launch beats the redirect
        // and the fetch update alike).
        if (lch_valid) {
            for (int w = 0; w < kNumWarps; w++) {
                if ((lch_warps >> w) & 1u) {
                    warps_[w].pc_.set_next(lch_pc);
                    warps_[w].active_.set_next(true);
                    active_model_ |= 1u << w;
                }
            }
        }
        if (deact_valid) {
            warps_[deact_warp].active_.set_next(false);
            active_model_ &= ~(1u << deact_warp);
        }
        fetch_->commit();
        for (int w = 0; w < kNumWarps; w++) warps_[w].commit();
        deact_wire_.reset();

        // ---- step the RTL one cycle ------------------------------------
        const bool ren = dut_.im_ren != 0;
        const uint32_t addr = dut_.im_raddr;
        fetch_tb::tick(dut_);
        if (ren) dut_.im_rdata_q = image_[addr];
        cycle_++;
    }

    uint32_t aligned_window_pc() {
        const uint32_t span = (kWinHiPc - kWinLoPc) / 4u;
        return kWinLoPc + 4u * (rng_() % (span + 1u));
    }

    // ---- the comparison ------------------------------------------------
    std::optional<Divergence> compare() {
        const std::optional<gpu_sim::FetchOutput>& out = fetch_->current_output();

        // REF_VALUE: one bit flipped in one REFERENCE expectation -- a value
        // error with correct timing. Applied to the model side, so a
        // comparator that is actually comparing must report it.
        if (mutation_ == Mutation::REF_VALUE && !mutation_fired_ &&
            out.has_value()) {
            ref_pc_xor_ = 4u;
            mutation_fired_ = true;
        }

        comparisons_++;
        if (out.has_value() != (dut_.fd_valid_q != 0)) {
            return diverge("fd_valid_q", out.has_value() ? "1" : "0",
                           dut_.fd_valid_q ? "1" : "0");
        }
        if (out.has_value()) {
            comparisons_++;
            if (out->warp_id != dut_.fd_warp_q) {
                return diverge("fd_warp_q", std::to_string(out->warp_id),
                               std::to_string(dut_.fd_warp_q));
            }
            comparisons_++;
            const uint32_t model_pc = out->pc ^ ref_pc_xor_;
            if (model_pc != dut_.fd_pc_q) {
                return diverge("fd_pc_q", hex(model_pc), hex(dut_.fd_pc_q));
            }
            comparisons_++;
            if (out->raw_instruction != dut_.im_rdata_q) {
                return diverge("im_rdata_q", hex(out->raw_instruction),
                               hex(dut_.im_rdata_q));
            }
            // The RTL's predecode stands one cycle behind the word it
            // describes (the arrival rank), so it is compared against the
            // model's prediction for the word that stood LAST cycle.
            if (prev_out_valid_) {
                comparisons_++;
                if (prev_predicted_taken_ != (dut_.arr_taken != 0)) {
                    return diverge("arr_taken",
                                   prev_predicted_taken_ ? "1" : "0",
                                   dut_.arr_taken ? "1" : "0");
                }
                comparisons_++;
                if (prev_predicted_next_ != dut_.arr_next_pc) {
                    return diverge("arr_next_pc", hex(prev_predicted_next_),
                                   hex(dut_.arr_next_pc));
                }
            }
        }

        for (int w = 0; w < kNumWarps; w++) {
            // The address this warp's next fetch will drive, which is the role
            // the model's `pc_` register plays.
            const uint32_t rtl_pc = dut_.rootp->fetch_unit__DOT__nxt_q[w];
            comparisons_++;
            if (warps_[w].pc_.current() != rtl_pc) {
                return diverge("pc[" + std::to_string(w) + "]",
                               hex(warps_[w].pc_.current()), hex(rtl_pc));
            }
            comparisons_++;
            const bool rtl_active = ((dut_.active_q >> w) & 1u) != 0u;
            if (warps_[w].active_.current() != rtl_active) {
                return diverge("active_q[" + std::to_string(w) + "]",
                               warps_[w].active_.current() ? "1" : "0",
                               rtl_active ? "1" : "0");
            }
        }

        // Carry this cycle's model verdict forward: the RTL's arrival rank
        // publishes its own one cycle behind the word it describes.
        prev_out_valid_ = out.has_value();
        if (prev_out_valid_) {
            prev_predicted_taken_ = out->prediction.predicted_taken;
            prev_predicted_next_ = out->prediction.predicted_taken
                                       ? out->prediction.predicted_target
                                       : out->pc + 4u;
        }
        return std::nullopt;
    }

    // There is no freeze on this boundary, so the real and logical cycle
    // counts are the same number.
    std::optional<Divergence> diverge(const std::string& signal,
                                      const std::string& expected,
                                      const std::string& got) {
        return Divergence{cycle_, cycle_, signal, expected, got};
    }

    Vfetch_unit dut_;
    std::vector<uint32_t> image_;
    gpu_sim::InstructionMemory imem_;
    gpu_sim::StaticDirectionalBranchPredictor predictor_;
    gpu_sim::Stats stats_;
    std::vector<gpu_sim::WarpState> warps_;
    std::unique_ptr<gpu_sim::FetchStage> fetch_;
    gpu_sim::Wire<std::array<bool, gpu_sim::MAX_WARPS>> deact_wire_;
    std::mt19937 rng_;
    uint32_t busy_duty_ = 4;

    Mutation mutation_ = Mutation::NONE;
    bool mutation_fired_ = false;
    uint32_t ref_pc_xor_ = 0;

    // The model's verdict on the word that stood in the fetch register last
    // cycle, which is what the RTL's arrival rank reports this cycle.
    bool prev_out_valid_ = false;
    bool prev_predicted_taken_ = false;
    uint32_t prev_predicted_next_ = 0;

    uint32_t active_model_ = 0;
    bool launch_pending_ = true;
    uint64_t cycle_ = 0;
    uint64_t comparisons_ = 0;
    uint64_t fetches_ = 0;
    uint64_t holds_ = 0;
    uint64_t redirects_ = 0;
    uint64_t doomed_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            argc, argv,
            "lockstep_fetch_unit: drives constrained-random legal stimulus -- "
            "buffer occupancy, backpressure storms, redirects, retirements and "
            "launches -- into rtl/core/fetch_unit.sv and into a live "
            "gpu_sim::FetchStage, comparing the fetch->decode register, every "
            "warp's program counter and every warp's residency bit on every "
            "cycle. --iterations is the number of seeds swept.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_fetch_unit: " << error.what() << "\n";
        return 2;
    }
    if (options.mutation != Mutation::NONE &&
        options.mutation != Mutation::DUT_INPUT_DROP &&
        options.mutation != Mutation::REF_VALUE) {
        std::cerr << "lockstep_fetch_unit: only --mutate=dut-input-drop and "
                     "--mutate=ref-value apply to this boundary; the "
                     "freeze-keyed arms have no stall pin here (see --help)\n";
        return 2;
    }

    // Tier-1 sizing: enough seeds that the redirect/backpressure/retirement
    // interleavings differ between them, and enough cycles per seed that every
    // warp is fetched, held, redirected and doomed many times over. The census
    // printed below is the anti-vacuity record -- a run that compared thousands
    // of cycles without ever holding or dooming a word would be agreeing about
    // nothing.
    const uint64_t iterations = options.iterations != 0 ? options.iterations : 8;
    constexpr uint64_t kCycles = 3000;

    uint64_t total_comparisons = 0;
    uint64_t total_fetches = 0;
    uint64_t total_holds = 0;
    uint64_t total_redirects = 0;
    uint64_t total_doomed = 0;
    bool mutation_fired = false;

    // The backpressure densities the sweep rotates through (see the harness
    // constructor for what each end of the range exercises).
    const uint32_t duties[4] = {0u, 2u, 4u, 7u};
    for (uint64_t seed = 1; seed <= iterations; seed++) {
        const uint32_t duty = duties[seed % 4u];
        FrontEndLockstep ls(options.seed +
                                static_cast<uint32_t>(seed) * 0x9E37u + 1u,
                            duty, options.mutation);
        const auto divergence = ls.run(kCycles);
        total_comparisons += ls.comparisons();
        total_fetches += ls.fetches();
        total_holds += ls.holds();
        total_redirects += ls.redirects();
        total_doomed += ls.doomed_words();
        mutation_fired = mutation_fired || ls.mutation_fired();
        if (divergence) {
            std::cout << "SEED " << seed << " busy_duty=" << duty << "/8\n";
            return report_divergence(*divergence);
        }
    }

    if (options.mutation != Mutation::NONE) {
        if (!mutation_fired) {
            std::cerr << "lockstep_fetch_unit: --mutate="
                      << mutation_name(options.mutation)
                      << " never found a cycle to perturb; the gate did not "
                         "run\n";
            return 2;
        }
        std::cerr << "lockstep_fetch_unit: the perturbation was not caught -- "
                     "the comparison passed a run it should have failed\n";
        return 2;
    }

    // The storm must actually have reached the states the equality is
    // interesting in.
    if (total_fetches == 0 || total_holds == 0 || total_redirects == 0 ||
        total_doomed == 0) {
        std::cerr << "lockstep_fetch_unit: the sweep never reached a fetch ("
                  << total_fetches << "), a backpressure hold (" << total_holds
                  << "), a redirect (" << total_redirects
                  << ") or a doomed word (" << total_doomed << ")\n";
        return 2;
    }

    std::cout << "LOCKSTEP fetch_unit PASS seed=0x" << std::hex << options.seed
              << std::dec << " iterations=" << iterations
              << " cycles=" << (iterations * kCycles)
              << " signal_comparisons=" << total_comparisons
              << " fetches=" << total_fetches << " holds=" << total_holds
              << " redirects=" << total_redirects
              << " doomed=" << total_doomed << "\n";
    return 0;
}
