// avalon_slave.h — the shared Avalon-MM slave model for the external-memory
// path's testbenches (spec §5.6.1, the Cyclone V f2h_sdram attach contract).
//
// Written FROM THE CONTRACT, never from observed DUT behavior: the units on
// this path have no sim counterpart at the bus face, so — as with an `rtl/prim/`
// wrapper's artifact-4 semantics — this model IS the reference. It is shared by
// `tb/mem_bus_wrapper/` (the wrapper alone) and `tb/lsu_mem_if/` (the composed
// `lsu_mem_cluster`) so both check against one statement of the protocol.
//
// TWO MODES, ONE PROTOCOL. The STORM mode (the seeded-random one below) is what
// a directed TB wants: waitrequest, inter-beat gaps and latency jitter, so the
// master's hold-under-stall obligations are actually exercised. The FIXED mode
// is what a LOCKSTEP or a REPLAY wants: a memory whose every transaction takes
// the same, known number of cycles, because those harnesses compare the composed
// transport's latency against a reference that has one latency constant
// (`FixedLatencyMemory`) or against a capture taken from it. Both modes speak the
// same §5.6.1 protocol and run the same monitor; they differ only in when the
// slave says yes.
//
// WHAT THE MODEL ENFORCES / PROVIDES:
//   - waitrequest: seeded-random per-cycle stall with configurable density
//     (0 = always ready). Independent of the master's outputs. FIXED mode never
//     asserts it.
//   - command acceptance: a command beat is taken on read/write && !waitrequest.
//   - in-order read returns: accepted read bursts deliver LINE_BEATS beats of
//     readdatavalid strictly in acceptance order, after a configurable latency,
//     with random gaps between beats. Beat data is a deterministic function of
//     (line address, beat, word) so whole-line reassembly is checkable without a
//     memory model.
//   - a per-cycle monitor for the two master-side obligations: read and write
//     are never asserted together, and every command output holds unchanged
//     across a cycle whose command waitrequest refused.
//
// The master DUT is a template parameter: every consumer names the Avalon port
// signals identically (`avl_*`), which is the only coupling.
#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace rtl_tb {

constexpr int kBeats = 4;      // lsu_pkg::LINE_BEATS
constexpr int kAvlWords = 8;   // lsu_pkg::AVL_DATA_W / 32
constexpr int kLineWords = 32; // lsu_pkg::LINE_W / 32
constexpr uint32_t kBeAll = 0xFFFFFFFFu;

// Structural pipe depth of the composed lsu_mem_cluster from a staged client
// request to its metadata-head visibility, EXCLUDING the BFM's fixed delay:
// admission, the read-ordering screen's WARM-UP cycle (its verdict is
// REGISTERED, so a fresh head is ineligible for exactly one cycle while its own
// verdict is computed), arbitration take, command acceptance, beats 1..3, the
// last beat's presentation, metadata push. The single source of truth for the
// lockstep/replay BFM calibration DELAY = (L+1) - kStructReadDepth; the
// lockstep's directed probe re-derives and asserts the value against the live
// DUT, so a depth change fails there rather than silently miscalibrating the
// replay.
//
// There is no write counterpart. Avalon-MM posts writes and the wrapper
// synthesizes no completion (§5.6.1), so a write has no head whose latency
// could be a constant; the write path's timing is a BANDWIDTH (one burst per
// LINE_BEATS + 1 cycles), measured by the lockstep's write probe.
constexpr uint64_t kStructReadDepth = 9;

// Deterministic beat data: word w of beat b of the line at addr.
inline uint32_t pattern_word(uint32_t addr, int beat, int word) {
    uint32_t x = addr ^ (static_cast<uint32_t>(beat) << 8)
                      ^ (static_cast<uint32_t>(word) << 16);
    x ^= x >> 13;
    x *= 0x9E3779B1u;
    x ^= x >> 16;
    return x;
}

// The whole 1024-bit line the model returns for a read of `addr`.
inline std::vector<uint32_t> expected_line(uint32_t addr) {
    std::vector<uint32_t> v(kLineWords);
    for (int b = 0; b < kBeats; b++) {
        for (int w = 0; w < kAvlWords; w++) {
            v[static_cast<size_t>(b * kAvlWords + w)] = pattern_word(addr, b, w);
        }
    }
    return v;
}

struct AcceptedBeat {
    bool is_read = false;
    uint32_t addr = 0;
    uint32_t burstcount = 0;
    uint32_t byteenable = 0;
    std::vector<uint32_t> wdata;  // kAvlWords words
};

struct ReadJob {
    uint32_t addr = 0;
    int latency = 0;         // STORM: cycles until beat 0 may fire
    uint64_t ready_cycle = 0;  // FIXED: earliest cycle beat 0 may fire
    int beat = 0;
};

// FIXED-mode selector. `delay` is the number of cycles from the cycle a command
// beat is ACCEPTED to the cycle the read's beat 0 is returned, so a lone read
// accepted at cycle c returns beats on c+delay .. c+delay+kBeats-1 with no gaps.
// It must be at least 1: acceptance is observed after the cycle's slave inputs
// have already been driven, so beat 0 cannot land on the acceptance cycle itself.
struct FixedLatencyMode {
    int delay = 1;
};

template <typename Dut>
class AvalonSlave {
public:
    // STORM mode.
    AvalonSlave(Dut& dut_in, uint32_t seed, int wait_pct_in, int gap_pct_in,
                int rd_latency_in)
        : dut(dut_in), rng(seed), wait_pct(wait_pct_in), gap_pct(gap_pct_in),
          rd_latency(rd_latency_in) {}

    // FIXED mode: no waitrequest, no inter-beat gaps, no latency jitter, and
    // back-to-back beats. Read returns stay in acceptance order, so a second
    // read accepted while the first is still returning starts its own beats on
    // the cycle after the first one's last — the port's return bandwidth is one
    // line per kBeats cycles, and that ceiling is a property of the bus, not of
    // this model.
    AvalonSlave(Dut& dut_in, FixedLatencyMode mode)
        : dut(dut_in), rng(0), wait_pct(0), gap_pct(0), rd_latency(mode.delay),
          fixed_(true) {
        if (mode.delay < 1) {
            error = "fixed-mode delay must be at least 1";
        }
    }

    Dut& dut;
    std::mt19937 rng;
    int wait_pct;    // waitrequest density, percent (STORM)
    int gap_pct;     // read-return inter-beat gap density, percent (STORM)
    int rd_latency;  // base beat-0 latency after acceptance (both modes)

    // Where a returned beat's words come from. The default is the
    // deterministic `pattern_word` generator above — a read-only image, which
    // is all a TB that never writes needs. A TB whose master WRITES the memory
    // it later reads (the composed L1, whose write-through must be visible to a
    // later fill) replaces this with a lookup into its own reference memory;
    // the signature is the generator's, so the default is a pure drop-in and no
    // consumer of the generator-backed form changes.
    std::function<uint32_t(uint32_t addr, int beat, int word)> word_source =
        pattern_word;

    std::deque<ReadJob> rd_jobs;
    std::vector<AcceptedBeat> accepted;
    std::string error;  // first monitor violation, empty while clean

    void quiesce_inputs() {
        dut.avl_waitrequest = 0;
        dut.avl_readdatavalid = 0;
        for (int w = 0; w < kAvlWords; w++) dut.avl_readdata[w] = 0;
    }

    bool pct(int p) { return static_cast<int>(rng() % 100u) < p; }

    // Pre-eval: this cycle's slave-driven inputs.
    void drive() {
        if (fixed_) {
            drive_fixed();
            return;
        }
        stalling_ = pct(wait_pct);
        dut.avl_waitrequest = stalling_ ? 1 : 0;

        returning_ = false;
        if (!rd_jobs.empty()) {
            ReadJob& job = rd_jobs.front();
            if (job.latency > 0) {
                job.latency--;
            } else if (!pct(gap_pct)) {
                returning_ = true;
                for (int w = 0; w < kAvlWords; w++) {
                    dut.avl_readdata[w] = word_source(job.addr, job.beat, w);
                }
            }
        }
        dut.avl_readdatavalid = returning_ ? 1 : 0;
    }

    // Post-eval, pre-edge: monitor the command face and record acceptances.
    void observe() {
        if (dut.avl_read && dut.avl_write) {
            fail("read and write asserted together");
        }
        const bool cmd_up = dut.avl_read || dut.avl_write;
        AcceptedBeat now;
        if (cmd_up) {
            now.is_read = dut.avl_read != 0;
            now.addr = dut.avl_address;
            now.burstcount = dut.avl_burstcount;
            now.byteenable = dut.avl_byteenable;
            now.wdata.resize(kAvlWords);
            for (int w = 0; w < kAvlWords; w++) now.wdata[w] = dut.avl_writedata[w];
        }
        if (prev_refused_) {
            if (!cmd_up) {
                fail("command dropped while waitrequest held");
            } else if (now.is_read != prev_cmd_.is_read || now.addr != prev_cmd_.addr
                       || now.burstcount != prev_cmd_.burstcount
                       || now.byteenable != prev_cmd_.byteenable
                       || now.wdata != prev_cmd_.wdata) {
                fail("command changed while waitrequest held");
            }
        }
        prev_refused_ = cmd_up && stalling_;
        if (prev_refused_) prev_cmd_ = now;

        if (cmd_up && !stalling_) {
            accepted.push_back(now);
            if (now.is_read) {
                ReadJob job;
                job.addr = now.addr;
                // The RNG is drawn only in STORM mode, keeping FIXED mode a
                // pure function of its delay parameter.
                job.latency = fixed_
                                  ? rd_latency
                                  : rd_latency + static_cast<int>(rng() % 4u);
                job.ready_cycle = cycle_ + static_cast<uint64_t>(rd_latency);
                rd_jobs.push_back(job);
            }
        }
    }

    // Post-edge: a delivered beat advances the oldest outstanding read, and the
    // cycle counter advances.
    void post_edge() {
        if (returning_) {
            ReadJob& job = rd_jobs.front();
            job.beat++;
            if (job.beat == kBeats) rd_jobs.pop_front();
        }
        cycle_++;
    }

private:
    // FIXED mode's pre-eval half. The head job's beats fire on consecutive
    // cycles from its ready cycle; a job that becomes the head after its own
    // ready cycle has passed starts immediately, which is what serializes two
    // reads accepted closer together than kBeats.
    void drive_fixed() {
        stalling_ = false;
        dut.avl_waitrequest = 0;

        returning_ = false;
        if (!rd_jobs.empty() && cycle_ >= rd_jobs.front().ready_cycle) {
            const ReadJob& job = rd_jobs.front();
            returning_ = true;
            for (int w = 0; w < kAvlWords; w++) {
                dut.avl_readdata[w] = word_source(job.addr, job.beat, w);
            }
        }
        dut.avl_readdatavalid = returning_ ? 1 : 0;
    }

    void fail(const char* msg) {
        if (error.empty()) error = msg;
    }

    bool fixed_ = false;
    uint64_t cycle_ = 0;
    bool stalling_ = false;
    bool returning_ = false;
    bool prev_refused_ = false;
    AcceptedBeat prev_cmd_;
};

}  // namespace rtl_tb
