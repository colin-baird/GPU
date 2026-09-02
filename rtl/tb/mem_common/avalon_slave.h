// avalon_slave.h — the shared Avalon-MM slave model for the external-memory
// path's testbenches (spec §5.6.1, the Cyclone V f2h_sdram attach contract).
//
// Written FROM THE CONTRACT, never from observed DUT behavior: the units on
// this path have no sim counterpart at the bus face, so — as with an `rtl/prim/`
// wrapper's artifact-4 semantics — this model IS the reference. It is shared by
// `tb/mem_bus_wrapper/` (the wrapper alone) and `tb/lsu_mem_if/` (the composed
// `lsu_mem_cluster`) so both check against one statement of the protocol.
//
// THREE MODES, ONE PROTOCOL. The STORM mode (the seeded-random one below) is what
// a directed TB wants: waitrequest, inter-beat gaps and latency jitter, so the
// master's hold-under-stall obligations are actually exercised. The FIXED mode
// is what a LOCKSTEP or a REPLAY wants: a memory whose every transaction takes
// the same, known number of cycles, because those harnesses compare the composed
// transport's latency against a reference that has one latency constant
// (`FixedLatencyMemory`) or against a capture taken from it. The DRAM mode is
// what a PERFORMANCE run wants: DRAMSim3 decides when each beat comes back, so
// the numbers carry bank conflicts, row locality and refresh instead of one
// latency constant. All three speak the same §5.6.1 protocol and run the same
// monitor; they differ only in when the slave says yes.
//
// DRAM MODE IS PERFORMANCE-ONLY, AND STRUCTURALLY SO. `kStructReadDepth` below
// exists to calibrate the lockstep/replay harnesses as DELAY = (L+1) -
// kStructReadDepth, which presumes a single latency constant L. DRAM mode has
// no such L — that is the entire point of it — so it cannot back a lockstep or
// a replay, and FIXED remains the correctness mode. A DRAM-mode run answers
// "what does this RTL do against real DDR3 timing", never "does this RTL match
// the reference".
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

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// DRAM mode compiles only where DRAMSim3 is linked. The macro is PUBLIC on
// `gpu_sim_lib`, so a TB that links the library gets the mode and one that
// does not still compiles this header unchanged.
#if defined(GPU_SIM_USE_DRAMSIM3)
#include <filesystem>
#include <system_error>
#include <utility>
#include "dramsim3.h"
#endif

namespace rtl_tb {

constexpr int kBeats = 4;      // lsu_pkg::LINE_BEATS
constexpr int kAvlWords = 8;   // lsu_pkg::AVL_DATA_W / 32
constexpr int kLineWords = 32; // lsu_pkg::LINE_W / 32
constexpr uint32_t kBeAll = 0xFFFFFFFFu;
// Bytes moved by one Avalon beat (lsu_pkg::AVL_DATA_W / 8). DRAM mode leans on
// this being exactly the DDR3 burst the simulator's backend uses as its chunk
// (`SimConfig::dramsim3_bytes_per_burst` = 32, BL8 x 32-bit): one beat is one
// DRAMSim3 transaction, with no re-chunking on either side.
constexpr uint32_t kBeatBytes = static_cast<uint32_t>(kAvlWords) * 4u;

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

// THE WHOLE-SM CALIBRATION — the rule for a FIXED-mode slave behind `sm_top`
// / `soc_top` (the runner's rtl / rtl_soc backends, the benches' `--rtl` launch
// runner, the harness defaults): the delay that makes the external memory
// cost a global load the SAME on the Verilated SM as on the timing model at
// `SimConfig::external_memory_latency_cycles = L`.
//
// It is NOT the lockstep rule above, and the difference is where the
// reference stops. The lockstep compares `lsu_mem_cluster` against the sim's
// `FixedLatencyMemory` object ALONE, at that cluster's client face, where the
// RTL is `kStructReadDepth` deeper than the object; the whole SM compares the
// composed load path against the sim's composed load path, where the sim's
// own cache-side model already charges two of those nine (the read screen's
// warm-up cycle and the transport-admission cycle,
// `sim/tests/test_memory_path_composed_timing.cpp`). Net at the SM: request
// path +3 (read-queue rank, registered screen verdict, wrapper command
// hand-off), return path +3 (beats 1..3 of the four-beat line, against the
// sim's one-cycle response) — the two transport divergences the verdict
// register accepts — so the round trip a MISS pays over a HIT is `delay + 20`
// cycles on the RTL against `L + 14` on the sim. Equal at delay = L - 6.
//
// MEASURED on the Verilated `sm_top` (a one-warp program: a cold `lw`, a
// dependent `add`, then a `lw` of the same line — issue = the instruction
// buffer's head pop, writeback = the arbiter's commit), at the sim's default
// L = 17:
//
//     issue -> writeback         sim    rtl @ delay 17   rtl @ delay 11
//     ALU op                       6          8                8
//     load HIT                    30         32               32
//     load MISS (cold)            61         69               63
//     MISS - HIT                  31         37               31
//
// At delay 11 the memory's share (MISS - HIT) is identical, and what remains
// is a uniform +2 on EVERY instruction — the front end's registered issue
// ranks (issue to dispatch is 3 cycles here, 1 in the sim) — which is a
// front-end divergence the memory delay must not be used to hide. The
// composed cluster's pinned equalities say the same thing at their own face:
// `tb/lsu_cluster/`'s cold-miss writeback at a delay of 8 stands at 56 against
// the sim's 50 at L = 8, hit 28 against 28.
//
// A delay below 1 is not representable (see `FixedLatencyMode`), so the
// smallest L this rule can honour is kSmFixedDelayOffset + 1.
constexpr uint64_t kSmFixedDelayOffset = 6;
constexpr int sm_fixed_delay_for_sim_latency(uint32_t latency) {
    const uint64_t l = latency;
    return static_cast<int>(l > kSmFixedDelayOffset ? l - kSmFixedDelayOffset : 1u);
}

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
    uint64_t seq = 0;        // DRAM: key of this job's per-beat ready record
    // DRAM: the whole line as it stood when the command was ACCEPTED. See
    // `snapshot_line` on why the payload cannot be sampled at presentation.
    // A plain array, not a vector: a job is constructed per accepted read, and
    // this sits on the busiest path the mode has.
    std::array<uint32_t, kLineWords> line{};
};

// FIXED-mode selector. `delay` is the number of cycles from the cycle a command
// beat is ACCEPTED to the cycle the read's beat 0 is returned, so a lone read
// accepted at cycle c returns beats on c+delay .. c+delay+kBeats-1 with no gaps.
// It must be at least 1: acceptance is observed after the cycle's slave inputs
// have already been driven, so beat 0 cannot land on the acceptance cycle itself.
struct FixedLatencyMode {
    int delay = 1;
};

#if defined(GPU_SIM_USE_DRAMSIM3)
// DRAM-mode selector. The slave stands up its own `dramsim3::MemorySystem` and
// lets it decide when every beat comes back; nothing about the returned DATA
// changes, because DRAMSim3 is a timing model and carries no bytes. `word_source`
// still supplies the payload, exactly as in the other two modes.
//
// `config_path` is DRAMSim3's device .ini — the DE-10 Nano part lives at
// `sim/configs/dram/DDR3_4Gb_x16_800.ini`, the same file the simulator's
// backend is pointed at, so the two backends model one device.
//
// The two clocks are the fabric clock the DUT is being evaluated at and the
// DRAM I/O clock, and their ratio is the only place the single-clock Verilator
// harness admits that the memory runs in another domain.
//
// `command_buffer_chunks` is the depth of the slave's own pre-DRAM command
// queue, in beats. It is a MODELING KNOB, not a contract point: the f2h MPFE
// has command buffering whose depth is not published, and this stands in for
// it. Too shallow throttles the master ahead of the DRAM; too deep hides the
// controller's backpressure behind a queue that never fills. It must hold at
// least one whole burst or a command could never be accepted.
struct DramLatencyMode {
    std::string config_path;
    std::string output_dir = "/tmp/dramsim3";
    double dram_clock_mhz = 400.0;    // DDR3-800 I/O
    double fabric_clock_mhz = 150.0;  // the closed Cyclone V target
    uint32_t command_buffer_chunks = 16;
};

// Selector for a consumer that picks the mode at RUN TIME rather than at
// compile time (the SM harness: one launch may want FIXED and the next DRAM).
// An empty `dram.config_path` means FIXED at `fixed`.
//
// It exists so the slave can be built IN PLACE as a member from one argument.
// An AvalonSlave must never be moved once its MemorySystem is bound — the
// DRAMSim3 read callback captures `this` — which is why the copy and move
// operations below are deleted rather than merely unused.
struct RuntimeMode {
    FixedLatencyMode fixed{};
    DramLatencyMode dram{};
};
#endif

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
        : dut(dut_in), rng(0), wait_pct(0), gap_pct(0), rd_latency(0) {
        init_fixed(mode);
    }

#if defined(GPU_SIM_USE_DRAMSIM3)
    // DRAM mode: no jitter parameters at all — every latency this slave shows
    // the master is DRAMSim3's answer for that address at that moment.
    AvalonSlave(Dut& dut_in, const DramLatencyMode& mode)
        : dut(dut_in), rng(0), wait_pct(0), gap_pct(0), rd_latency(0) {
        init_dram(mode);
    }

    // Run-time mode choice, built in place.
    AvalonSlave(Dut& dut_in, const RuntimeMode& mode)
        : dut(dut_in), rng(0), wait_pct(0), gap_pct(0), rd_latency(0) {
        if (mode.dram.config_path.empty()) {
            init_fixed(mode.fixed);
        } else {
            init_dram(mode.dram);
        }
    }
#endif

    // The DRAMSim3 callback binds `this`; a moved-from slave would leave it
    // dangling. Neither operation has a legitimate consumer, so both are gone.
    AvalonSlave(const AvalonSlave&) = delete;
    AvalonSlave& operator=(const AvalonSlave&) = delete;
    AvalonSlave(AvalonSlave&&) = delete;
    AvalonSlave& operator=(AvalonSlave&&) = delete;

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
#if defined(GPU_SIM_USE_DRAMSIM3)
        if (dram_) {
            drive_dram();
            return;
        }
#endif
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
            uint64_t seq = 0;
            if (now.is_read) {
                ReadJob job;
                job.addr = now.addr;
                // The RNG is drawn only in STORM mode, keeping FIXED mode a
                // pure function of its delay parameter.
                job.latency = fixed_
                                  ? rd_latency
                                  : rd_latency + static_cast<int>(rng() % 4u);
                job.ready_cycle = cycle_ + static_cast<uint64_t>(rd_latency);
                job.seq = next_seq_++;
                seq = job.seq;
                rd_jobs.push_back(job);
            }
#if defined(GPU_SIM_USE_DRAMSIM3)
            if (dram_) {
                if (now.is_read) snapshot_line(rd_jobs.back());
                enqueue_dram_chunks(now, seq);
            }
#endif
        }
    }

    // Post-edge: a delivered beat advances the oldest outstanding read, and the
    // cycle counter advances.
    void post_edge() {
        if (returning_) {
            ReadJob& job = rd_jobs.front();
            job.beat++;
            if (job.beat == kBeats) {
#if defined(GPU_SIM_USE_DRAMSIM3)
                if (dram_) beat_ready_.erase(job.seq);
#endif
                rd_jobs.pop_front();
            }
        }
#if defined(GPU_SIM_USE_DRAMSIM3)
        if (dram_) tick_dram();
#endif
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

    void init_fixed(const FixedLatencyMode& mode) {
        fixed_ = true;
        rd_latency = mode.delay;
        if (mode.delay < 1) {
            error = "fixed-mode delay must be at least 1";
        }
    }

#if defined(GPU_SIM_USE_DRAMSIM3)
    void init_dram(const DramLatencyMode& mode) {
        dram_ = true;
        cmd_buffer_chunks_ = mode.command_buffer_chunks;
        if (mode.config_path.empty()) {
            error = "dram-mode config_path must name a DRAMSim3 device .ini";
            return;
        }
        if (mode.fabric_clock_mhz <= 0.0 || mode.dram_clock_mhz <= 0.0) {
            error = "dram-mode clocks must both be positive";
            return;
        }
        if (cmd_buffer_chunks_ < static_cast<uint32_t>(kBeats)) {
            error = "dram-mode command_buffer_chunks must hold a whole burst";
            return;
        }
        ticks_per_fabric_ = mode.dram_clock_mhz / mode.fabric_clock_mhz;
        // DRAMSim3 warns to stdout when its output directory is missing, which
        // would contaminate a bench's --json document. Pre-create it; a failure
        // is swallowed exactly as the simulator's backend swallows it (DRAMSim3
        // then falls back to cwd and emits the warning).
        std::error_code ec;
        std::filesystem::create_directories(mode.output_dir, ec);
        mem_.reset(dramsim3::GetMemorySystem(
            mode.config_path, mode.output_dir,
            [this](uint64_t a) { on_read_complete(a); },
            [](uint64_t) {}));
    }

    // One Avalon beat, awaiting its turn at the DRAM controller.
    struct DramChunk {
        uint64_t addr = 0;
        bool is_write = false;
        uint64_t seq = 0;      // owning read job; unused for writes
        int beat = 0;
        uint64_t issue_cycle = 0;  // fabric->DRAM CDC: enqueue cycle + 1
    };

    static constexpr uint64_t kNever = ~static_cast<uint64_t>(0);

    // THE PAYLOAD IS SAMPLED AT ACCEPTANCE, NOT AT PRESENTATION.
    //
    // The f2h MPFE promises that "all transactions received on a single port
    // for overlapping addresses execute in order" (TRM ch. 11), and §5.4's
    // store->load guarantee is closed by that sentence plus the transport's
    // read-ordering screen — `mem_bus_wrapper`'s header says so in as many
    // words. RECEIVED is the operative word: a read accepted at cycle C must
    // observe every write accepted before C and none accepted after it.
    //
    // A consumer applies each accepted write beat into the backing store as it
    // is taken (that is what the `word_source` hook exists for), so reading the
    // store at BEAT-PRESENTATION time hands the master whatever a later store
    // has since done to those bytes — a torn line, and a violation of the very
    // ordering rule the design leans on. FIXED mode samples at presentation and
    // gets away with it because its window is one fixed latency; a DRAM-mode
    // read is outstanding for longer and for a VARIABLE time, which opens the
    // window wide enough to corrupt real workloads. Snapshotting the line at
    // acceptance is what actually implements the port's ordering rule.
    void snapshot_line(ReadJob& job) {
        for (int b = 0; b < kBeats; b++) {
            for (int w = 0; w < kAvlWords; w++) {
                job.line[static_cast<std::size_t>(b * kAvlWords + w)] =
                    word_source(job.addr, b, w);
            }
        }
    }

    // THE TWO COMMAND SHAPES ARE NOT SYMMETRIC, and conflating them is a 4x
    // write amplification.
    //
    // A READ is ONE accepted command beat that later draws LINE_BEATS
    // `readdatavalid` presentations, so one acceptance owes LINE_BEATS DRAM
    // reads. A WRITE BURST is LINE_BEATS accepted command beats — the address
    // held, one quarter of the line and its byte enables per beat — so each
    // acceptance owes exactly ONE DRAM write, at that beat's own offset.
    // `wr_burst_beat_` tracks the position exactly as the harness's own
    // `write_beat_` does when it applies the beats into the backing store.
    //
    // Writes are POSTED: Avalon synthesizes no completion (§5.6.1), so a write
    // chunk is issued for its bank and bus contention and then forgotten. Only
    // reads carry a per-beat ready record.
    void enqueue_dram_chunks(const AcceptedBeat& cmd, uint64_t seq) {
        DramChunk c;
        c.is_write = !cmd.is_read;
        c.seq = seq;
        c.issue_cycle = cycle_ + 1;
        if (!cmd.is_read) {
            c.beat = static_cast<int>(wr_burst_beat_);
            c.addr = static_cast<uint64_t>(cmd.addr) +
                     static_cast<uint64_t>(wr_burst_beat_) * kBeatBytes;
            wr_burst_beat_ =
                (wr_burst_beat_ + 1u) % static_cast<uint32_t>(kBeats);
            chunk_q_.push_back(c);
            return;
        }
        beat_ready_[seq].fill(kNever);
        for (int b = 0; b < kBeats; b++) {
            c.beat = b;
            c.addr = static_cast<uint64_t>(cmd.addr) +
                     static_cast<uint64_t>(b) * kBeatBytes;
            chunk_q_.push_back(c);
        }
    }

    // DRAM mode's pre-eval half.
    //
    // THE REORDER IS THE POINT. `mem_bus_wrapper` attributes a returning beat
    // by counting it against the head of an in-order pending-id queue and does
    // no tag matching at all, so Avalon's in-order-per-port guarantee is load
    // bearing in the RTL. DRAMSim3 completes across banks in whatever order it
    // pleases. Releasing strictly from the head of `rd_jobs`, beat by beat, is
    // what turns the second into the first — and it is not a cheat: the f2h
    // MPFE restores per-port order the same way (§5.6.1).
    void drive_dram() {
        // Backpressure is the DRAM controller's, propagated: the queue only
        // fails to drain because `WillAcceptTransaction` said no.
        stalling_ = chunk_q_.size() + static_cast<std::size_t>(kBeats) >
                    static_cast<std::size_t>(cmd_buffer_chunks_);
        dut.avl_waitrequest = stalling_ ? 1 : 0;

        returning_ = false;
        if (!rd_jobs.empty()) {
            const ReadJob& job = rd_jobs.front();
            const auto it = beat_ready_.find(job.seq);
            if (it != beat_ready_.end() &&
                it->second[static_cast<std::size_t>(job.beat)] <= cycle_) {
                returning_ = true;
                for (int w = 0; w < kAvlWords; w++) {
                    dut.avl_readdata[w] =
                        job.line[static_cast<std::size_t>(job.beat * kAvlWords + w)];
                }
            }
        }
        dut.avl_readdatavalid = returning_ ? 1 : 0;
    }

    // The DRAM-clock half, run once per fabric cycle. `phase_` accumulates the
    // clock ratio and the loop spends whole DRAM ticks out of it — the same
    // fractional-tick shape `DRAMSim3Memory::evaluate_dram()` uses, because it
    // is the same crossing.
    void tick_dram() {
        phase_ += ticks_per_fabric_;
        while (phase_ >= 1.0) {
            if (!chunk_q_.empty()) {
                const DramChunk& c = chunk_q_.front();
                if (c.issue_cycle <= cycle_ &&
                    mem_->WillAcceptTransaction(c.addr, c.is_write)) {
                    bool issue_to_dram = true;
                    if (!c.is_write) {
                        // Two outstanding reads may name one beat address (the
                        // L1 and the copy engine share this port). The waiter
                        // LIST merges them memory-side: one transaction, every
                        // waiter satisfied when it completes, which is what a
                        // real controller's read-merge queue does. The decision
                        // is made HERE and not at enqueue — a chunk whose twin
                        // has already completed must issue afresh, not wait on
                        // a callback that has been and gone.
                        auto& waiters = read_waiters_[c.addr];
                        issue_to_dram = waiters.empty();
                        waiters.emplace_back(c.seq, c.beat);
                    }
                    if (issue_to_dram) mem_->AddTransaction(c.addr, c.is_write);
                    chunk_q_.pop_front();
                }
            }
            mem_->ClockTick();
            phase_ -= 1.0;
        }
    }

    // DRAMSim3's read callback, fired from inside ClockTick(). The completion
    // becomes visible to the fabric-side drive half on the NEXT fabric cycle,
    // the DRAM->fabric leg of the crossing.
    void on_read_complete(uint64_t addr) {
        const auto it = read_waiters_.find(addr);
        if (it == read_waiters_.end()) return;
        for (const auto& w : it->second) {
            const auto j = beat_ready_.find(w.first);
            if (j != beat_ready_.end()) {
                j->second[static_cast<std::size_t>(w.second)] = cycle_ + 1;
            }
        }
        read_waiters_.erase(it);
    }
#endif

    void fail(const char* msg) {
        if (error.empty()) error = msg;
    }

    bool fixed_ = false;
    uint64_t next_seq_ = 1;
#if defined(GPU_SIM_USE_DRAMSIM3)
    bool dram_ = false;
    uint32_t cmd_buffer_chunks_ = 0;
    double ticks_per_fabric_ = 0.0;
    double phase_ = 0.0;
    uint32_t wr_burst_beat_ = 0;  // position within the current write burst
    std::unique_ptr<dramsim3::MemorySystem> mem_;
    std::deque<DramChunk> chunk_q_;
    // beat address -> the (job, beat) pairs waiting on it.
    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, int>>> read_waiters_;
    // job -> per-beat fabric cycle from which that beat may be returned.
    std::unordered_map<uint64_t, std::array<uint64_t, kBeats>> beat_ready_;
#endif
    uint64_t cycle_ = 0;
    bool stalling_ = false;
    bool returning_ = false;
    bool prev_refused_ = false;
    AcceptedBeat prev_cmd_;
};

}  // namespace rtl_tb
