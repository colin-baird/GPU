// axi3_slave.h — the shared AXI3 slave model for the F2 memory path's
// testbenches (spec §5.6.2: the avl_axi3_bridge contract; the deployment
// port it stands in for is one HBM pseudo-channel's AXI3 slave port,
// resources/aws_f2_target.md).
//
// Written FROM THE CONTRACT — the AXI3 ordering rules and the bridge's
// stated invariants A-I1..A-I7 — never from observed DUT behavior: the
// bridge has no sim counterpart, so (as with avalon_slave.h one seam up)
// this model IS the reference. It lives in the DUT's AXI clock domain; the
// consumer drives it with the same drive()/observe()/post_edge() cadence
// AvalonSlave uses, once per FAST-clock cycle.
//
// WHAT THE MODEL PROVIDES:
//   - ready jitter on AR/AW/W (seeded-random, configurable density) so the
//     master's valid-held obligations are actually exercised;
//   - in-order read return on the one ID: accepted ARs produce kBeats R
//     beats in acceptance order after a configurable latency, with random
//     inter-beat gaps and correct RLAST;
//   - write assembly tolerant of W-before-AW (legal under AXI: the two
//     channels are independent and cross separate CDC FIFOs in the DUT),
//     bytes applied into `mem` under WSTRB at burst completion;
//   - BRESP scheduling with a configurable delay, a manual `b_stall` park
//     (how a TB walks the RAW hold and the splitter-side admission gate to
//     their bounds), and one-shot SLVERR injection for the sticky-error
//     observable;
//   - PLUGGABLE BYTES. The model's own `mem` map backs it by default, but
//     every read and write inside it goes through a byte accessor pair
//     (`byte_reader` / `byte_writer`, the `avalon_slave.h` `word_source`
//     idiom at byte granularity), so a consumer whose memory image lives
//     elsewhere — a harness serving several ports from one shared store —
//     rebinds the pair instead of copying bytes around;
//   - READ DATA SNAPSHOT AT AR ACCEPTANCE. Under A-I1 a read of a line
//     reaches this port only after every prior same-line write completed,
//     so acceptance-time data is the architecturally correct value — and
//     the snapshot is itself an adversary: a bridge that leaks an AR past
//     an uncompleted write reads STALE bytes and fails the upstream data
//     compare, on top of the monitor below.
//
// WHAT THE MODEL ENFORCES (first violation latched into `error`):
//   - the A-I1 monitor: an AR whose byte range overlaps any write that is
//     accepted-but-not-yet-BRESP-handshaken is an ordering violation — the
//     checkable form of "AXI3 promises nothing between a read and a prior
//     write";
//   - the A-I2 monitor: the port's ID discipline, in one of TWO modes (below);
//   - the A-I3 monitor: AxSIZE == log2(beat bytes), AxBURST == INCR, and the
//     burst shape the port's mode allows;
//   - the AXI valid-held rule: a valid channel's payload is stable and
//     valid stays asserted until the handshake, on AR, AW and W;
//   - WLAST exactly on a burst's final beat.
//
// THE TWO PORT MODES (`Axi3Config::muxed_port`, default false = STRICT):
//
//   STRICT — the ordinary port, driven by exactly one `avl_axi3_bridge`.
//     A-I2 in its original form: ONE constant ID for the port's whole life,
//     any other ID is a violation. A-I3 in its original form: every burst is
//     one §5.6.1 line — AxLEN == kBeats-1 at a line-aligned address.
//
//   MUXED — the ONE port the host data window shares with SM 0 channel 0
//     through `hbm_port_mux`. Two masters drive it, each with its own
//     constant ID, and the mux hands the port over only at idle — so A-I2
//     becomes: the ID may change ONLY while nothing is outstanding in either
//     direction (no read job, no open or un-BRESP'd write). An ID change with
//     anything in flight is still a violation, which is exactly the property
//     the mux's grant rule is supposed to guarantee. A-I3 relaxes PER
//     MASTER, keyed on the ID: a burst carrying `line_id` (the bridge's
//     constant, all-zero) keeps the strict §5.6.1 line shape — sharing the
//     port must not relax the bridge's own contract — while any other ID
//     gets the AXI3 rules the host bridge's burst chopper obeys: 1..16
//     beats, beat-aligned, INCR, no 4 KB boundary crossing. The other 31
//     ports stay strict for every burst.
//
// EXTERNAL TIMING (`external`, default null = the model's own engine). A
// consumer whose timing comes from another model — the CL-core harness's
// HBM fabric mode, where the simulator's HBM fabric (`gpu_sim::HbmAxiFaces`)
// decides every port's readies and response ticks — points `external` at a
// per-port `Axi3ExternalTiming` it refreshes before each `drive()`. The model
// then takes WHEN from it and keeps everything else: the readies are the
// external ones, an R beat goes out exactly when `r_fire` says (and must be
// the beat the oldest accepted read owes next, index and RLAST alike), a
// BRESP exactly when `b_fire` says (oldest completed burst first); the
// latency, gap and jitter knobs and `b_stall` go unused. The bytes, the
// snapshot-at-AR read data and every monitor below are unchanged, and the
// external model's own consistency is checked too: a fire with nothing owed,
// a beat out of step with the read it belongs to, or a fired beat the master
// does not take (the external model assumes the bridge's constant
// RREADY / BREADY) latches `error` like any other violation.
//
// LIMITS (documented, deliberate): one outstanding-ID universe — the model
// asserts A-I2 rather than modeling per-ID reordering, because no ID
// plurality is ever IN FLIGHT at this seam, in either mode; R bursts are
// returned whole (AXI3 permits read-data interleaving across IDs, which a
// one-ID-at-a-time port cannot exhibit); write data interleaving (WID
// plurality) is likewise out.
#pragma once

#include "avalon_slave.h"  // rtl_tb::pattern_word, kBeats, kAvlWords, ...

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace rtl_tb {

struct Axi3Config {
    uint32_t seed = 1;
    int ready_pct = 0;    // per-cycle chance each of AR/AW/W ready is LOW
    int rd_latency = 4;   // fast cycles from AR acceptance to first R beat
    int rd_gap_pct = 0;   // inter-beat gap density on R
    int b_latency = 4;    // fast cycles from burst completion to BRESP
    // The port is shared by two masters through `hbm_port_mux` — see THE TWO
    // PORT MODES in the header. Leave it false for every ordinary port.
    bool muxed_port = false;
    // On a muxed port: the LINE master's constant ID (`avl_axi3_bridge`
    // drives all-zero). Its bursts keep the strict §5.6.1 line shape; only
    // the other master's get the relaxed AXI3 rules.
    uint32_t line_id = 0;
};

// One port's timing for one cycle under EXTERNAL TIMING (header): the
// readies to drive, and whether to present the next R beat (`r_beat` is its
// index within the burst, `r_last` its RLAST) and the next BRESP.
struct Axi3ExternalTiming {
    bool ar_ready = false;
    bool aw_ready = false;
    bool w_ready = false;
    bool r_fire = false;
    uint32_t r_beat = 0;
    bool r_last = false;
    bool b_fire = false;
};

// The scalar AXI3 face for a DUT whose AXI ports are (SM, channel) PLANES
// rather than scalars (the SocTopHarness AvlPortView pattern): each port
// gets an `Axi3Slave<Axi3PortView>` speaking to one of these, and the bench
// copies plane slices → views before the models observe and views → planes
// before the DUT evaluates. Field names are exactly the scalar port names
// the model binds.
struct Axi3PortView {
    uint8_t  axi_arvalid = 0;
    uint8_t  axi_arready = 0;
    uint64_t axi_araddr = 0;
    uint8_t  axi_arlen = 0;
    uint8_t  axi_arsize = 0;
    uint8_t  axi_arburst = 0;
    uint8_t  axi_arid = 0;
    uint8_t  axi_rvalid = 0;
    uint8_t  axi_rready = 0;
    uint32_t axi_rdata[kAvlWords] = {};
    uint8_t  axi_rresp = 0;
    uint8_t  axi_rlast = 0;
    uint8_t  axi_rid = 0;
    uint8_t  axi_awvalid = 0;
    uint8_t  axi_awready = 0;
    uint64_t axi_awaddr = 0;
    uint8_t  axi_awlen = 0;
    uint8_t  axi_awsize = 0;
    uint8_t  axi_awburst = 0;
    uint8_t  axi_awid = 0;
    uint8_t  axi_wvalid = 0;
    uint8_t  axi_wready = 0;
    uint32_t axi_wdata[kAvlWords] = {};
    uint32_t axi_wstrb = 0;
    uint8_t  axi_wlast = 0;
    uint8_t  axi_wid = 0;
    uint8_t  axi_bvalid = 0;
    uint8_t  axi_bready = 0;
    uint8_t  axi_bresp = 0;
    uint8_t  axi_bid = 0;
};

// One accepted write burst, exposed for TB censuses. The burst is 1..16 beats
// on a muxed port and always kBeats on a strict one, so the payload is sized
// at capture rather than fixed.
struct AcceptedWrite {
    uint64_t addr = 0;
    std::vector<uint32_t> data;   // beats * kAvlWords words
    std::vector<uint32_t> strb;   // one strobe word per beat
};

template <typename Dut>
class Axi3Slave {
public:
    Axi3Slave(Dut& dut_in, const Axi3Config& cfg_in)
        : dut(dut_in), cfg(cfg_in), rng(cfg_in.seed), mem(own_mem_) {}

    // A soc-level bench passes ONE shared map to every port — spec §6.8's
    // shared global address space, made concrete exactly as the soc
    // harness's one BackingStore behind every Avalon slave.
    Axi3Slave(Dut& dut_in, const Axi3Config& cfg_in,
              std::map<uint64_t, uint8_t>& shared_mem)
        : dut(dut_in), cfg(cfg_in), rng(cfg_in.seed), mem(shared_mem) {}

    Axi3Slave(const Axi3Slave&) = delete;
    Axi3Slave& operator=(const Axi3Slave&) = delete;

    Dut& dut;
    Axi3Config cfg;
    std::mt19937 rng;

    // The backing bytes behind this port: written by the master's bursts,
    // consulted by every read, both through the accessors below. Owned by
    // default, or bound to a bench-shared map by the second constructor.
    // Declared before `mem` so the reference binds to constructed storage.
    std::map<uint64_t, uint8_t> own_mem_;
    std::map<uint64_t, uint8_t>& mem;

    // Background pattern for bytes no write has touched (the avalon_slave
    // generator, truncated to its 32-bit signature — the local harness
    // addresses fit).
    std::function<uint32_t(uint64_t addr, int beat, int word)> word_source =
        [](uint64_t addr, int beat, int word) {
            return pattern_word(static_cast<uint32_t>(addr), beat, word);
        };

    // WHERE THE BYTES LIVE. Every read and every write inside the model goes
    // through these two, and the defaults are `mem` above — a written byte
    // over `word_source`'s background pattern on the read side, a plain map
    // store on the write side — so a consumer that leaves them alone gets the
    // model it always got. A consumer whose memory image lives OUTSIDE this
    // model rebinds both (a harness serving every port from one shared
    // `BackingStore`: the ports are independent models of one address space,
    // and the store is where they meet), and `mem` then goes unused. The
    // signature is byte-granular because that is the granularity the strobed
    // write path and the beat read path have in common; the word-shaped
    // `word_source` hook stays what it was, the background for bytes nothing
    // has written.
    std::function<uint8_t(uint64_t addr)> byte_reader =
        [this](uint64_t addr) -> uint8_t {
            const auto it = mem.find(addr);
            if (it != mem.end()) return it->second;
            // The background is a pure function of the BYTE address — its
            // containing line base, beat and word — so it reads the same
            // whatever burst shape reaches it.
            const uint64_t line_bytes =
                static_cast<uint64_t>(kBeats) * kBeatBytes;
            const uint64_t off = addr % line_bytes;
            const uint32_t pat =
                word_source(addr - off, static_cast<int>(off / kBeatBytes),
                            static_cast<int>((off % kBeatBytes) / 4u));
            return static_cast<uint8_t>(pat >> (8u * (addr % 4u)));
        };
    std::function<void(uint64_t addr, uint8_t value)> byte_writer =
        [this](uint64_t addr, uint8_t value) { mem[addr] = value; };

    // EXTERNAL TIMING (header): null runs the model's own engine.
    const Axi3ExternalTiming* external = nullptr;

    bool b_stall = false;            // park scheduled BRESPs (TB knob)
    bool inject_slverr_next_b = false;  // one-shot error response

    std::deque<AcceptedWrite> completed_writes;  // census, TB-drained
    uint64_t reads_accepted = 0;
    uint64_t bresps_sent = 0;
    std::string error;  // first monitor violation, empty while clean

    void quiesce_inputs() {
        dut.axi_arready = 0;
        dut.axi_awready = 0;
        dut.axi_wready = 0;
        dut.axi_rvalid = 0;
        dut.axi_rlast = 0;
        dut.axi_rresp = 0;
        dut.axi_rid = 0;
        for (int w = 0; w < kAvlWords; w++) dut.axi_rdata[w] = 0;
        dut.axi_bvalid = 0;
        dut.axi_bresp = 0;
        dut.axi_bid = 0;
    }

    bool pct(int p) { return static_cast<int>(rng() % 100u) < p; }

    // Pre-eval: this cycle's slave-driven inputs.
    void drive() {
        if (external != nullptr) {
            drive_external();
            return;
        }
        ar_ready_ = !pct(cfg.ready_pct);
        aw_ready_ = !pct(cfg.ready_pct);
        w_ready_  = !pct(cfg.ready_pct);
        dut.axi_arready = ar_ready_ ? 1 : 0;
        dut.axi_awready = aw_ready_ ? 1 : 0;
        dut.axi_wready  = w_ready_ ? 1 : 0;

        // R: the oldest accepted read, burst-atomic, after latency + gaps.
        r_firing_ = false;
        if (!rd_jobs_.empty()) {
            RdJob& job = rd_jobs_.front();
            if (job.latency > 0) {
                job.latency--;
            } else if (!pct(cfg.rd_gap_pct)) {
                r_firing_ = true;
                for (int w = 0; w < kAvlWords; w++) {
                    dut.axi_rdata[w] = job.line[static_cast<size_t>(
                        job.beat * kAvlWords + w)];
                }
                dut.axi_rlast = (job.beat == job.beats - 1) ? 1 : 0;
                dut.axi_rid = static_cast<uint8_t>(id_value_);
                dut.axi_rresp = 0;
            }
        }
        dut.axi_rvalid = r_firing_ ? 1 : 0;

        // B: the oldest due completion, unless parked.
        b_firing_ = false;
        if (!b_stall && !bresp_q_.empty() && bresp_q_.front() <= cycle_) {
            b_firing_ = true;
            dut.axi_bid = static_cast<uint8_t>(id_value_);
            dut.axi_bresp = inject_slverr_next_b ? 2 : 0;  // SLVERR = 2'b10
        }
        dut.axi_bvalid = b_firing_ ? 1 : 0;
    }

    // Post-eval, pre-edge: monitor the master faces and record handshakes.
    void observe() {
        check_held("AR", dut.axi_arvalid != 0, ar_ready_, ar_prev_refused_,
                   ar_prev_, snap_ar());
        check_held("AW", dut.axi_awvalid != 0, aw_ready_, aw_prev_refused_,
                   aw_prev_, snap_aw());
        check_held("W", dut.axi_wvalid != 0, w_ready_, w_prev_refused_,
                   w_prev_, snap_w());

        if (dut.axi_arvalid && ar_ready_) accept_ar();
        if (dut.axi_awvalid && aw_ready_) accept_aw();
        if (dut.axi_wvalid && w_ready_) accept_w();
    }

    // Post-edge: R/B handshakes complete against the master's ready wires,
    // and the cycle counter advances.
    void post_edge() {
        if (r_firing_ && dut.axi_rready) {
            RdJob& job = rd_jobs_.front();
            job.beat++;
            if (job.beat == job.beats) rd_jobs_.pop_front();
        } else if (r_firing_ && external != nullptr) {
            fail("R: the master refused an externally timed beat");
        }
        if (b_firing_ && dut.axi_bready) {
            bresp_q_.pop_front();
            outstanding_wr_.pop_front();
            bresps_sent++;
            inject_slverr_next_b = false;
        } else if (b_firing_ && external != nullptr) {
            fail("B: the master refused an externally timed response");
        }
        cycle_++;
    }

    // Outstanding-but-not-yet-BRESP-handshaken write count (TB assertions).
    size_t writes_outstanding() const { return outstanding_wr_.size(); }

private:
    struct RdJob {
        uint64_t addr = 0;
        int latency = 0;
        int beat = 0;
        int beats = 0;
        std::vector<uint32_t> line;
    };

    // An open write burst: AW and W arrive independently (separate CDC
    // FIFOs in the DUT), matched here oldest-first. The beat count comes from
    // AWLEN when the AW has landed and from WLAST otherwise, so a leading W
    // stream is still assembled correctly.
    struct WrBurst {
        bool have_aw = false;
        uint64_t addr = 0;
        int beats_expected = 0;
        bool w_closed = false;
        int beats = 0;
        std::vector<uint32_t> data;
        std::vector<uint32_t> strb;
    };

    // A write that has landed in memory but whose BRESP has not been
    // handshaken: the byte range the A-I1 monitor screens reads against.
    struct WrRange {
        uint64_t lo = 0;
        uint64_t hi = 0;   // exclusive
    };

    struct CmdSnap {
        uint64_t addr = 0;
        uint32_t len = 0, size = 0, burst = 0, id = 0;
        std::array<uint32_t, kAvlWords> wdata{};
        uint32_t wstrb = 0;
        uint32_t wlast = 0;
        bool operator==(const CmdSnap& o) const {
            return addr == o.addr && len == o.len && size == o.size &&
                   burst == o.burst && id == o.id && wdata == o.wdata &&
                   wstrb == o.wstrb && wlast == o.wlast;
        }
    };

    // drive() under EXTERNAL TIMING: the readies and the response ticks come
    // from `external`; what a fired beat carries comes from the model.
    void drive_external() {
        const Axi3ExternalTiming& t = *external;
        ar_ready_ = t.ar_ready;
        aw_ready_ = t.aw_ready;
        w_ready_ = t.w_ready;
        dut.axi_arready = ar_ready_ ? 1 : 0;
        dut.axi_awready = aw_ready_ ? 1 : 0;
        dut.axi_wready = w_ready_ ? 1 : 0;

        r_firing_ = false;
        if (t.r_fire) {
            if (rd_jobs_.empty()) {
                fail("R: externally timed beat with no accepted read owing one");
            } else {
                const RdJob& job = rd_jobs_.front();
                const bool last = (job.beat == job.beats - 1);
                if (static_cast<uint32_t>(job.beat) != t.r_beat || last != t.r_last) {
                    fail("R: externally timed beat out of step with the read it "
                         "belongs to");
                }
                r_firing_ = true;
                for (int w = 0; w < kAvlWords; w++) {
                    dut.axi_rdata[w] = job.line[static_cast<size_t>(
                        job.beat * kAvlWords + w)];
                }
                dut.axi_rlast = last ? 1 : 0;
                dut.axi_rid = static_cast<uint8_t>(id_value_);
                dut.axi_rresp = 0;
            }
        }
        dut.axi_rvalid = r_firing_ ? 1 : 0;

        b_firing_ = false;
        if (t.b_fire) {
            if (bresp_q_.empty()) {
                fail("B: externally timed response with no completed burst owing one");
            } else {
                b_firing_ = true;
                dut.axi_bid = static_cast<uint8_t>(id_value_);
                dut.axi_bresp = inject_slverr_next_b ? 2 : 0;
            }
        }
        dut.axi_bvalid = b_firing_ ? 1 : 0;
    }

    CmdSnap snap_ar() {
        CmdSnap s;
        s.addr = dut.axi_araddr;
        s.len = dut.axi_arlen;
        s.size = dut.axi_arsize;
        s.burst = dut.axi_arburst;
        s.id = dut.axi_arid;
        return s;
    }
    CmdSnap snap_aw() {
        CmdSnap s;
        s.addr = dut.axi_awaddr;
        s.len = dut.axi_awlen;
        s.size = dut.axi_awsize;
        s.burst = dut.axi_awburst;
        s.id = dut.axi_awid;
        return s;
    }
    CmdSnap snap_w() {
        CmdSnap s;
        for (int w = 0; w < kAvlWords; w++) s.wdata[static_cast<size_t>(w)] = dut.axi_wdata[w];
        s.wstrb = dut.axi_wstrb;
        s.wlast = dut.axi_wlast;
        s.id = dut.axi_wid;
        return s;
    }

    // The AXI valid-held rule: once valid is up, it stays up with a stable
    // payload until ready. `refused` carries last cycle's un-handshaken
    // snapshot into this cycle's comparison.
    void check_held(const char* ch, bool valid, bool ready, bool& refused,
                    CmdSnap& prev, CmdSnap now) {
        if (refused) {
            if (!valid) {
                fail(std::string(ch) + ": valid dropped before handshake");
            } else if (!(now == prev)) {
                fail(std::string(ch) + ": payload changed before handshake");
            }
        }
        refused = valid && !ready;
        if (refused) prev = now;
    }

    void check_cmd_shape(const char* ch, const CmdSnap& s) {
        if (s.size != log2u(kBeatBytes)) {
            fail(std::string(ch) + ": AxSIZE is not the beat width");
        }
        if (s.burst != 1u) fail(std::string(ch) + ": AxBURST is not INCR");
        if (cfg.muxed_port && s.id != cfg.line_id) {
            // The HOST master's bursts (any ID but `line_id`): the AXI3 rules
            // the burst chopper obeys, and nothing narrower. The line
            // master's own bursts fall through to the strict branch — sharing
            // the port must not relax the §5.6.1 line rule for the bridge.
            if (s.len > 15u) fail(std::string(ch) + ": AxLEN exceeds AXI3's 16 beats");
            if ((s.addr % kBeatBytes) != 0) {
                fail(std::string(ch) + ": address is not beat-aligned");
            }
            const uint64_t bytes = static_cast<uint64_t>(s.len + 1u) * kBeatBytes;
            if ((s.addr / 4096u) != ((s.addr + bytes - 1u) / 4096u)) {
                fail(std::string(ch) + ": burst crosses a 4 KB boundary");
            }
        } else {
            if (s.len != static_cast<uint32_t>(kBeats - 1)) {
                fail(std::string(ch) + ": AxLEN is not LINE_BEATS-1");
            }
            if ((s.addr % (static_cast<uint64_t>(kBeats) * kBeatBytes)) != 0) {
                fail(std::string(ch) + ": address is not line-aligned");
            }
        }
        check_id(ch, s.id);
    }

    // Nothing outstanding in either direction — the only moment a muxed port
    // may legally change hands, and so the only moment its ID may change.
    bool port_quiet() const {
        return rd_jobs_.empty() && open_writes_.empty() && bresp_q_.empty() &&
               outstanding_wr_.empty();
    }

    // A-I2, in the mode this port was configured for (see THE TWO PORT MODES).
    void check_id(const char* ch, uint32_t id) {
        if (!id_seen_) {
            id_seen_ = true;
            id_value_ = id;
        } else if (id != id_value_) {
            if (cfg.muxed_port && port_quiet()) {
                id_value_ = id;
            } else {
                fail(std::string(ch) + ": more than one ID on this port");
            }
        }
    }

    static uint32_t log2u(uint32_t v) {
        uint32_t r = 0;
        while ((1u << r) < v) r++;
        return r;
    }

    void accept_ar() {
        const CmdSnap s = snap_ar();
        check_cmd_shape("AR", s);
        const int beats = static_cast<int>(s.len) + 1;
        const uint64_t hi = s.addr + static_cast<uint64_t>(beats) * kBeatBytes;
        // The A-I1 monitor: no overlapping write may be outstanding.
        for (const WrRange& r : outstanding_wr_) {
            if (s.addr < r.hi && r.lo < hi) {
                fail("AR: read issued while an overlapping write is outstanding "
                     "(A-I1 hold violated)");
            }
        }
        RdJob job;
        job.addr = s.addr;
        job.beats = beats;
        job.latency = cfg.rd_latency + static_cast<int>(rng() % 4u);
        job.line.resize(static_cast<size_t>(beats) * kAvlWords);
        for (int b = 0; b < beats; b++) {
            for (int w = 0; w < kAvlWords; w++) {
                job.line[static_cast<size_t>(b * kAvlWords + w)] =
                    read_word(s.addr, b, w);
            }
        }
        rd_jobs_.push_back(job);
        reads_accepted++;
    }

    void accept_aw() {
        const CmdSnap s = snap_aw();
        check_cmd_shape("AW", s);
        const int beats = static_cast<int>(s.len) + 1;
        // Attach to the oldest AW-less open burst (leading W), else open.
        bool attached = false;
        for (WrBurst& b : open_writes_) {
            if (!b.have_aw) {
                b.have_aw = true;
                b.addr = s.addr;
                b.beats_expected = beats;
                attached = true;
                break;
            }
        }
        if (!attached) {
            WrBurst b;
            b.have_aw = true;
            b.addr = s.addr;
            b.beats_expected = beats;
            open_writes_.push_back(b);
        }
        try_complete_write();
    }

    void accept_w() {
        const CmdSnap s = snap_w();
        check_id("W", s.id);
        // Attach to the oldest burst whose W stream is still open, else open
        // one (a leading W, before its AW).
        WrBurst* target = nullptr;
        for (WrBurst& b : open_writes_) {
            if (!b.w_closed) {
                target = &b;
                break;
            }
        }
        if (target == nullptr) {
            open_writes_.push_back(WrBurst{});
            target = &open_writes_.back();
        }
        if (target->have_aw) {
            if (target->beats >= target->beats_expected) {
                fail("W: more beats than AWLEN promised");
                return;
            }
            const bool want_last = (target->beats == target->beats_expected - 1);
            if ((s.wlast != 0) != want_last) {
                fail("W: WLAST not aligned with the burst's final beat");
            }
        }
        target->data.resize(static_cast<size_t>(target->beats + 1) * kAvlWords);
        target->strb.resize(static_cast<size_t>(target->beats + 1));
        for (int w = 0; w < kAvlWords; w++) {
            target->data[static_cast<size_t>(target->beats * kAvlWords + w)] =
                s.wdata[static_cast<size_t>(w)];
        }
        target->strb[static_cast<size_t>(target->beats)] = s.wstrb;
        target->beats++;
        if (s.wlast != 0) target->w_closed = true;
        try_complete_write();
    }

    // A burst with its AW and all beats completes: bytes land in `mem`
    // under their strobes, the BRESP is scheduled, and the line joins the
    // outstanding set the A-I1 monitor screens ARs against. The set entry
    // retires at the B HANDSHAKE (post_edge), the completion event A-I4
    // crosses back as wr_complete.
    void try_complete_write() {
        while (!open_writes_.empty()) {
            WrBurst& b = open_writes_.front();
            if (!b.have_aw || !b.w_closed) return;
            if (b.beats != b.beats_expected) {
                fail("W: beat count does not match AWLEN");
                open_writes_.pop_front();
                continue;
            }
            for (int beat = 0; beat < b.beats; beat++) {
                for (uint32_t byte = 0; byte < kBeatBytes; byte++) {
                    if (((b.strb[static_cast<size_t>(beat)] >> byte) & 1u) == 0u) continue;
                    const uint32_t word =
                        b.data[static_cast<size_t>(beat * kAvlWords) + byte / 4u];
                    byte_writer(
                        b.addr + static_cast<uint64_t>(beat) * kBeatBytes + byte,
                        static_cast<uint8_t>(word >> (8u * (byte % 4u))));
                }
            }
            AcceptedWrite rec;
            rec.addr = b.addr;
            rec.data = b.data;
            rec.strb = b.strb;
            completed_writes.push_back(rec);
            WrRange range;
            range.lo = b.addr;
            range.hi = b.addr + static_cast<uint64_t>(b.beats) * kBeatBytes;
            outstanding_wr_.push_back(range);
            bresp_q_.push_back(cycle_ + static_cast<uint64_t>(cfg.b_latency) +
                               (rng() % 3u));
            open_writes_.pop_front();
        }
    }

    // A word as a read observes it, byte by byte through `byte_reader`.
    uint32_t read_word(uint64_t addr, int beat, int word) {
        const uint64_t base = addr +
                              static_cast<uint64_t>(beat) * kBeatBytes +
                              static_cast<uint64_t>(word) * 4u;
        uint32_t v = 0;
        for (uint32_t byte = 0; byte < 4; byte++) {
            v |= static_cast<uint32_t>(byte_reader(base + byte)) << (8u * byte);
        }
        return v;
    }

    void fail(const std::string& msg) {
        if (error.empty()) error = msg;
    }

    std::deque<RdJob> rd_jobs_;
    std::deque<WrBurst> open_writes_;
    std::deque<uint64_t> bresp_q_;        // due cycles, in AW order
    std::deque<WrRange>  outstanding_wr_; // ranges awaiting a B handshake

    bool id_seen_ = false;
    uint32_t id_value_ = 0;

    bool ar_ready_ = false, aw_ready_ = false, w_ready_ = false;
    bool r_firing_ = false, b_firing_ = false;
    bool ar_prev_refused_ = false, aw_prev_refused_ = false,
         w_prev_refused_ = false;
    CmdSnap ar_prev_, aw_prev_, w_prev_;
    uint64_t cycle_ = 0;
};

}  // namespace rtl_tb
