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
//   - the A-I1 monitor: an AR whose line overlaps any write that is
//     accepted-but-not-yet-BRESP-handshaken is an ordering violation — the
//     checkable form of "AXI3 promises nothing between a read and a prior
//     write";
//   - the A-I2 monitor: every AR/AW/W carries the single constant ID;
//   - the A-I3 monitor: AxLEN == kBeats-1, AxSIZE == log2(beat bytes),
//     AxBURST == INCR, line-aligned addresses;
//   - the AXI valid-held rule: a valid channel's payload is stable and
//     valid stays asserted until the handshake, on AR, AW and W;
//   - WLAST exactly on a burst's final beat.
//
// LIMITS (documented, deliberate): one outstanding-ID universe — the model
// asserts A-I2 rather than modeling per-ID reordering, because no ID
// plurality exists above this seam; R bursts are returned whole (AXI3
// permits read-data interleaving across IDs, which a one-ID port cannot
// exhibit); write data interleaving (WID plurality) is likewise out.
#pragma once

#include "avalon_slave.h"  // rtl_tb::pattern_word, kBeats, kAvlWords, ...

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <string>

namespace rtl_tb {

struct Axi3Config {
    uint32_t seed = 1;
    int ready_pct = 0;    // per-cycle chance each of AR/AW/W ready is LOW
    int rd_latency = 4;   // fast cycles from AR acceptance to first R beat
    int rd_gap_pct = 0;   // inter-beat gap density on R
    int b_latency = 4;    // fast cycles from burst completion to BRESP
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

// One accepted write burst, exposed for TB censuses.
struct AcceptedWrite {
    uint64_t addr = 0;
    std::array<uint32_t, kLineWords> data{};
    std::array<uint32_t, kBeats> strb{};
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
            // Every burst on this port is line-aligned (the A-I3 monitor), so
            // a byte's line base, beat and word follow from its address.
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
                dut.axi_rlast = (job.beat == kBeats - 1) ? 1 : 0;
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
            if (job.beat == kBeats) rd_jobs_.pop_front();
        }
        if (b_firing_ && dut.axi_bready) {
            bresp_q_.pop_front();
            outstanding_wr_lines_.pop_front();
            bresps_sent++;
            inject_slverr_next_b = false;
        }
        cycle_++;
    }

    // Outstanding-but-not-yet-BRESP-handshaken write count (TB assertions).
    size_t writes_outstanding() const { return outstanding_wr_lines_.size(); }

private:
    struct RdJob {
        uint64_t addr = 0;
        int latency = 0;
        int beat = 0;
        std::array<uint32_t, kLineWords> line{};
    };

    // An open write burst: AW and W arrive independently (separate CDC
    // FIFOs in the DUT), matched here oldest-first.
    struct WrBurst {
        bool have_aw = false;
        uint64_t addr = 0;
        int beats = 0;
        std::array<uint32_t, kLineWords> data{};
        std::array<uint32_t, kBeats> strb{};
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
        if (s.len != static_cast<uint32_t>(kBeats - 1)) {
            fail(std::string(ch) + ": AxLEN is not LINE_BEATS-1");
        }
        if (s.size != log2u(kBeatBytes)) {
            fail(std::string(ch) + ": AxSIZE is not the beat width");
        }
        if (s.burst != 1u) fail(std::string(ch) + ": AxBURST is not INCR");
        if ((s.addr % (static_cast<uint64_t>(kBeats) * kBeatBytes)) != 0) {
            fail(std::string(ch) + ": address is not line-aligned");
        }
        check_id(ch, s.id);
    }

    // A-I2: one constant ID for everything on this port.
    void check_id(const char* ch, uint32_t id) {
        if (!id_seen_) {
            id_seen_ = true;
            id_value_ = id;
        } else if (id != id_value_) {
            fail(std::string(ch) + ": more than one ID on this port");
        }
    }

    static uint32_t log2u(uint32_t v) {
        uint32_t r = 0;
        while ((1u << r) < v) r++;
        return r;
    }

    uint64_t line_of(uint64_t addr) const {
        return addr / (static_cast<uint64_t>(kBeats) * kBeatBytes);
    }

    void accept_ar() {
        const CmdSnap s = snap_ar();
        check_cmd_shape("AR", s);
        // The A-I1 monitor: no same-line write may be outstanding.
        for (uint64_t l : outstanding_wr_lines_) {
            if (l == line_of(s.addr)) {
                fail("AR: read issued while a same-line write is outstanding "
                     "(A-I1 hold violated)");
            }
        }
        RdJob job;
        job.addr = s.addr;
        job.latency = cfg.rd_latency + static_cast<int>(rng() % 4u);
        for (int b = 0; b < kBeats; b++) {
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
        // Attach to the oldest AW-less open burst (leading W), else open.
        bool attached = false;
        for (WrBurst& b : open_writes_) {
            if (!b.have_aw) {
                b.have_aw = true;
                b.addr = s.addr;
                attached = true;
                break;
            }
        }
        if (!attached) {
            WrBurst b;
            b.have_aw = true;
            b.addr = s.addr;
            open_writes_.push_back(b);
        }
        try_complete_write();
    }

    void accept_w() {
        const CmdSnap s = snap_w();
        check_id("W", s.id);
        // Attach to the oldest beat-incomplete burst, else open one.
        WrBurst* target = nullptr;
        for (WrBurst& b : open_writes_) {
            if (b.beats < kBeats) {
                target = &b;
                break;
            }
        }
        if (target == nullptr) {
            open_writes_.push_back(WrBurst{});
            target = &open_writes_.back();
        }
        const bool want_last = (target->beats == kBeats - 1);
        if ((s.wlast != 0) != want_last) {
            fail("W: WLAST not aligned with the burst's final beat");
        }
        for (int w = 0; w < kAvlWords; w++) {
            target->data[static_cast<size_t>(target->beats * kAvlWords + w)] =
                s.wdata[static_cast<size_t>(w)];
        }
        target->strb[static_cast<size_t>(target->beats)] = s.wstrb;
        target->beats++;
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
            if (!b.have_aw || b.beats < kBeats) return;
            for (int beat = 0; beat < kBeats; beat++) {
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
            outstanding_wr_lines_.push_back(line_of(b.addr));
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
    std::deque<uint64_t> bresp_q_;              // due cycles, in AW order
    std::deque<uint64_t> outstanding_wr_lines_; // lines awaiting B handshake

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
