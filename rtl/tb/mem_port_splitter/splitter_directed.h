// splitter_directed.h — the directed L1 scenarios for rtl/core/mem_port_splitter.sv,
// the per-SM 1:C external-memory port splitter at soc_top's port seam (spec
// §6.8's port widening, §5.6.1 on both faces).
//
// The scenarios live here rather than in the TB so the mutation gate
// (tb_mem_port_splitter_mutant.cpp) runs EXACTLY these, unmodified, against
// deliberately broken copies of the unit. A suite that passes proves nothing
// until a wrong implementation is shown to fail it.
//
// THE REFERENCE IS THE CONTRACT, NEVER THE DUT. The splitter has no sim
// counterpart at all — the C++ simulator is single-port at the external-memory
// face — so, exactly as with an `rtl/prim/` wrapper's artifact-4 semantics, its
// reference is the documented contract: spec §6.8's five contract points, the
// module header's invariants I1–I4, and §5.6.1's Avalon rules on both faces.
// Nothing below is read off the DUT and nothing is read off the simulator.
//
// WHAT THE BENCH CHECKS ON EVERY CYCLE OF EVERY SCENARIO (so a scenario only
// has to CREATE a situation, never to remember to check it):
//
//   - `up_waitrequest` as an EXACT equality against a shadow of the INPUT
//     SKID — the one-entry slot behind the unit's REGISTERED stop, occupied
//     exactly when a beat taken at the face was refused by the admission rule
//     (target-skid room, the write-admission gate) evaluated on the beat at
//     hand — so a spurious stall, a missing stall and a stall on the wrong
//     cycle all fail (§5.6.1, §6.8's admission gate, §4.7's registered form).
//   - every downstream command against the record upstream handed over for that
//     channel: fields unchanged, on the channel its address names, held stable
//     across a refused cycle, and a write burst's beats contiguous on it
//     (I2, routing, the Avalon hold rule).
//   - every presented beat against a golden ISSUE-ORDER model: the head
//     accepted read's next beat, ascending, exactly LINE_BEATS per read (I1).
//   - `idle` as an equality against a shadow outstanding set, every cycle, so a
//     glitch high fails; plus the no-gap half — a cycle with an upstream
//     acceptance is followed by a cycle with `idle` low (I4).
//
// The cycle-exact claims the SVA checker deliberately leaves here are the
// scenarios below: the presenter's cut-through latency and its work-conserving
// no-gap rate, the registered stop's one-cycle lag on both edges (a refused
// beat parks and the stop rises the cycle after; the parked beat is admitted
// the cycle its channel frees and the stop falls the cycle after that), the
// admission gate walked to its bound with reads still flowing past it, and the
// guaranteed-accept worst case (every younger read's beats buffered on one
// channel behind an older ticket).
#pragma once

#include "catch.hpp"

#include "avalon_slave.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace splitter_tb {

using rtl_tb::kAvlWords;
using rtl_tb::kBeAll;
using rtl_tb::kBeatBytes;
using rtl_tb::kBeats;
using rtl_tb::kLineWords;
using rtl_tb::pattern_word;

// The architectural ceiling on simultaneously outstanding reads
// (lsu_pkg::MAX_READ_IDS): §5.3.4's read ids are unique while outstanding, so
// the real master never exceeds it and both splitter queues are sized to it.
// The bench honours the same bound — pushing past it is the interface violation
// the ticket FIFO deliberately does not absorb.
constexpr uint32_t kMaxReadIds = 20;
// The unit's MAX_OUTSTANDING_WR default: the admission-gate bound.
constexpr uint32_t kMaxOutstandingWr = 16;
// lsu_pkg::BURSTCOUNT_W, the per-channel field width in the packed plane.
constexpr uint32_t kBurstW = 11;
// The TB's -GCH_SEL_LSB: the tightest legal map (one line per stripe), which is
// what lets a short directed stimulus span every channel.
constexpr uint32_t kChSelLsb = 7;

// One upstream write burst's payload.
struct WriteRec {
    uint32_t addr = 0;
    std::vector<uint32_t> line;  // kLineWords words
    std::vector<uint32_t> be;    // kBeats masks
};

// The bench drives both faces itself rather than reusing tb/mem_common's
// AvalonSlave: every directed claim here is about WHICH CYCLE a beat is
// returned or a channel refuses, and the shared model's seeded-random schedule
// is the opposite of that control. The protocol it speaks is the same §5.6.1
// one, and the beat payload is the shared `pattern_word` image, so the two
// benches check against one statement of the data.
template <typename Dut, int NCH>
class Bench {
public:
    Dut dut;
    int64_t cycle = 0;

    // ---- per-cycle downstream controls, set before each tick -------------
    uint32_t wait_mask = 0;  // ch_waitrequest, held until the scenario changes it
    uint32_t rdv_mask = 0;   // one-shot: channels returning a beat this cycle
    uint32_t wc_mask = 0;    // one-shot: channels pulsing wr_complete this cycle

    // A hook the loop helpers call at the top of every cycle, so a scenario
    // that waits on the upstream face can still service the channels.
    std::function<void()> pre_tick;

    // ---- what a legal channel owes: accepted reads awaiting their beats ---
    struct ChRead {
        uint32_t addr = 0;
        int beat = 0;
    };
    std::array<std::deque<ChRead>, NCH> ch_reads;
    std::array<uint32_t, NCH> ch_wbeat = {};   // downstream write-burst position
    std::array<uint32_t, NCH> wr_owed = {};    // completed bursts owed a pulse
    std::array<uint64_t, NCH> ch_cmds = {};    // downstream census

    // ---- I1's golden: accepted upstream reads, in acceptance order --------
    std::deque<uint32_t> issue_order;
    uint32_t exp_beat = 0;
    uint64_t presented_beats = 0;
    uint64_t up_cmds_accepted = 0;

    // ---- the byte-level write reference -----------------------------------
    std::map<uint32_t, uint8_t> seen_mem;
    std::map<uint32_t, uint8_t> want_mem;

    // ---- the shadow of everything the module holds -------------------------
    // The input skid behind the REGISTERED stop: a beat taken at the face
    // that the admission rule refused, waiting to be admitted first.
    bool sh_in_occ = false;
    bool sh_in_wr = false;
    uint32_t sh_in_addr = 0;
    uint32_t sh_in_bc = 0;
    uint32_t sh_in_be = 0;
    std::array<uint32_t, kAvlWords> sh_in_data = {};
    uint32_t sh_occ = 0;  // per-channel skid occupancy, one bit each
    std::array<bool, NCH> sh_wr = {};
    std::array<uint32_t, NCH> sh_addr = {};
    std::array<uint32_t, NCH> sh_bc = {};
    std::array<uint32_t, NCH> sh_be = {};
    std::array<std::array<uint32_t, kAvlWords>, NCH> sh_data = {};
    std::array<uint32_t, NCH> sh_dn_beat = {};
    std::array<uint32_t, NCH> sh_dn_addr = {};
    // The write-burst position AT ADMISSION into a channel skid — the one the
    // gate and the counter are stated against. (The master's own position is
    // one beat ahead of it exactly while a beat is parked.)
    uint32_t sh_adm_beat = 0;
    uint32_t sh_wr_cnt = 0;

    // What the pre-edge eval showed this cycle. `last` is the previous tick's,
    // which is what a scenario reads after tick() returns.
    struct Sample {
        bool up_cmd = false;
        bool up_wait = false;
        bool accepted = false;
        bool rdv = false;
        bool idle = false;
        uint32_t read_bits = 0;
        uint32_t write_bits = 0;
        std::array<uint32_t, NCH> addr = {};
        std::array<uint32_t, NCH> bc = {};
        std::array<uint32_t, NCH> be = {};
        std::array<std::array<uint32_t, kAvlWords>, NCH> wdata = {};
        int64_t cycle = -1;
    };
    Sample last;
    Sample prev;
    bool prev_valid = false;

    Bench() {
        dut.up_read = 0;
        dut.up_write = 0;
        dut.up_address = 0;
        dut.up_burstcount = kBeats;
        dut.up_byteenable = kBeAll;
        for (int w = 0; w < kAvlWords; w++) dut.up_writedata[w] = 0;
        dut.ch_waitrequest = 0;
        dut.ch_readdatavalid = 0;
        dut.ch_wr_complete = 0;
        for (int c = 0; c < NCH; c++) {
            for (int w = 0; w < kAvlWords; w++) set_ch_readdata(c, w, 0);
        }
        dut.rst_n = 0;
        dut.clk = 0;
        dut.eval();
        for (int i = 0; i < 4; i++) {
            dut.clk = 1;
            dut.eval();
            dut.clk = 0;
            dut.eval();
        }
        dut.rst_n = 1;
        dut.eval();
    }

    // ---- packed-plane accessors -------------------------------------------
    // The degenerate single-channel elaboration collapses each plane to a
    // scalar, so the two shapes are reached through one accessor apiece.
    uint32_t ch_addr(int c) const {
        if constexpr (NCH == 1) {
            static_cast<void>(c);
            return dut.ch_address;
        } else {
            return dut.ch_address[c];
        }
    }
    uint32_t ch_be(int c) const {
        if constexpr (NCH == 1) {
            static_cast<void>(c);
            return dut.ch_byteenable;
        } else {
            return dut.ch_byteenable[c];
        }
    }
    uint32_t ch_bc(int c) const {
        const uint64_t plane = static_cast<uint64_t>(dut.ch_burstcount);
        return static_cast<uint32_t>((plane >> (kBurstW * static_cast<uint32_t>(c)))
                                     & ((1ull << kBurstW) - 1ull));
    }
    uint32_t ch_wdata(int c, int w) const {
        return dut.ch_writedata[static_cast<uint32_t>(c) * kAvlWords
                                + static_cast<uint32_t>(w)];
    }
    void set_ch_readdata(int c, int w, uint32_t v) {
        dut.ch_readdata[static_cast<uint32_t>(c) * kAvlWords
                        + static_cast<uint32_t>(w)] = v;
    }

    static int channel_of(uint32_t addr) {
        if constexpr (NCH == 1) {
            static_cast<void>(addr);
            return 0;
        } else {
            return static_cast<int>((addr >> kChSelLsb)
                                    & static_cast<uint32_t>(NCH - 1));
        }
    }

    // ---- driving the downstream face ---------------------------------------
    // The head read of channel c returns its next beat on the next tick. The
    // §5.6.1 per-channel contract is enforced here rather than assumed: a
    // channel returns beats only for a read it accepted, in order, and exactly
    // LINE_BEATS of them.
    void return_beat(int c) {
        REQUIRE_FALSE(ch_reads[c].empty());
        const ChRead& job = ch_reads[c].front();
        for (int w = 0; w < kAvlWords; w++) {
            set_ch_readdata(c, w, pattern_word(job.addr, job.beat, w));
        }
        rdv_mask |= 1u << c;
    }
    bool can_return(int c) const { return !ch_reads[c].empty(); }

    // One completion pulse for a burst channel c has finished.
    void complete_write(int c) {
        REQUIRE(wr_owed[c] != 0u);
        wr_owed[c]--;
        wc_mask |= 1u << c;
    }
    bool completions_owed() const {
        for (int c = 0; c < NCH; c++) {
            if (wr_owed[c] != 0u) return true;
        }
        return false;
    }

    // ---- the cycle -----------------------------------------------------------
    void tick() {
        if (pre_tick) pre_tick();
        dut.ch_waitrequest = static_cast<uint8_t>(wait_mask);
        dut.ch_readdatavalid = static_cast<uint8_t>(rdv_mask);
        dut.ch_wr_complete = static_cast<uint8_t>(wc_mask);
        dut.eval();

        Sample s = sample();
        check_cycle(s);

        dut.clk = 1;
        dut.eval();
        advance(s);
        dut.clk = 0;
        dut.eval();

        prev = s;
        prev_valid = true;
        last = s;
        rdv_mask = 0;
        wc_mask = 0;
        cycle++;
    }

    Sample sample() {
        Sample s;
        s.cycle = cycle;
        s.up_cmd = dut.up_read || dut.up_write;
        s.up_wait = dut.up_waitrequest != 0;
        s.accepted = s.up_cmd && !s.up_wait;
        s.rdv = dut.up_readdatavalid != 0;
        s.idle = dut.idle != 0;
        s.read_bits = dut.ch_read;
        s.write_bits = dut.ch_write;
        for (int c = 0; c < NCH; c++) {
            s.addr[c] = ch_addr(c);
            s.bc[c] = ch_bc(c);
            s.be[c] = ch_be(c);
            for (int w = 0; w < kAvlWords; w++) s.wdata[c][w] = ch_wdata(c, w);
        }
        return s;
    }

    // ---- the standing per-cycle checks --------------------------------------
    // The stop is a flop: exactly "the input skid holds a beat". Whether the
    // beat at hand is admitted this cycle is settled in advance().
    bool expect_waitrequest() const { return sh_in_occ; }

    bool shadow_idle() const {
        if (sh_in_occ) return false;
        if (sh_occ != 0u) return false;
        if (!issue_order.empty()) return false;
        if (sh_wr_cnt != 0u) return false;
        if (sh_adm_beat != 0u) return false;
        return true;
    }

    void check_cycle(const Sample& s) {
        // §5.6.1 / §6.8: the one backward wire the SM sees, as an equality.
        REQUIRE(s.up_wait == expect_waitrequest());

        for (int c = 0; c < NCH; c++) {
            const bool rd = ((s.read_bits >> c) & 1u) != 0u;
            const bool wr = ((s.write_bits >> c) & 1u) != 0u;
            REQUIRE_FALSE((rd && wr));
            // The checker's own slot model IS the command face: no loss, no
            // duplication, and a 1-deep slot cannot reorder.
            REQUIRE((rd || wr) == (((sh_occ >> c) & 1u) != 0u));
            if (rd || wr) {
                REQUIRE(channel_of(s.addr[c]) == c);
                REQUIRE(s.addr[c] == sh_addr[c]);
                REQUIRE(s.bc[c] == sh_bc[c]);
                REQUIRE(wr == sh_wr[c]);
                REQUIRE(s.bc[c] == static_cast<uint32_t>(kBeats));
            }
            if (rd) REQUIRE(s.be[c] == kBeAll);
            if (wr) {
                REQUIRE(s.be[c] == sh_be[c]);
                for (int w = 0; w < kAvlWords; w++) {
                    REQUIRE(s.wdata[c][w] == sh_data[c][w]);
                }
            }
            // Nothing interleaves into a burst already streaming on a channel.
            if (sh_dn_beat[c] != 0u) {
                REQUIRE_FALSE(rd);
                if (wr) REQUIRE(s.addr[c] == sh_dn_addr[c]);
            }
            // The Avalon hold rule: a refused command beat is re-presented
            // identically.
            if (prev_valid) {
                const bool p_cmd = (((prev.read_bits | prev.write_bits) >> c) & 1u)
                                   != 0u;
                const bool p_refused = p_cmd && ((prev_wait_mask >> c) & 1u) != 0u;
                if (p_refused) {
                    REQUIRE(((s.read_bits >> c) & 1u)
                            == ((prev.read_bits >> c) & 1u));
                    REQUIRE(((s.write_bits >> c) & 1u)
                            == ((prev.write_bits >> c) & 1u));
                    REQUIRE(s.addr[c] == prev.addr[c]);
                    REQUIRE(s.bc[c] == prev.bc[c]);
                    REQUIRE(s.be[c] == prev.be[c]);
                    for (int w = 0; w < kAvlWords; w++) {
                        REQUIRE(s.wdata[c][w] == prev.wdata[c][w]);
                    }
                }
            }
        }

        // I4, every cycle, as an equality — checked BEFORE the response model
        // retires this cycle's read, because a read is outstanding through the
        // cycle its last beat is presented.
        REQUIRE(s.idle == shadow_idle());
        // The no-gap half the drain fold rests on.
        if (prev_valid && prev.accepted) REQUIRE_FALSE(s.idle);

        check_response(s);
    }

    // I1: the upstream beat stream against the golden issue-order queue.
    void check_response(const Sample& s) {
        if (!s.rdv) return;
        REQUIRE_FALSE(issue_order.empty());
        const uint32_t addr = issue_order.front();
        for (int w = 0; w < kAvlWords; w++) {
            REQUIRE(dut.up_readdata[w] == pattern_word(addr,
                                                       static_cast<int>(exp_beat),
                                                       w));
        }
        presented_beats++;
        exp_beat++;
        if (exp_beat == static_cast<uint32_t>(kBeats)) {
            exp_beat = 0;
            issue_order.pop_front();
        }
    }

    // ---- shadow advance, at the edge ----------------------------------------
    void advance(const Sample& s) {
        // Downstream acceptances.
        for (int c = 0; c < NCH; c++) {
            const bool cmd = (((s.read_bits | s.write_bits) >> c) & 1u) != 0u;
            const bool stalled = ((wait_mask >> c) & 1u) != 0u;
            if (cmd && !stalled) {
                ch_cmds[c]++;
                if (((s.write_bits >> c) & 1u) != 0u) {
                    const uint32_t base = s.addr[c] + ch_wbeat[c] * kBeatBytes;
                    for (uint32_t b = 0; b < kBeatBytes; b++) {
                        if (((s.be[c] >> b) & 1u) == 0u) continue;
                        const uint32_t word = s.wdata[c][b / 4];
                        seen_mem[base + b] =
                            static_cast<uint8_t>(word >> (8u * (b % 4u)));
                    }
                    const bool lastb =
                        ch_wbeat[c] == static_cast<uint32_t>(kBeats) - 1u;
                    ch_wbeat[c] = (ch_wbeat[c] + 1u)
                                  % static_cast<uint32_t>(kBeats);
                    if (lastb) wr_owed[c]++;
                    if (sh_dn_beat[c] == 0u) sh_dn_addr[c] = s.addr[c];
                    sh_dn_beat[c] = (sh_dn_beat[c] + 1u)
                                    % static_cast<uint32_t>(kBeats);
                } else {
                    ChRead job;
                    job.addr = s.addr[c];
                    ch_reads[c].push_back(job);
                }
            }
        }

        // Returned beats.
        for (int c = 0; c < NCH; c++) {
            if (((rdv_mask >> c) & 1u) == 0u) continue;
            ChRead& job = ch_reads[c].front();
            job.beat++;
            if (job.beat == kBeats) ch_reads[c].pop_front();
        }

        // The request path's shadow: the admission rule (room in the target
        // skid, the write-admission gate on a new burst's beat 0) evaluated on
        // the BEAT AT HAND — the parked beat while there is one, else the live
        // face — in strict order, at most one admission per cycle.
        const bool bh_valid = sh_in_occ || s.up_cmd;
        const bool bh_wr = sh_in_occ ? sh_in_wr : (dut.up_write != 0);
        const uint32_t bh_addr = sh_in_occ ? sh_in_addr : dut.up_address;
        const int tc = channel_of(bh_addr);
        const bool occupied = ((sh_occ >> tc) & 1u) != 0u;
        const bool unloading = occupied && ((wait_mask >> tc) & 1u) == 0u;
        const bool room = !occupied || unloading;
        const bool wr_hold = bh_wr && sh_adm_beat == 0u
                             && sh_wr_cnt == kMaxOutstandingWr;
        const bool admit = bh_valid && room && !wr_hold;
        for (int c = 0; c < NCH; c++) {
            const bool load = admit && (c == tc);
            const bool unload = (((sh_occ >> c) & 1u) != 0u)
                                && ((wait_mask >> c) & 1u) == 0u;
            if (load) {
                sh_occ |= 1u << c;
                sh_wr[c] = bh_wr;
                sh_addr[c] = bh_addr;
                sh_bc[c] = sh_in_occ ? sh_in_bc : dut.up_burstcount;
                sh_be[c] = sh_in_occ ? sh_in_be : dut.up_byteenable;
                for (int w = 0; w < kAvlWords; w++) {
                    sh_data[c][w] = sh_in_occ ? sh_in_data[static_cast<size_t>(w)]
                                              : dut.up_writedata[w];
                }
            } else if (unload) {
                sh_occ &= ~(1u << c);
            }
        }

        // The input skid: a beat taken at the face but not admitted parks;
        // the parked beat leaves on admission. A live beat is only ever taken
        // while the skid is empty (the stop is its occupancy).
        if (sh_in_occ) {
            if (admit) sh_in_occ = false;
        } else if (s.accepted && !admit) {
            sh_in_occ = true;
            sh_in_wr = dut.up_write != 0;
            sh_in_addr = dut.up_address;
            sh_in_bc = dut.up_burstcount;
            sh_in_be = dut.up_byteenable;
            for (int w = 0; w < kAvlWords; w++) {
                sh_in_data[static_cast<size_t>(w)] = dut.up_writedata[w];
            }
        }

        // The admission burst position and the write counter (§6.8: the count
        // is of ADMISSIONS — a burst is outstanding from the cycle its first
        // beat is admitted into its channel's skid).
        uint32_t dec = 0;
        for (int c = 0; c < NCH; c++) {
            if (((wc_mask >> c) & 1u) != 0u) dec++;
        }
        REQUIRE(sh_wr_cnt >= dec);
        const bool wr_admit = admit && bh_wr && sh_adm_beat == 0u;
        sh_wr_cnt = sh_wr_cnt - dec + (wr_admit ? 1u : 0u);
        REQUIRE(sh_wr_cnt <= kMaxOutstandingWr);
        if (admit && bh_wr) {
            sh_adm_beat = (sh_adm_beat + 1u) % static_cast<uint32_t>(kBeats);
        }

        prev_wait_mask = wait_mask;
    }

    uint32_t prev_wait_mask = 0;

    // ---- upstream driving helpers -------------------------------------------
    void clear_cmd() {
        dut.up_read = 0;
        dut.up_write = 0;
    }

    void set_read(uint32_t addr) {
        dut.up_read = 1;
        dut.up_write = 0;
        dut.up_address = addr;
        dut.up_burstcount = kBeats;
        dut.up_byteenable = kBeAll;
    }

    void set_write_beat(const WriteRec& rec, int beat) {
        dut.up_read = 0;
        dut.up_write = 1;
        dut.up_address = rec.addr;
        dut.up_burstcount = kBeats;
        dut.up_byteenable = rec.be[static_cast<size_t>(beat)];
        for (int w = 0; w < kAvlWords; w++) {
            dut.up_writedata[w] =
                rec.line[static_cast<size_t>(beat * kAvlWords + w)];
        }
    }

    void note_written(const WriteRec& rec, int beat) {
        const uint32_t base = rec.addr + static_cast<uint32_t>(beat) * kBeatBytes;
        const uint32_t mask = rec.be[static_cast<size_t>(beat)];
        for (uint32_t b = 0; b < kBeatBytes; b++) {
            if (((mask >> b) & 1u) == 0u) continue;
            const uint32_t word =
                rec.line[static_cast<size_t>(beat * kAvlWords) + b / 4];
            want_mem[base + b] = static_cast<uint8_t>(word >> (8u * (b % 4u)));
        }
    }

    // Offer a read and hold it — the Avalon master's obligation — until it is
    // taken. Returns the cycle of acceptance.
    int64_t issue_read(uint32_t addr) {
        REQUIRE(issue_order.size() < static_cast<size_t>(kMaxReadIds));
        set_read(addr);
        for (int guard = 0; guard < 4000; guard++) {
            tick();
            if (last.accepted) {
                issue_order.push_back(addr);
                up_cmds_accepted++;
                clear_cmd();
                return last.cycle;
            }
        }
        FAIL("read command never accepted");
        return -1;
    }

    void issue_write(const WriteRec& rec) {
        for (int beat = 0; beat < kBeats; beat++) {
            set_write_beat(rec, beat);
            bool taken = false;
            for (int guard = 0; guard < 4000 && !taken; guard++) {
                tick();
                if (last.accepted) taken = true;
            }
            REQUIRE(taken);
            note_written(rec, beat);
            up_cmds_accepted++;
        }
        clear_cmd();
    }

    // Service every channel: return whatever beats are owed and pulse every
    // completion. The default drain.
    void service_all() {
        for (int c = 0; c < NCH; c++) {
            if (can_return(c)) return_beat(c);
            if (wr_owed[c] != 0u) complete_write(c);
        }
    }

    // The read half only — for the scenarios that hold every write completion
    // back in order to walk the admission gate to its bound.
    void service_reads() {
        for (int c = 0; c < NCH; c++) {
            if (can_return(c)) return_beat(c);
        }
    }

    void quiesce(int max_cycles) {
        clear_cmd();
        wait_mask = 0;
        auto saved = pre_tick;
        pre_tick = [this]() { service_all(); };
        for (int i = 0; i < max_cycles; i++) {
            if (dut.idle && issue_order.empty() && !completions_owed()) {
                pre_tick = saved;
                return;
            }
            tick();
        }
        pre_tick = saved;
        FAIL("splitter never went idle");
    }
};

// A line address whose channel field is `ch` and whose line index is `idx`.
inline uint32_t line_addr(int ch, uint32_t idx, int nch) {
    const uint32_t stripe = 1u << kChSelLsb;
    const uint32_t span = stripe * static_cast<uint32_t>(nch);
    return 0x2000u + idx * span + static_cast<uint32_t>(ch) * stripe;
}

inline WriteRec make_write(std::mt19937& rng, uint32_t addr) {
    WriteRec rec;
    rec.addr = addr;
    rec.line.resize(kLineWords);
    for (uint32_t& w : rec.line) w = rng();
    rec.be.resize(kBeats);
    for (int b = 0; b < kBeats; b++) {
        // A fully-masked beat is legal on this attach (§5.6.1) and is the shape
        // a written-around store miss produces, so one is always in the mix.
        rec.be[static_cast<size_t>(b)] = (b == 1) ? 0u : rng();
    }
    return rec;
}

// =========================================================================
// Scenario 1 — reset (contract point: the reset/panic posture)
// =========================================================================
template <typename Dut, int NCH>
void scenario_reset() {
    Bench<Dut, NCH> b;
    // Reset abandons splitter state: both faces quiet, nothing staged, and the
    // drain observable already true — a splitter that came up busy would hold
    // the §6.5 DONE and §4.9.1 grid-barrier drains low forever.
    CHECK(b.dut.idle == 1);
    CHECK(b.dut.up_readdatavalid == 0);
    CHECK(b.dut.up_waitrequest == 0);
    CHECK(b.dut.ch_read == 0);
    CHECK(b.dut.ch_write == 0);
    // No spurious activity in the cycles after release either.
    for (int i = 0; i < 8; i++) {
        b.tick();
        CHECK(b.last.idle);
        CHECK_FALSE(b.last.rdv);
        CHECK(b.last.read_bits == 0u);
        CHECK(b.last.write_bits == 0u);
    }
    // And a full quiesce returns to it.
    b.issue_read(line_addr(0, 0, NCH));
    b.quiesce(2000);
    CHECK(b.dut.idle == 1);
    CHECK(b.presented_beats == static_cast<uint64_t>(kBeats));
}

// =========================================================================
// Scenario 2 — the presenter is CUT-THROUGH and WORK-CONSERVING
//
// The unit header's RESPONSE PATH piece 3: "a beat already at the head
// channel's FIFO head is presented upstream the next cycle". Composed with the
// beat FIFO's own documented push-to-head visibility of one cycle, a beat
// returned on channel c at cycle T is presented at T+2 — never earlier (it is
// not at the head yet) and never later (the presenter has no wait state and no
// cross-channel dependency).
//
// This is the scenario an oracle cannot carry: every assertion is about WHICH
// CYCLE, and a presenter stubbed to present immediately, or one that idled a
// cycle between beats, fails it while still delivering every beat.
// =========================================================================
template <typename Dut, int NCH>
void scenario_presenter_cut_through() {
    Bench<Dut, NCH> b;
    const int ch = (NCH > 1) ? 1 : 0;
    const uint32_t addr = line_addr(ch, 0, NCH);
    b.issue_read(addr);
    // Let the command reach the channel and be accepted there.
    for (int i = 0; i < 8 && !b.can_return(ch); i++) b.tick();
    REQUIRE(b.can_return(ch));

    // Beat 0 returns at T. Nothing may be presented at T (the beat is not yet
    // at the FIFO head) nor at T+1 (it reaches the head during T+1 and the
    // presentation register takes it at that cycle's edge).
    b.return_beat(ch);
    b.tick();
    const int64_t t = b.last.cycle;
    CHECK_FALSE(b.last.rdv);
    b.tick();
    CHECK_FALSE(b.last.rdv);
    CHECK(b.last.cycle == t + 1);
    // ...and it MUST be presented at T+2: the presenter never idles while the
    // head ticket's channel has an unconsumed beat.
    b.tick();
    CHECK(b.last.rdv);
    CHECK(b.last.cycle == t + 2);
    CHECK(b.presented_beats == 1u);

    // Work-conserving at the full rate: beats 1..3 returned on the three
    // cycles T+3..T+5 are presented on the three CONSECUTIVE cycles T+5..T+7,
    // one beat per cycle with no gap between them.
    b.return_beat(ch);
    b.tick();
    CHECK_FALSE(b.last.rdv);  // T+3: beat 1 returned
    b.return_beat(ch);
    b.tick();
    CHECK_FALSE(b.last.rdv);  // T+4: beat 2 returned
    b.return_beat(ch);
    b.tick();
    CHECK(b.last.rdv);  // T+5: beat 3 returned, beat 1 presented
    CHECK(b.last.cycle == t + 5);
    b.tick();
    CHECK(b.last.rdv);  // T+6: beat 2
    b.tick();
    CHECK(b.last.rdv);  // T+7: beat 3
    CHECK(b.presented_beats == 4u);
    CHECK(b.issue_order.empty());

    // A GAP the channel introduces is a gap the presenter must not widen or
    // absorb. A second read, beat 0 late.
    const uint32_t addr2 = line_addr(ch, 1, NCH);
    b.issue_read(addr2);
    for (int i = 0; i < 8 && !b.can_return(ch); i++) b.tick();
    REQUIRE(b.can_return(ch));
    b.return_beat(ch);
    b.tick();
    const int64_t u = b.last.cycle;
    b.tick();
    CHECK_FALSE(b.last.rdv);
    b.tick();
    CHECK(b.last.rdv);
    CHECK(b.last.cycle == u + 2);
    // Now withhold beat 1 for five cycles: the upstream face must stay silent
    // for every one of them (negative space — a presenter that re-presented,
    // or that ran ahead into another channel's data, breaks here).
    for (int i = 0; i < 5; i++) {
        b.tick();
        CHECK_FALSE(b.last.rdv);
    }
    b.return_beat(ch);
    b.tick();
    const int64_t v = b.last.cycle;
    b.tick();
    CHECK_FALSE(b.last.rdv);
    b.tick();
    CHECK(b.last.rdv);
    CHECK(b.last.cycle == v + 2);
    CHECK(b.presented_beats == 6u);
    b.quiesce(2000);
    CHECK(b.dut.idle == 1);
}

// =========================================================================
// Scenario 3 — I1: a later read on a fast channel never overtakes an older one
//
// The load-bearing invariant, in its smallest form. Two reads, two channels,
// the SECOND channel returning everything while the first returns nothing. The
// assertion that matters is a negative one: not one beat may be presented
// upstream, because everything above this seam attributes returns by order
// alone and a beat presented early is silent fill corruption.
// =========================================================================
template <typename Dut, int NCH>
void scenario_head_of_line_order() {
    static_assert(NCH >= 2, "this scenario needs two channels");
    Bench<Dut, NCH> b;
    const uint32_t slow = line_addr(0, 0, NCH);
    const uint32_t fast = line_addr(1, 0, NCH);
    b.issue_read(slow);
    b.issue_read(fast);
    for (int i = 0; i < 8 && !(b.can_return(0) && b.can_return(1)); i++) b.tick();
    REQUIRE(b.can_return(0));
    REQUIRE(b.can_return(1));

    // Every beat of the YOUNGER read comes back first...
    for (int i = 0; i < kBeats; i++) {
        b.return_beat(1);
        b.tick();
    }
    // ...and none of it may reach the SM: the older read is still the head
    // ticket. Sixteen cycles of silence, which is far past any presenter
    // latency.
    for (int i = 0; i < 16; i++) {
        b.tick();
        CHECK_FALSE(b.last.rdv);
    }
    CHECK(b.presented_beats == 0u);
    CHECK_FALSE(b.last.idle);

    // Releasing the older read presents ITS line first, whole, then the
    // buffered one — back to back, since both are already available.
    for (int i = 0; i < kBeats; i++) {
        b.return_beat(0);
        b.tick();
    }
    for (int i = 0; i < 64 && b.presented_beats < 8u; i++) b.tick();
    CHECK(b.presented_beats == 8u);
    CHECK(b.issue_order.empty());
    b.quiesce(2000);
    CHECK(b.dut.idle == 1);
}

// =========================================================================
// Scenario 4 — routing, the skid's cross-channel decoupling, and the Avalon
// hold rule
//
// A stalled channel must hold its command unchanged and must NOT stall a
// request bound elsewhere — cross-channel overlap is the entire point of
// widening. The complementary half is that a SECOND request to the stalled
// channel is taken at the face (the stop is REGISTERED and low) but parks in
// the input skid, and from the next cycle `up_waitrequest` stands — against
// whatever the master presents next, even a request bound for an idle
// channel, because the input skid is strictly ordered — until the stalled
// channel frees; the stop then falls one cycle after the parked beat is
// admitted. All of it is cycle-level claims about the backward wire.
// =========================================================================
template <typename Dut, int NCH>
void scenario_route_and_skid_backpressure() {
    static_assert(NCH >= 2, "this scenario needs two channels");
    Bench<Dut, NCH> b;
    std::mt19937 rng(0x5F1177u);

    // Channel 0 refuses everything from here on.
    b.wait_mask = 1u;
    const uint32_t a0 = line_addr(0, 0, NCH);
    b.issue_read(a0);
    // The command reaches channel 0's slot and stands there, refused.
    for (int i = 0; i < 6; i++) b.tick();
    CHECK((b.last.read_bits & 1u) == 1u);
    CHECK(b.ch_cmds[0] == 0u);

    // A request bound for channel 1 is accepted immediately: the stalled
    // channel decouples.
    const uint32_t a1 = line_addr(1, 0, NCH);
    b.set_read(a1);
    b.tick();
    CHECK(b.last.accepted);
    b.issue_order.push_back(a1);
    b.up_cmds_accepted++;
    b.clear_cmd();

    // A SECOND request to channel 0 is taken at the face at once — the stop
    // is low, and a beat presented while it is low is always taken — but its
    // channel has no room, so it parks in the input skid. The refusal is
    // exactly the skid's, since the write counter is at zero.
    const uint32_t a0b = line_addr(0, 1, NCH);
    b.set_read(a0b);
    b.tick();
    CHECK(b.last.accepted);
    CHECK_FALSE(b.last.up_wait);
    b.issue_order.push_back(a0b);
    b.up_cmds_accepted++;
    // From the next cycle `up_waitrequest` stands for as long as channel 0
    // stalls, and it refuses a THIRD request bound for the IDLE channel 1:
    // the parked beat is admitted before any live beat, so nothing is
    // admitted past it — channel 1 stays empty throughout.
    const uint32_t a1b = line_addr(1, 1, NCH);
    b.set_read(a1b);
    for (int i = 0; i < 24; i++) {
        b.tick();
        CHECK_FALSE(b.last.accepted);
        CHECK(b.last.up_wait);
        CHECK((b.last.read_bits & 2u) == 0u);
    }
    CHECK(b.ch_cmds[0] == 0u);
    // Releasing the channel at cycle R takes the standing command downstream
    // at R and admits the parked one into the freed slot on that same cycle;
    // the stop falls at R+1, and the held third request is taken at R+1.
    b.wait_mask = 0;
    b.tick();
    CHECK_FALSE(b.last.accepted);
    CHECK(b.last.up_wait);
    CHECK(b.ch_cmds[0] == 1u);
    b.tick();
    CHECK(b.last.accepted);
    CHECK_FALSE(b.last.up_wait);
    CHECK((b.last.read_bits & 1u) == 1u);
    b.issue_order.push_back(a1b);
    b.up_cmds_accepted++;
    b.clear_cmd();

    // A write burst to a third channel while another stalls: the burst's beats
    // must reach ITS channel contiguously, and the per-cycle checks above prove
    // the held beats never change.
    const int wch = (NCH > 2) ? 2 : 1;
    b.wait_mask = 1u << ((wch + 1) % NCH);
    b.issue_write(make_write(rng, line_addr(wch, 3, NCH)));
    b.wait_mask = 0;

    b.quiesce(4000);
    CHECK(b.dut.idle == 1);
    CHECK(b.issue_order.empty());
    CHECK(b.presented_beats == 4u * static_cast<uint64_t>(kBeats));
    // Conservation: every accepted upstream command left on exactly one
    // channel, and every enabled byte reached the channel its address named.
    uint64_t down = 0;
    for (int c = 0; c < NCH; c++) down += b.ch_cmds[c];
    CHECK(down == b.up_cmds_accepted);
    CHECK(b.seen_mem == b.want_mem);
}

// =========================================================================
// Scenario 5 — the write-admission gate at its bound
//
// §6.8's counting rule, as four separate claims:
//   (a) the count is of ADMISSIONS, so MAX_OUTSTANDING_WR whole bursts are
//       admitted before anything is held — a counter that counted every beat
//       would hold the fifth;
//   (b) READS ARE UNAFFECTED — the gate is a write-admission gate, and a read
//       offered with the counter AT the bound is taken and returned normally.
//       This is the arm the smoke sweep does not check;
//   (c) at the bound a NEW burst's beat 0 is taken at the face (the stop is
//       REGISTERED and low) but not admitted: it parks in the input skid,
//       uncounted, and from the next cycle the stop stands against beat 1 for
//       as long as completions are withheld, with `idle` low throughout;
//   (d) a burst already streaming is never refused by the gate: an Avalon burst
//       cannot be abandoned, so beats 1..3 of the burst admitted AT the bound
//       must be taken — beat 1 the cycle the stop falls, the rest one per
//       cycle behind it.
// =========================================================================
template <typename Dut, int NCH>
void scenario_write_gate_bound() {
    Bench<Dut, NCH> b;
    std::mt19937 rng(0xA11CEu);

    // (a) Sixteen whole bursts, completions withheld, none of them held by the
    // gate: the counter counts admissions, one per burst.
    for (uint32_t i = 0; i < kMaxOutstandingWr; i++) {
        b.issue_write(make_write(rng, line_addr(static_cast<int>(i) % NCH,
                                                i, NCH)));
    }
    CHECK(b.sh_wr_cnt == kMaxOutstandingWr);
    CHECK(b.dut.idle == 0);

    // (b) READS ARE UNAFFECTED. With the counter standing AT the bound, a read
    // offered on the very next cycle is taken at once and returns in full: the
    // gate is a WRITE-admission gate, and a splitter that stalled the port
    // whenever the counter was full would starve every miss behind a channel
    // that is slow to complete. (The read is offered BEFORE the blocked write
    // rather than during it: an Avalon master may not withdraw a command it has
    // offered, so the two must not overlap at this face.)
    const uint32_t rd_addr = line_addr(0, 50, NCH);
    b.set_read(rd_addr);
    b.tick();
    CHECK(b.last.accepted);
    b.issue_order.push_back(rd_addr);
    b.up_cmds_accepted++;
    b.clear_cmd();
    for (int i = 0; i < 200 && b.presented_beats < static_cast<uint64_t>(kBeats);
         i++) {
        b.service_reads();
        b.tick();
    }
    CHECK(b.presented_beats == static_cast<uint64_t>(kBeats));
    CHECK(b.issue_order.empty());
    CHECK(b.sh_wr_cnt == kMaxOutstandingWr);

    // (c) The next burst's FIRST beat is taken at the face — the stop is low —
    // but the gate refuses to admit it, so it parks in the input skid and the
    // counter does not move. The refusal is the gate's: every channel is idle
    // and every slot empty, so there is no skid excuse. From the next cycle
    // the stop stands against beat 1, which the master now holds, for as long
    // as completions are withheld; nothing reaches a channel meanwhile.
    const WriteRec blocked = make_write(rng, line_addr(0, 99, NCH));
    b.set_write_beat(blocked, 0);
    b.tick();
    REQUIRE(b.last.accepted);
    REQUIRE_FALSE(b.last.up_wait);
    b.note_written(blocked, 0);
    b.up_cmds_accepted++;
    CHECK(b.sh_wr_cnt == kMaxOutstandingWr);
    b.set_write_beat(blocked, 1);
    for (int i = 0; i < 40; i++) {
        b.tick();
        REQUIRE_FALSE(b.last.accepted);
        REQUIRE(b.last.up_wait);
        REQUIRE_FALSE(b.last.idle);
        REQUIRE(b.last.write_bits == 0u);
    }
    CHECK(b.sh_wr_cnt == kMaxOutstandingWr);

    // Releasing ONE completion at cycle P drops the count to MAX-1 at P's
    // edge (the counter is registered, so the parked beat 0 is still held at
    // P); beat 0 is admitted from the input skid at P+1 and counted, back at
    // the bound; the stop falls at P+2 and beat 1 is taken then, with beat 0
    // standing on its channel.
    int completed = -1;
    for (int c = 0; c < NCH && completed < 0; c++) {
        if (b.wr_owed[c] != 0u) completed = c;
    }
    REQUIRE(completed >= 0);
    b.complete_write(completed);
    b.tick();
    REQUIRE_FALSE(b.last.accepted);
    REQUIRE(b.last.up_wait);
    b.tick();
    REQUIRE_FALSE(b.last.accepted);
    REQUIRE(b.last.up_wait);
    b.tick();
    REQUIRE(b.last.accepted);
    REQUIRE_FALSE(b.last.up_wait);
    REQUIRE((b.last.write_bits & 1u) == 1u);
    b.note_written(blocked, 1);
    b.up_cmds_accepted++;
    CHECK(b.sh_wr_cnt == kMaxOutstandingWr);

    // (d) The rest of the burst goes through with the counter AT the bound, one
    // beat per cycle: a gate that tested the counter without the beat-0 term
    // would deadlock here.
    for (int beat = 2; beat < kBeats; beat++) {
        b.set_write_beat(blocked, beat);
        b.tick();
        REQUIRE(b.last.accepted);
        b.note_written(blocked, beat);
        b.up_cmds_accepted++;
    }
    b.clear_cmd();

    b.quiesce(8000);
    CHECK(b.dut.idle == 1);
    CHECK(b.seen_mem == b.want_mem);
}

// =========================================================================
// Scenario 6 — the guaranteed-accept worst case (the QUEUE SIZING argument)
//
// The header's sizing claim: "the worst case for one channel's beat FIFO is
// EVERY outstanding read landing on that channel while an older ticket waits
// elsewhere". This is that case, exactly: one read to a channel whose slave
// withholds, then MAX_READ_IDS-1 reads to one other channel, ALL of whose beats
// come back — all buffered in one FIFO with nothing popped — and then the
// release. No beat may be lost and issue order must survive it.
// =========================================================================
template <typename Dut, int NCH>
void scenario_worst_case_fill() {
    static_assert(NCH >= 2, "this scenario needs two channels");
    Bench<Dut, NCH> b;
    const uint32_t held = line_addr(0, 0, NCH);
    b.issue_read(held);
    std::vector<uint32_t> fast;
    for (uint32_t i = 1; i < kMaxReadIds; i++) {
        const uint32_t a = line_addr(1, i, NCH);
        fast.push_back(a);
        b.issue_read(a);
    }
    CHECK(b.issue_order.size() == static_cast<size_t>(kMaxReadIds));
    for (int i = 0; i < 40
         && b.ch_reads[1].size() < static_cast<size_t>(kMaxReadIds - 1); i++) {
        b.tick();
    }
    REQUIRE(b.ch_reads[1].size() == static_cast<size_t>(kMaxReadIds - 1));

    // Every beat of every younger read returns while the head ticket pends:
    // all into one FIFO, none of which may be presented.
    const int younger_beats = static_cast<int>(kMaxReadIds - 1) * kBeats;
    for (int i = 0; i < younger_beats; i++) {
        b.return_beat(1);
        b.tick();
        REQUIRE_FALSE(b.last.rdv);
    }
    for (int i = 0; i < 16; i++) {
        b.tick();
        REQUIRE_FALSE(b.last.rdv);
    }
    CHECK(b.presented_beats == 0u);
    CHECK_FALSE(b.last.idle);

    // Release the head. Every beat of every read is presented, in issue order,
    // and the buffered ones come out back to back once the head's line is done.
    for (int i = 0; i < kBeats; i++) {
        b.return_beat(0);
        b.tick();
    }
    const uint64_t want = kMaxReadIds * static_cast<uint64_t>(kBeats);
    for (int i = 0; i < 400 && b.presented_beats < want; i++) b.tick();
    CHECK(b.presented_beats == want);
    CHECK(b.issue_order.empty());
    CHECK(b.exp_beat == 0u);
    b.quiesce(2000);
    CHECK(b.dut.idle == 1);
}

// =========================================================================
// Scenario 7 — a randomized cross-channel storm
//
// Seeded, deterministic, and legal by construction: interleaved reads and
// writes across every channel, per-channel `waitrequest` storms, skewed and
// randomized return latencies, randomized completion delays. Every standing
// per-cycle check above rides all of it — issue order, routing, conservation,
// the backward wire, and `idle` — which is the input space no directed
// scenario reaches.
// =========================================================================
template <typename Dut, int NCH>
void scenario_random_storm(uint32_t seed, int cycles) {
    Bench<Dut, NCH> b;
    std::mt19937 rng(seed);

    // The upstream master's state: what it is presenting and how far into a
    // burst it is. The master holds a refused command, and never interleaves a
    // command into a burst — the unit's by-construction legalities.
    int burst_beat = 0;
    WriteRec cur;
    bool offering = false;
    bool offering_read = false;
    uint32_t read_addr = 0;
    uint64_t writes_started = 0;
    // Reachability, not an obligation: the §6.8 decrement is a POPCOUNT over
    // the C completion wires precisely because pulses may coincide, so the run
    // has to actually produce a cycle where they do.
    uint64_t multi_completion_cycles = 0;

    // One accepted upstream beat, whichever kind it was.
    auto step_accept = [&]() {
        if (offering_read) {
            b.issue_order.push_back(read_addr);
            b.up_cmds_accepted++;
            offering = false;
            b.clear_cmd();
            return;
        }
        b.note_written(cur, burst_beat);
        b.up_cmds_accepted++;
        if (burst_beat == 0) writes_started++;
        burst_beat++;
        if (burst_beat == kBeats) {
            offering = false;
            b.clear_cmd();
        } else {
            b.set_write_beat(cur, burst_beat);
        }
    };

    b.pre_tick = [&]() {
        // Per-channel stall storm.
        uint32_t wm = 0;
        for (int c = 0; c < NCH; c++) {
            if ((rng() % 100u) < (15u + 10u * static_cast<uint32_t>(c))) {
                wm |= 1u << c;
            }
        }
        b.wait_mask = wm;
        // Skewed returns: channel c returns with a probability of its own, so a
        // younger read on a fast channel routinely overtakes an older one.
        for (int c = 0; c < NCH; c++) {
            if (b.can_return(c) && (rng() % 100u) < (60u - 12u * static_cast<uint32_t>(c))) {
                b.return_beat(c);
            }
            if (b.wr_owed[c] != 0u && (rng() % 100u) < 35u) b.complete_write(c);
        }
        uint32_t pulses = 0;
        for (int c = 0; c < NCH; c++) {
            if (((b.wc_mask >> c) & 1u) != 0u) pulses++;
        }
        if (pulses > 1u) multi_completion_cycles++;
    };

    for (int i = 0; i < cycles; i++) {
        if (!offering) {
            // Choose the next command. A read only when the outstanding
            // population is below §5.3.4's ceiling.
            const bool want_read = (rng() % 100u) < 55u
                                   && b.issue_order.size() + 1u < static_cast<size_t>(kMaxReadIds);
            const int ch = static_cast<int>(rng() % static_cast<uint32_t>(NCH));
            const uint32_t idx = rng() % 64u;
            if (want_read) {
                read_addr = line_addr(ch, idx, NCH);
                b.set_read(read_addr);
                offering = true;
                offering_read = true;
            } else {
                cur = make_write(rng, line_addr(ch, idx, NCH));
                burst_beat = 0;
                b.set_write_beat(cur, 0);
                offering = true;
                offering_read = false;
            }
        }
        b.tick();
        // A refused command is HELD: the master may not withdraw what it has
        // offered, and a burst is never abandoned part-way.
        if (!b.last.accepted) continue;
        step_accept();
    }
    // Whatever is still on the wire is seen through to acceptance before the
    // face is released, for the same reason.
    for (int guard = 0; guard < 200000 && offering; guard++) {
        b.tick();
        if (!b.last.accepted) continue;
        step_accept();
    }
    REQUIRE_FALSE(offering);
    b.quiesce(20000);

    CHECK(b.dut.idle == 1);
    CHECK(b.issue_order.empty());
    CHECK(b.exp_beat == 0u);
    CHECK(b.seen_mem == b.want_mem);
    uint64_t down = 0;
    for (int c = 0; c < NCH; c++) down += b.ch_cmds[c];
    CHECK(down == b.up_cmds_accepted);
    // The stimulus actually exercised both directions and the reorder core.
    CHECK(b.presented_beats > 0u);
    CHECK(writes_started > 0u);
    if (NCH > 1) CHECK(multi_completion_cycles > 0u);
}

}  // namespace splitter_tb
