// tb_butterfly_net — smoke coverage for rtl/common/butterfly_net.sv, the
// 4-stage 2:1 routing network the scratchpad's two datapaths are built from.
//
// The reference is the module's stated stage semantics, restated here as
// arithmetic over positions rather than as a second netlist:
//
//   XOR(v)              out[p] = in[p ^ (v << k)]
//   FORCE(v), MERGE=0   out[p] = in[(p & ~(1<<k)) | (v << k)]
//   FORCE(v), MERGE=1   the receiving half (p's bit k == v) takes the HI
//                       source if valid, else the LO source; the other half
//                       emits valid = 0.
//
// THE STAGE-ORDER CASE IS THE POINT OF THIS SUITE. Merge stages prefer their
// HI source and the stages run LOW position bit first, and those two
// conventions together are what makes a chain of forced stages deliver the
// HIGHEST-INDEXED valid source — the duplicate-store winner the functional model defines.
// The two-forced-bit vector below has its valid sources at forced-bit patterns
// 01 and 10 with everything else equal: hi-first steering under a HIGH-bit-first
// stage order would deliver the 01-side source, so that one vector separates
// the shipped convention from its mirror image. Everything else here would pass
// under either.
//
// Both parameterizations of the module are instantiated in this one binary
// (the read network's 32-bit duplicating form and the write network's 42-bit
// merging form), because the semantics differ by parameter and a suite that
// checked one would say nothing about the other.
//
// TWO MORE instances are those same two forms at the register rows the
// scratchpad runs them at — the write side's INPUT rank plus one cut after
// stage 2, the read side's single cut after stage 1 — and their whole claim is
// EQUIVALENCE: a pipelined network must deliver, INPUT_REG +
// $countones(PIPE_MASK) cycles later, exactly what the combinational one
// delivers for the same inputs, including when the controls change between
// back-to-back vectors, which is the travel-with-payload property the rows rest
// on. Both are checked, because the two forms differ in merge semantics and in
// row count and a claim about one says nothing about the other.
//
// The write form is where INPUT_REG is exercised: one input rank and ONE cut,
// at a total latency of 2. That pins the input rank as a rank — a network that
// ignored INPUT_REG would deliver a cycle early, one that spent two would
// deliver a cycle late — and the vector-by-vector comparison pins that it
// changes nothing else.
#include "catch.hpp"

#include "Vbutterfly_net_read.h"
#include "Vbutterfly_net_read_p.h"
#include "Vbutterfly_net_write.h"
#include "Vbutterfly_net_write_p.h"
#include "verilated.h"

#include "smem_tb_common.h"

#include <array>
#include <cstdint>

namespace {

using smem_tb::get_field;
using smem_tb::set_field;

constexpr int kPos = 16;           // smem_pkg::BANKS
constexpr int kStages = 4;         // smem_pkg::NET_STAGES
constexpr int kRecW = 42;          // {valid, row[8:0], data[31:0]}
constexpr int kRecRowLsb = 32;
constexpr int kRecRowW = 9;        // smem_pkg::BANK_ROW_W
constexpr int kRecValidBit = 41;
constexpr uint32_t kCtrlMask = (1u << kStages) - 1u;
constexpr uint32_t kPosU = static_cast<uint32_t>(kPos);

// One write-network record, in the packing smem_pkg declares.
struct Rec {
    bool valid = false;
    uint32_t row = 0;
    uint32_t data = 0;

    bool operator==(const Rec& other) const {
        // An invalid record's payload is explicitly don't-care, so only the
        // valid bit is compared there.
        if (valid != other.valid) return false;
        if (!valid) return true;
        return row == other.row && data == other.data;
    }
};

// ---------------------------------------------------------------------------
// The read (duplicating) instance
// ---------------------------------------------------------------------------
std::array<uint32_t, kPos> route_read(const std::array<uint32_t, kPos>& in,
                                      uint32_t mode, uint32_t value) {
    Vbutterfly_net_read dut;
    for (int p = 0; p < kPos; p++) {
        set_field(&dut.in_data[0], p * 32, 32, in[static_cast<size_t>(p)]);
    }
    dut.ctrl_mode = static_cast<uint8_t>(mode);
    dut.ctrl_value = static_cast<uint8_t>(value);
    dut.eval();
    std::array<uint32_t, kPos> out{};
    for (int p = 0; p < kPos; p++) {
        out[static_cast<size_t>(p)] = get_field(&dut.out_data[0], p * 32, 32);
    }
    return out;
}

// ---------------------------------------------------------------------------
// The write (merging) instance
// ---------------------------------------------------------------------------
std::array<Rec, kPos> route_write(const std::array<Rec, kPos>& in,
                                  uint32_t mode, uint32_t value) {
    Vbutterfly_net_write dut;
    for (int p = 0; p < kPos; p++) {
        const Rec& r = in[static_cast<size_t>(p)];
        const int base = p * kRecW;
        set_field(&dut.in_data[0], base, 32, r.data);
        set_field(&dut.in_data[0], base + kRecRowLsb, kRecRowW, r.row);
        set_field(&dut.in_data[0], base + kRecValidBit, 1, r.valid ? 1u : 0u);
    }
    dut.ctrl_mode = static_cast<uint8_t>(mode);
    dut.ctrl_value = static_cast<uint8_t>(value);
    dut.eval();
    std::array<Rec, kPos> out{};
    for (int p = 0; p < kPos; p++) {
        const int base = p * kRecW;
        Rec& r = out[static_cast<size_t>(p)];
        r.data = get_field(&dut.out_data[0], base, 32);
        r.row = get_field(&dut.out_data[0], base + kRecRowLsb, kRecRowW);
        r.valid = get_field(&dut.out_data[0], base + kRecValidBit, 1) != 0u;
    }
    return out;
}

// The merge rule as a set operation: output position p draws from every source
// that agrees with p on the XOR-mode bits (a forced bit leaves its source bit
// free), and the winner is the highest-indexed VALID member of that set.
Rec expected_merge(const std::array<Rec, kPos>& in, int p, uint32_t mode,
                   uint32_t value) {
    Rec winner;
    for (int s = 0; s < kPos; s++) {
        bool member = true;
        for (int k = 0; k < kStages; k++) {
            const int pbit = (p >> k) & 1;
            const int sbit = (s >> k) & 1;
            const int vbit = static_cast<int>((value >> k) & 1u);
            if (((mode >> k) & 1u) != 0u) {
                if (pbit != vbit) member = false;    // p is not a receiver
            } else if (sbit != (pbit ^ vbit)) {
                member = false;
            }
        }
        if (member && in[static_cast<size_t>(s)].valid) {
            winner = in[static_cast<size_t>(s)];     // ascending: last wins
        }
    }
    return winner;
}

// ---------------------------------------------------------------------------
// The piped write instance (INPUT_REG = 1 plus PIPE_MASK = 0b0100: an input
// rank and one cut after stage 2)
// ---------------------------------------------------------------------------
constexpr int kPipeLatency = 2;    // INPUT_REG + $countones(PIPE_MASK)

class PipedWrite {
public:
    Vbutterfly_net_write_p dut;

    PipedWrite() {
        dut.clk = 0;
        drive(std::array<Rec, kPos>{}, 0u, 0u);
        // The register rows carry no reset by design, so the pipe is flushed
        // with known vectors rather than reset into a known state.
        for (int i = 0; i < kPipeLatency + 1; i++) tick();
    }

    // Presents one vector and its controls for the cycle about to be clocked.
    void drive(const std::array<Rec, kPos>& in, uint32_t mode, uint32_t value) {
        for (int p = 0; p < kPos; p++) {
            const Rec& r = in[static_cast<size_t>(p)];
            const int base = p * kRecW;
            set_field(&dut.in_data[0], base, 32, r.data);
            set_field(&dut.in_data[0], base + kRecRowLsb, kRecRowW, r.row);
            set_field(&dut.in_data[0], base + kRecValidBit, 1, r.valid ? 1u : 0u);
        }
        dut.ctrl_mode = static_cast<uint8_t>(mode);
        dut.ctrl_value = static_cast<uint8_t>(value);
        dut.eval();
    }

    void tick() {
        dut.clk = 1;
        dut.eval();
        dut.clk = 0;
        dut.eval();
    }

    std::array<Rec, kPos> out() {
        std::array<Rec, kPos> got{};
        for (int p = 0; p < kPos; p++) {
            const int base = p * kRecW;
            Rec& r = got[static_cast<size_t>(p)];
            r.data = get_field(&dut.out_data[0], base, 32);
            r.row = get_field(&dut.out_data[0], base + kRecRowLsb, kRecRowW);
            r.valid = get_field(&dut.out_data[0], base + kRecValidBit, 1) != 0u;
        }
        return got;
    }
};

// ---------------------------------------------------------------------------
// The piped read instance (PIPE_MASK = 0b0010: one cut, after stage 1)
// ---------------------------------------------------------------------------
constexpr int kReadPipeLatency = 1;    // INPUT_REG(0) + $countones(PIPE_MASK)

class PipedRead {
public:
    Vbutterfly_net_read_p dut;

    PipedRead() {
        dut.clk = 0;
        drive(std::array<uint32_t, kPos>{}, 0u, 0u);
        // The cut row carries no reset by design, so the pipe is flushed with
        // known vectors rather than reset into a known state.
        for (int i = 0; i < kReadPipeLatency + 1; i++) tick();
    }

    void drive(const std::array<uint32_t, kPos>& in, uint32_t mode,
               uint32_t value) {
        for (int p = 0; p < kPos; p++) {
            set_field(&dut.in_data[0], p * 32, 32, in[static_cast<size_t>(p)]);
        }
        dut.ctrl_mode = static_cast<uint8_t>(mode);
        dut.ctrl_value = static_cast<uint8_t>(value);
        dut.eval();
    }

    void tick() {
        dut.clk = 1;
        dut.eval();
        dut.clk = 0;
        dut.eval();
    }

    std::array<uint32_t, kPos> out() {
        std::array<uint32_t, kPos> got{};
        for (int p = 0; p < kPos; p++) {
            got[static_cast<size_t>(p)] = get_field(&dut.out_data[0], p * 32, 32);
        }
        return got;
    }
};

Rec rec(int p) {
    Rec r;
    r.valid = true;
    r.row = static_cast<uint32_t>(0x10 + p) & ((1u << kRecRowW) - 1u);
    r.data = 0xD0000000u | static_cast<uint32_t>(p);
    return r;
}

}  // namespace

// ===========================================================================
// XOR mode: a permutation, out[p] = in[p ^ V]
// ===========================================================================
TEST_CASE("ButterflyNet: an all-XOR network permutes by the value vector",
          "[rtl][butterfly]") {
    std::array<uint32_t, kPos> in{};
    for (int p = 0; p < kPos; p++) {
        in[static_cast<size_t>(p)] = 0xA0000000u | static_cast<uint32_t>(p);
    }
    for (uint32_t v = 0; v < kPosU; v++) {
        const auto out = route_read(in, 0u, v);
        for (int p = 0; p < kPos; p++) {
            const int src = p ^ static_cast<int>(v);
            INFO("value " << v << " position " << p);
            REQUIRE(out[static_cast<size_t>(p)] ==
                    in[static_cast<size_t>(src)]);
            REQUIRE(src == static_cast<int>(
                               smem_tb::smem_routed_bank(static_cast<uint32_t>(p),
                                                          0u, v, kStages)));
        }
    }
}

// ===========================================================================
// Force mode, MERGE = 0: duplication
// ===========================================================================
TEST_CASE("ButterflyNet: an all-forced network broadcasts one source",
          "[rtl][butterfly]") {
    std::array<uint32_t, kPos> in{};
    for (int p = 0; p < kPos; p++) {
        in[static_cast<size_t>(p)] = 0xB0000000u | static_cast<uint32_t>(p);
    }
    for (uint32_t v = 0; v < kPosU; v++) {
        const auto out = route_read(in, kCtrlMask, v);
        for (int p = 0; p < kPos; p++) {
            INFO("value " << v << " position " << p);
            REQUIRE(out[static_cast<size_t>(p)] ==
                    in[static_cast<size_t>(v)]);
        }
    }
}

TEST_CASE("ButterflyNet: mixed stages force their own bit and XOR the rest",
          "[rtl][butterfly]") {
    std::array<uint32_t, kPos> in{};
    for (int p = 0; p < kPos; p++) {
        in[static_cast<size_t>(p)] = 0xC0000000u | static_cast<uint32_t>(p);
    }
    for (uint32_t mode = 0; mode < kPosU; mode++) {
        for (uint32_t value = 0; value < kPosU; value++) {
            const auto out = route_read(in, mode, value);
            for (int p = 0; p < kPos; p++) {
                const int src = static_cast<int>(smem_tb::smem_routed_bank(
                    static_cast<uint32_t>(p), mode, value, kStages));
                INFO("mode " << mode << " value " << value << " position " << p);
                REQUIRE(out[static_cast<size_t>(p)] ==
                        in[static_cast<size_t>(src)]);
            }
        }
    }
}

// ===========================================================================
// Force mode, MERGE = 1: the winner rule and the stage order that carries it
// ===========================================================================
TEST_CASE("ButterflyNet: a merging network delivers the highest valid source",
          "[rtl][butterfly]") {
    // Every source valid, every stage forced: one destination group of kPos,
    // and the top position must win it.
    std::array<Rec, kPos> in{};
    for (int p = 0; p < kPos; p++) in[static_cast<size_t>(p)] = rec(p);
    for (uint32_t v = 0; v < kPosU; v++) {
        const auto out = route_write(in, kCtrlMask, v);
        for (int p = 0; p < kPos; p++) {
            const Rec want = expected_merge(in, p, kCtrlMask, v);
            INFO("value " << v << " position " << p);
            REQUIRE(out[static_cast<size_t>(p)] == want);
        }
        REQUIRE(out[static_cast<size_t>(v)] == rec(kPos - 1));
    }
}

TEST_CASE("ButterflyNet: two forced bits pick the high-bit side, not the low",
          "[rtl][butterfly]") {
    // Forced bits 0 and 3, everything else XOR with value 0, so the merge
    // group of destination 0 is {0, 1, 8, 9}. Exactly two of them are valid,
    // at forced-bit patterns 01 (source 1) and 10 (source 8).
    //
    // The winner must be source 8: the merge prefers its HI input and the
    // stages run low bit first, so the LAST forced stage — bit 3 — decides.
    // A hi-first pick under a high-bit-first stage order would deliver source
    // 1, and this vector is the one that tells them apart.
    const uint32_t mode = (1u << 0) | (1u << 3);
    std::array<Rec, kPos> in{};
    in[1] = rec(1);
    in[8] = rec(8);
    const auto out = route_write(in, mode, 0u);
    REQUIRE(out[0] == rec(8));
    // The forced bits also say WHERE the group lands: only positions with
    // bit 0 and bit 3 clear receive at all, and every other position of the
    // group emits an invalid record rather than a stale payload.
    REQUIRE(!out[1].valid);
    REQUIRE(!out[8].valid);
    REQUIRE(!out[9].valid);
    for (int p = 0; p < kPos; p++) {
        const Rec want = expected_merge(in, p, mode, 0u);
        INFO("position " << p);
        REQUIRE(out[static_cast<size_t>(p)] == want);
    }

    // The same group with only the LOW-side source valid: validity, not
    // position, is what steers when the high side has nothing to give.
    std::array<Rec, kPos> low_only{};
    low_only[1] = rec(1);
    const auto out_low = route_write(low_only, mode, 0u);
    REQUIRE(out_low[0] == rec(1));
    REQUIRE(!out_low[9].valid);
}

TEST_CASE("ButterflyNet: a group with no valid source delivers no valid record",
          "[rtl][butterfly]") {
    std::array<Rec, kPos> in{};              // every record invalid
    const auto out = route_write(in, kCtrlMask, 3u);
    for (int p = 0; p < kPos; p++) {
        INFO("position " << p);
        REQUIRE(!out[static_cast<size_t>(p)].valid);
    }

    // And with a single valid source in an otherwise empty network: exactly
    // the destinations of its group become valid, and no others.
    std::array<Rec, kPos> one{};
    one[7] = rec(7);
    const auto out_one = route_write(one, 0u, 5u);   // all-XOR: a permutation
    for (int p = 0; p < kPos; p++) {
        const bool want_valid = (p == (7 ^ 5));
        INFO("position " << p);
        REQUIRE(out_one[static_cast<size_t>(p)].valid == want_valid);
        if (want_valid) REQUIRE(out_one[static_cast<size_t>(p)] == rec(7));
    }
}

// ===========================================================================
// The register rows: the same routing, two cycles later, controls travelling
// along
// ===========================================================================
TEST_CASE("ButterflyNet: a pipelined network matches the combinational one "
          "at its latency",
          "[rtl][butterfly]") {
    smem_tb::SmemTbRng rng(0x5EEDB017u);
    PipedWrite piped;

    // Random record vectors under random controls, one per cycle, each read
    // back kPipeLatency cycles later and compared against the COMBINATIONAL
    // instance's answer for that same vector. The vectors are driven back to
    // back with the controls changing every cycle, so at any instant three
    // different control settings are live inside the pipe at once — one of them
    // held in the INPUT rank, which carries the full control set because no
    // stage has consumed any of it yet: an output that matched its own input's
    // controls could not have read them off the input port.
    constexpr int kVectors = 24;
    std::array<std::array<Rec, kPos>, kVectors> vectors{};
    std::array<uint32_t, kVectors> modes{};
    std::array<uint32_t, kVectors> values{};

    for (int v = 0; v < kVectors; v++) {
        for (int p = 0; p < kPos; p++) {
            const uint32_t r = rng();
            Rec& slot = vectors[static_cast<size_t>(v)][static_cast<size_t>(p)];
            slot.valid = (r & 1u) != 0u;
            slot.row = (r >> 8) & ((1u << kRecRowW) - 1u);
            slot.data = rng();
        }
        modes[static_cast<size_t>(v)] = rng() & kCtrlMask;
        values[static_cast<size_t>(v)] = rng() & kCtrlMask;
    }
    // Two adjacent vectors that differ ONLY in their controls: the pair that
    // separates travel-with-payload from a network that steers whatever is on
    // its control port when the payload arrives at the far end.
    vectors[5] = vectors[4];
    modes[5] = modes[4] ^ kCtrlMask;
    values[5] = values[4] ^ kCtrlMask;

    // The hardware convention, restated: a vector PRESENTED during cycle c is
    // on the output during cycle c + kPipeLatency.
    for (int c = 0; c < kVectors + kPipeLatency; c++) {
        if (c < kVectors) {
            piped.drive(vectors[static_cast<size_t>(c)],
                        modes[static_cast<size_t>(c)],
                        values[static_cast<size_t>(c)]);
        } else {
            piped.drive(std::array<Rec, kPos>{}, 0u, 0u);
        }

        const int landed = c - kPipeLatency;
        if (landed >= 0) {
            const auto got = piped.out();
            const auto want = route_write(vectors[static_cast<size_t>(landed)],
                                          modes[static_cast<size_t>(landed)],
                                          values[static_cast<size_t>(landed)]);
            for (int p = 0; p < kPos; p++) {
                INFO("vector " << landed
                     << " mode " << modes[static_cast<size_t>(landed)]
                     << " value " << values[static_cast<size_t>(landed)]
                     << " position " << p);
                REQUIRE(got[static_cast<size_t>(p)] ==
                        want[static_cast<size_t>(p)]);
            }
        }
        piped.tick();
    }
}

TEST_CASE("ButterflyNet: a cut DUPLICATING network matches the uncut one",
          "[rtl][butterfly]") {
    smem_tb::SmemTbRng rng(0x5EEDD09Eu);
    PipedRead piped;

    // The read form's claim is the same as the write form's and needs its own
    // vectors: a duplicating stage collapses two destinations onto one SOURCE
    // rather than merging two sources onto one destination, so nothing about
    // the merge equivalence carries over. It also carries NO input rank, which
    // is the other half of the parameter's claim — a network built at
    // INPUT_REG = 0 must still deliver at its cut count alone. Back-to-back
    // random vectors with the controls changing every cycle, each compared one
    // cycle later against the uncut instance's combinational answer for that
    // same vector.
    constexpr int kVectors = 24;
    std::array<std::array<uint32_t, kPos>, kVectors> vectors{};
    std::array<uint32_t, kVectors> modes{};
    std::array<uint32_t, kVectors> values{};

    for (int v = 0; v < kVectors; v++) {
        for (int p = 0; p < kPos; p++) {
            vectors[static_cast<size_t>(v)][static_cast<size_t>(p)] = rng();
        }
        modes[static_cast<size_t>(v)] = rng() & kCtrlMask;
        values[static_cast<size_t>(v)] = rng() & kCtrlMask;
    }
    // Two adjacent vectors that differ ONLY in their controls, and the
    // all-forced broadcast the slow load path actually runs: a network reading
    // its control port at the far end would deliver the successor's elected
    // bank to the predecessor's lanes, which is the scratchpad's exact hazard.
    vectors[5] = vectors[4];
    modes[5] = kCtrlMask;
    values[5] = (values[4] ^ kCtrlMask) & kCtrlMask;
    modes[4] = kCtrlMask;

    for (int c = 0; c < kVectors + kReadPipeLatency; c++) {
        if (c < kVectors) {
            piped.drive(vectors[static_cast<size_t>(c)],
                        modes[static_cast<size_t>(c)],
                        values[static_cast<size_t>(c)]);
        } else {
            piped.drive(std::array<uint32_t, kPos>{}, 0u, 0u);
        }

        const int landed = c - kReadPipeLatency;
        if (landed >= 0) {
            const auto got = piped.out();
            const auto want = route_read(vectors[static_cast<size_t>(landed)],
                                         modes[static_cast<size_t>(landed)],
                                         values[static_cast<size_t>(landed)]);
            for (int p = 0; p < kPos; p++) {
                INFO("vector " << landed
                     << " mode " << modes[static_cast<size_t>(landed)]
                     << " value " << values[static_cast<size_t>(landed)]
                     << " position " << p);
                REQUIRE(got[static_cast<size_t>(p)] ==
                        want[static_cast<size_t>(p)]);
            }
        }
        piped.tick();
    }
}

TEST_CASE("ButterflyNet: the merging network matches the winner rule "
          "over mixed controls",
          "[rtl][butterfly]") {
    // A sweep over every (mode, value) with a partial validity pattern: the
    // shape a fast store takes when inactive and out-of-range lanes have had
    // their records invalidated.
    std::array<Rec, kPos> in{};
    for (int p = 0; p < kPos; p++) {
        if ((p % 3) != 0) in[static_cast<size_t>(p)] = rec(p);
    }
    for (uint32_t mode = 0; mode < kPosU; mode++) {
        for (uint32_t value = 0; value < kPosU; value++) {
            const auto out = route_write(in, mode, value);
            for (int p = 0; p < kPos; p++) {
                const Rec want = expected_merge(in, p, mode, value);
                INFO("mode " << mode << " value " << value << " position " << p);
                REQUIRE(out[static_cast<size_t>(p)] == want);
            }
        }
    }
}
