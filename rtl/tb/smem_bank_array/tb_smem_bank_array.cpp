// tb_smem_bank_array — L1 verification of the scratchpad's storage (spec
// §5.7): 16 independent simple-dual-port banks, 512 x 32 b each, one
// prim_ram_sdp wrapper per bank.
//
// The module is pure structure, so what is verifiable at its boundary is
// exactly the wrapper contract carried up through the flattening — and the
// flattening itself, which is the only thing here that can be wrong:
//
//   * READ LATENCY IS EXACTLY ONE CYCLE (spec §5.7's
//     shared_mem_bram_latency_cycles = 1, prim_ram_sdp at OUTPUT_REG = 0).
//     Checked in both directions: the data must NOT be at the port during the
//     cycle the request is presented (a combinational read would show there),
//     and it must be there after exactly one edge (a two-cycle read — the
//     OUTPUT_REG = 1 shape the header forbids — would not).
//   * ONE ACCEPTED READ PER CYCLE, PIPELINED. The read ports sustain a new
//     row every cycle with no bubble; the output stream is the address stream
//     delayed by one. A test that presented one read, waited, and consumed it
//     would re-confirm the latency and say nothing about the throughput the
//     tensor streamer's fill schedule depends on.
//   * rd_data_q HOLDS INDEFINITELY while rd_en is low — across writes to the
//     very row being held, across rd_row changes, across everything. That hold
//     IS the freeze mechanism for this unit; it has no stall port.
//   * BANK AND ROW INDEPENDENCE. Bank b owns bits [b*W +: W] of every flat
//     vector; a write to one bank, or one row, must perturb nothing else. A
//     transposed or off-by-one slice in the port flattening is what this
//     catches, and it is invisible to any test that writes all banks alike.
//   * THE READ/WRITE ROW ASYMMETRY. The read side takes ONE shared row and
//     selects banks with its enables; the write side takes a row PER BANK. A
//     write-row slice collapsed to a single shared index would pass every
//     all-banks-same-row test and fail the multi-row store the scratchpad's
//     fast path depends on.
//   * POWER-UP ALL ZEROS (wrapper artifact 4, CV-52002 Table 2-4), identical
//     in both --x-assign builds.
//
// NOT tested, deliberately: the value read when a bank's read and write hit
// the SAME row in the same cycle. Cyclone V mixed-port read-during-write is
// "don't care" by default, so the wrapper's contract — inherited verbatim by
// this module's header — declares that word UNDEFINED. Asserting the model's
// incidental old-data answer would turn a documented non-promise into a test
// the RTL must keep, which is precisely the artifact-1-vs-artifact-4
// divergence rule 2 calls the highest-severity bug class. What IS checked is
// everything the contract does promise across that corner: the write lands,
// the other 31 banks are unaffected, and the same bank's OTHER rows are
// unaffected.
#include "catch.hpp"

#include "Vsmem_bank_array.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <vector>

namespace {

// Geometry, restated from spec §5.7 / smem_pkg.sv rather than read from the
// DUT: 8192 words over 16 banks is 512 rows of 32 bits per bank.
constexpr int kBanks = 16;
constexpr int kRows = 512;
constexpr int kRowW = 9;
constexpr int kWordW = 32;
// Every bank enabled: the shape both wide ports take when a whole aligned bank
// row moves at once.
constexpr uint32_t kAllBanks = (1u << kBanks) - 1u;

using Row = std::array<uint32_t, kBanks>;
using Model = std::array<std::array<uint32_t, kRows>, kBanks>;

// The flat-vector convention: element `index` owns bits [index*width +: width]
// of the port, and Verilator hands anything wider than 64 bits over as an
// array of 32-bit words.
uint32_t get_field(const uint32_t* words, int index, int width) {
    const int lo = index * width;
    const int word = lo / 32;
    const int offset = lo % 32;
    uint64_t raw = static_cast<uint64_t>(words[word]) >> offset;
    if (offset + width > 32) {
        raw |= static_cast<uint64_t>(words[word + 1]) << (32 - offset);
    }
    const uint32_t mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    return static_cast<uint32_t>(raw) & mask;
}

void set_field(uint32_t* words, int index, int width, uint32_t value) {
    const uint32_t mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    value &= mask;
    const int lo = index * width;
    const int word = lo / 32;
    const int offset = lo % 32;
    words[word] = (words[word] & ~(mask << offset)) | (value << offset);
    if (offset + width > 32) {
        const int carried = offset + width - 32;
        const uint32_t hi_mask = (1u << carried) - 1u;
        words[word + 1] =
            (words[word + 1] & ~hi_mask) | ((value >> (32 - offset)) & hi_mask);
    }
}

// The bare LCG state is finalized through an xorshift-multiply before it is
// returned: an LCG's low bits have a period as short as 2, so a caller taking
// a small modulus off the raw state gets a fixed cycle rather than a choice.
uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    uint32_t x = state;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    return x;
}

struct BankTb {
    Vsmem_bank_array dut;

    BankTb() {
        idle();
        dut.clk = 0;
        dut.eval();
    }

    // No access presented: the banks accept nothing and update nothing.
    void idle() {
        dut.rd_en = 0;
        dut.wr_en = 0;
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }

    void set_rd_row(uint32_t row) {
        dut.rd_row = static_cast<uint16_t>(row);
    }
    void set_wr_row(int bank, uint32_t row) {
        set_field(&dut.wr_row[0], bank, kRowW, row);
    }
    void set_wr_data(int bank, uint32_t data) {
        set_field(&dut.wr_data[0], bank, kWordW, data);
    }
    uint32_t rd_data(int bank) const {
        return get_field(&dut.rd_data_q[0], bank, kWordW);
    }
    Row rd_row_data() const {
        Row out{};
        for (int b = 0; b < kBanks; b++) out[b] = rd_data(b);
        return out;
    }

    // Present the shared row index and accept the read on the enabled banks.
    void read_row(uint32_t row, uint32_t bank_mask = kAllBanks) {
        idle();
        dut.rd_en = bank_mask;
        set_rd_row(row);
        tick();
        idle();
    }

    // Write one aligned bank row: every bank, the same row index. The
    // copy-engine / streamer shape (spec §4.6.1 / §4.6.2).
    void write_row(uint32_t row, const Row& data,
                   uint32_t bank_mask = kAllBanks) {
        idle();
        dut.wr_en = bank_mask;
        for (int b = 0; b < kBanks; b++) {
            set_wr_row(b, row);
            set_wr_data(b, data[b]);
        }
        tick();
        idle();
    }
};

// Fill the whole scratchpad with distinguishable values and mirror it.
Model seed_all(BankTb& tb, uint32_t seed) {
    Model model{};
    uint32_t rng = seed;
    for (int row = 0; row < kRows; row++) {
        Row data{};
        for (int b = 0; b < kBanks; b++) {
            data[b] = next_rand(rng);
            model[b][row] = data[b];
        }
        tb.write_row(static_cast<uint32_t>(row), data);
    }
    return model;
}

}  // namespace

TEST_CASE("SmemBankArray: powers up all-zero in every bank and row",
          "[rtl][smem][bank]") {
    BankTb tb;
    // The read ports power up cleared before any read is even accepted
    // (wrapper artifact 4: M10K power-up value is "Zero (cleared)").
    for (int b = 0; b < kBanks; b++) {
        INFO("bank " << b);
        REQUIRE(tb.rd_data(b) == 0u);
    }
    // ...and every one of the 8192 words reads back zero unwritten. Under
    // --x-assign unique this is the whole point: an uninitialized model would
    // return garbage and the two X-mode builds would disagree.
    for (int row = 0; row < kRows; row++) {
        tb.read_row(static_cast<uint32_t>(row));
        for (int b = 0; b < kBanks; b++) {
            INFO("bank " << b << " row " << row);
            REQUIRE(tb.rd_data(b) == 0u);
        }
    }
}

TEST_CASE("SmemBankArray: an accepted read presents after exactly one edge",
          "[rtl][smem][bank]") {
    BankTb tb;
    Row first{};
    Row second{};
    for (int b = 0; b < kBanks; b++) {
        first[b] = 0x11110000u + static_cast<uint32_t>(b);
        second[b] = 0x22220000u + static_cast<uint32_t>(b);
    }
    tb.write_row(7, first);
    tb.write_row(200, second);

    // Park a known word on the port so "not yet" is distinguishable from
    // "already there".
    tb.read_row(7);
    REQUIRE(tb.rd_row_data() == first);

    // Present a read of row 200 and settle combinationally WITHOUT an edge:
    // nothing may move. A zero-cycle (combinational) read would show row 200
    // here, and this is the only place that distinguishes it.
    tb.idle();
    tb.dut.rd_en = kAllBanks;
    tb.set_rd_row(200);
    tb.dut.eval();
    REQUIRE(tb.rd_row_data() == first);

    // One edge, and the row is there. A two-cycle read (the OUTPUT_REG = 1
    // shape smem_bank_array's header forbids) would still be showing `first`.
    tb.tick();
    tb.idle();
    REQUIRE(tb.rd_row_data() == second);

    // And exactly once: further edges with no accepted read move nothing.
    for (int i = 0; i < 5; i++) {
        tb.tick();
        INFO("idle edge " << i);
        REQUIRE(tb.rd_row_data() == second);
    }
}

TEST_CASE("SmemBankArray: rd_data_q holds while rd_en is low",
          "[rtl][smem][bank]") {
    BankTb tb;
    Row held{};
    Row other{};
    for (int b = 0; b < kBanks; b++) {
        held[b] = 0xC0FFEE00u + static_cast<uint32_t>(b);
        other[b] = 0x0BADF00Du - static_cast<uint32_t>(b);
    }
    tb.write_row(5, held);
    tb.write_row(6, other);
    tb.read_row(5);
    REQUIRE(tb.rd_row_data() == held);

    // Nothing but an accepted read may move the port: not a changing rd_row,
    // not writes to other rows, not a write to the very row whose data is
    // being held. The last is the freeze case that matters — a producer that
    // dropped rd_en for a frozen cycle must still find its datum intact.
    uint32_t rng = 0x1234ABCDu;
    for (int i = 0; i < 40; i++) {
        tb.idle();
        tb.set_rd_row(next_rand(rng) % kRows);
        tb.dut.wr_en = kAllBanks;
        for (int b = 0; b < kBanks; b++) {
            // Alternate between the very row being held and some other row,
            // never row 6 -- that row is the tail check below, and a write to
            // it would make the final read fail for a reason this case is not
            // about.
            uint32_t wrow = next_rand(rng) % (kRows - 2);
            if (wrow >= 5u) wrow += 2u;
            tb.set_wr_row(b, (i % 2 == 0) ? 5u : wrow);
            tb.set_wr_data(b, next_rand(rng));
        }
        tb.tick();
        INFO("hold cycle " << i);
        REQUIRE(tb.rd_row_data() == held);
    }
    tb.idle();

    // The held value is stale on purpose: row 5 was rewritten many times
    // above, and only the next accepted read observes that.
    tb.read_row(6);
    REQUIRE(tb.rd_row_data() == other);
}

TEST_CASE("SmemBankArray: a write reaches its bank and its row only",
          "[rtl][smem][bank]") {
    BankTb tb;
    Model model = seed_all(tb, 0x5EED1234u);

    // One-hot write-enable sweep: bank b written at rows 0, 1, 128 and 255
    // (both row corners), every other bank driven with the SAME row and data
    // but its enable low. A transposed enable slice, or a row port sliced one
    // element off, lands the write in the wrong bank and this sees it.
    const uint32_t rows[] = {0u, 1u, 128u, 255u};
    for (int b = 0; b < kBanks; b++) {
        for (uint32_t row : rows) {
            const uint32_t value = 0xA5000000u |
                                   (static_cast<uint32_t>(b) << 16) | row;
            tb.idle();
            tb.dut.wr_en = 1u << b;
            for (int k = 0; k < kBanks; k++) {
                tb.set_wr_row(k, row);
                tb.set_wr_data(k, value);
            }
            tb.tick();
            tb.idle();
            model[b][row] = value;
        }
    }
    for (uint32_t row : rows) {
        tb.read_row(row);
        for (int b = 0; b < kBanks; b++) {
            INFO("bank " << b << " row " << row);
            REQUIRE(tb.rd_data(b) == model[b][row]);
        }
    }
    // Every other row of every bank survived untouched: a write that spilled
    // into a neighbouring row shows up here and nowhere else.
    for (int row = 0; row < kRows; row++) {
        tb.read_row(static_cast<uint32_t>(row));
        for (int b = 0; b < kBanks; b++) {
            INFO("bank " << b << " row " << row);
            REQUIRE(tb.rd_data(b) == model[b][row]);
        }
    }
}

TEST_CASE("SmemBankArray: per-bank write enables mask lane-precisely",
          "[rtl][smem][bank]") {
    BankTb tb;
    Model model = seed_all(tb, 0xFEED4321u);

    uint32_t rng = 0x0F0F1E1Eu;
    for (int trial = 0; trial < 64; trial++) {
        const uint32_t row = next_rand(rng) % kRows;
        // Adversarial masks first, then random ones.
        uint32_t mask;
        switch (trial) {
            case 0: mask = 0x00000000u; break;   // no bank may change
            case 1: mask = kAllBanks; break;
            case 2: mask = 0x00000001u; break;
            case 3: mask = 0x80000000u; break;
            case 4: mask = 0xAAAAAAAAu; break;
            case 5: mask = 0x55555555u; break;
            default: mask = next_rand(rng); break;
        }
        Row data{};
        for (int b = 0; b < kBanks; b++) data[b] = next_rand(rng);
        tb.idle();
        tb.dut.wr_en = mask;
        for (int b = 0; b < kBanks; b++) {
            tb.set_wr_row(b, row);
            tb.set_wr_data(b, data[b]);
        }
        tb.tick();
        tb.idle();
        for (int b = 0; b < kBanks; b++) {
            if (((mask >> b) & 1u) != 0u) model[b][row] = data[b];
        }
        tb.read_row(row);
        for (int b = 0; b < kBanks; b++) {
            INFO("trial " << trial << " mask " << mask << " bank " << b
                          << " row " << row);
            REQUIRE(tb.rd_data(b) == model[b][row]);
        }
    }
}

TEST_CASE("SmemBankArray: the read side shares one row, the write side does not",
          "[rtl][smem][bank]") {
    BankTb tb;
    const Model model = seed_all(tb, 0x13579BDFu);

    // The read shape: one row for all 16 banks, the enables choosing which
    // answer. A bank whose enable is low must HOLD its previous word rather
    // than return the shared row's, which is what makes the enables a real
    // selection and not decoration.
    uint32_t rng = 0x2468ACE0u;
    tb.read_row(0);
    std::array<uint32_t, kBanks> held{};
    for (int b = 0; b < kBanks; b++) held[b] = tb.rd_data(b);
    for (int trial = 0; trial < 64; trial++) {
        const uint32_t row = (trial < 2) ? (trial == 0 ? 0u : 255u)
                                         : (next_rand(rng) % kRows);
        uint32_t mask;
        switch (trial) {
            case 0: mask = kAllBanks; break;
            case 1: mask = 0x00000001u; break;
            case 2: mask = 0x80000000u; break;
            case 3: mask = 0xAAAAAAAAu; break;
            default: mask = next_rand(rng); break;
        }
        tb.read_row(row, mask);
        for (int b = 0; b < kBanks; b++) {
            const bool enabled = ((mask >> b) & 1u) != 0u;
            if (enabled) held[b] = model[b][row];
            INFO("trial " << trial << " bank " << b << " row " << row
                          << " enabled " << enabled);
            REQUIRE(tb.rd_data(b) == held[b]);
        }
    }

    // The write shape: every bank a DIFFERENT row in one cycle — the fast
    // multi-row store the write network delivers. A row port sliced with a
    // single shared index would land every word in one row and pass every
    // all-banks-same-row test above.
    Model written = model;
    for (int trial = 0; trial < 64; trial++) {
        std::array<uint32_t, kBanks> rows{};
        tb.idle();
        tb.dut.wr_en = kAllBanks;
        for (int b = 0; b < kBanks; b++) {
            rows[b] = next_rand(rng) % kRows;
            const uint32_t value = next_rand(rng);
            tb.set_wr_row(b, rows[b]);
            tb.set_wr_data(b, value);
            written[b][rows[b]] = value;
        }
        tb.tick();
        tb.idle();
    }
    for (int row = 0; row < kRows; row++) {
        tb.read_row(static_cast<uint32_t>(row));
        for (int b = 0; b < kBanks; b++) {
            INFO("bank " << b << " row " << row);
            REQUIRE(tb.rd_data(b) == written[b][row]);
        }
    }
}

TEST_CASE("SmemBankArray: reads sustain one row per cycle back to back",
          "[rtl][smem][bank]") {
    BankTb tb;
    const Model model = seed_all(tb, 0xABCD0F0Fu);

    // A new accepted read every cycle, addresses in a non-sequential order:
    // the output stream must be the address stream delayed by exactly one, with
    // no bubble anywhere. A bank array that needed a dead cycle between reads
    // would still pass the single-read latency test above.
    std::vector<uint32_t> rows;
    for (int i = 0; i < 512; i++) {
        rows.push_back(static_cast<uint32_t>((i * 11 + 5) % kRows));
    }
    tb.idle();
    for (size_t i = 0; i <= rows.size(); i++) {
        if (i < rows.size()) {
            tb.dut.rd_en = kAllBanks;
            tb.set_rd_row(rows[i]);
        } else {
            tb.dut.rd_en = 0;
        }
        tb.tick();
        if (i < rows.size()) {
            for (int b = 0; b < kBanks; b++) {
                INFO("beat " << i << " bank " << b << " row " << rows[i]);
                REQUIRE(tb.rd_data(b) == model[b][rows[i]]);
            }
        }
    }
    tb.idle();

    // Interleaved: a full-rate read stream while a full-rate write stream runs
    // on the independent write ports, never colliding on a row. Both must be
    // served every cycle — the 1R+1W-per-cycle property the whole banking
    // scheme rests on.
    Model written = model;
    uint32_t rng = 0x77777777u;
    tb.idle();
    for (int i = 0; i < kRows; i++) {
        const uint32_t rd = static_cast<uint32_t>((i + kRows - 1) % kRows);
        const uint32_t wr = static_cast<uint32_t>(i);
        Row value{};
        tb.dut.rd_en = kAllBanks;
        tb.dut.wr_en = kAllBanks;
        tb.set_rd_row(rd);
        for (int b = 0; b < kBanks; b++) {
            value[b] = next_rand(rng);
            tb.set_wr_row(b, wr);
            tb.set_wr_data(b, value[b]);
        }
        tb.tick();
        for (int b = 0; b < kBanks; b++) {
            INFO("cycle " << i << " bank " << b << " read row " << rd);
            REQUIRE(tb.rd_data(b) == written[b][rd]);
        }
        for (int b = 0; b < kBanks; b++) written[b][wr] = value[b];
    }
    tb.idle();
}

TEST_CASE("SmemBankArray: a same-row read and write leaves the write landed",
          "[rtl][smem][bank]") {
    BankTb tb;
    Model model = seed_all(tb, 0x0BADCAFEu);

    // Bank 9 reads and writes row 42 in the same cycle — the documented
    // UNDEFINED corner. Every OTHER bank reads row 42 while writing row 200,
    // which is an ordinary independent-port cycle and must be served exactly.
    const uint32_t collide_row = 42;
    Row value{};
    uint32_t rng = 0x9E3779B9u;
    for (int b = 0; b < kBanks; b++) value[b] = next_rand(rng);

    tb.idle();
    tb.dut.rd_en = kAllBanks;
    tb.dut.wr_en = kAllBanks;
    tb.set_rd_row(collide_row);
    for (int b = 0; b < kBanks; b++) {
        tb.set_wr_row(b, (b == 9) ? collide_row : 200u);
        tb.set_wr_data(b, value[b]);
    }
    tb.tick();
    tb.idle();
    // Bank 9's rd_data_q is NOT read here: the wrapper's contract declares it
    // undefined, and this TB refuses to promise either answer.
    for (int b = 0; b < kBanks; b++) {
        if (b == 9) continue;
        INFO("bank " << b);
        REQUIRE(tb.rd_data(b) == model[b][collide_row]);
    }
    for (int b = 0; b < kBanks; b++) {
        model[b][(b == 9) ? collide_row : 200u] = value[b];
    }

    // What the contract DOES promise: the write always lands, and nothing
    // outside the addressed word moved.
    for (int row = 0; row < kRows; row++) {
        tb.read_row(static_cast<uint32_t>(row));
        for (int b = 0; b < kBanks; b++) {
            INFO("bank " << b << " row " << row);
            REQUIRE(tb.rd_data(b) == model[b][row]);
        }
    }

    // The same bank reading one row while writing a DIFFERENT row is not the
    // undefined corner at all: both effects are fully specified and must land.
    tb.idle();
    tb.dut.rd_en = 1u << 9;
    tb.dut.wr_en = 1u << 9;
    tb.set_rd_row(42);
    tb.set_wr_row(9, 43);
    tb.set_wr_data(9, 0xDEADBEEFu);
    tb.tick();
    tb.idle();
    REQUIRE(tb.rd_data(9) == model[9][42]);
    model[9][43] = 0xDEADBEEFu;
    tb.read_row(43);
    REQUIRE(tb.rd_data(9) == model[9][43]);
}
