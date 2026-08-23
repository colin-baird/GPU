// The S0–S3 harness smoke for `SmTopHarness` — the first testbench in this
// tree that drives the whole SM the way a HOST does: a parsed program image, a
// §6.3 argument preload, a §6.2 launch pulse, an external memory that really
// stores what the kernel writes, and a §6.5 drain predicate that decides when
// the kernel is done.
//
// WHAT THIS COVERS THAT THE STRUCTURAL SMOKE CANNOT. `rtl/tb/sm_top/` proves
// the composition is WIRED, on programs chosen so the Avalon master must never
// wake up. This suite proves the composition COMPUTES: stores land in external
// memory at the addresses the kernel names, a load reads back what an earlier
// store put there, the register file holds the values the program derived, and
// the machine reaches §6.5's termination with every long-latency structure
// drained AND the bus quiet. It is also the first exercise of the harness's own
// two load-bearing pieces — the drain predicate and the register-file probe.
//
// EVERY EXPECTATION IS HAND-DERIVED. §2.1 supplies the instruction formats
// (assembled here from the field layouts, never by a toolchain), §5.3's
// write-through/no-write-allocate policy is why external memory holds every
// store after termination, §6.3 supplies x1–x6, §6.4 supplies the identity
// CSRs and §6.5 supplies ECALL/EBREAK. Nothing here was read off the DUT and
// nothing was read off the simulator.
//
// SMOKE TIER ONLY (rtl/CLAUDE.md's settle-first rule): every member of this
// composition is inside its own exploration window. The directed L1 suites,
// the SVA and the lockstep model are owed once the members settle.
#include "catch.hpp"

#include "sm_top_harness.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

using rtl_harness::PanicFace;
using rtl_harness::RunStatus;
using rtl_harness::SmTopHarness;

namespace {

// ---- RV32 encodings, assembled from §2.1's field layouts -------------------

uint32_t r_type(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t rd, uint32_t opc) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
}
uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd,
                uint32_t opc) {
    return ((static_cast<uint32_t>(imm) & 0xFFFu) << 20) | (rs1 << 15) |
           (f3 << 12) | (rd << 7) | opc;
}
// S-format: the 12-bit immediate is split [11:5] into 31:25 and [4:0] into 11:7.
uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t opc) {
    const uint32_t u = static_cast<uint32_t>(imm) & 0xFFFu;
    return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           ((u & 0x1Fu) << 7) | opc;
}
// B-format: the immediate is scattered [12|10:5|4:1|11] and bit 0 is implicit.
uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t opc) {
    const uint32_t u = static_cast<uint32_t>(imm);
    uint32_t w = (rs2 << 20) | (rs1 << 15) | (f3 << 12) | opc;
    w |= ((u >> 12) & 1u) << 31;
    w |= ((u >> 5) & 0x3Fu) << 25;
    w |= ((u >> 1) & 0xFu) << 8;
    w |= ((u >> 11) & 1u) << 7;
    return w;
}
// J-format: the immediate is scattered [20|10:1|11|19:12].
uint32_t j_type(int32_t imm, uint32_t rd, uint32_t opc) {
    const uint32_t u = static_cast<uint32_t>(imm);
    uint32_t w = (rd << 7) | opc;
    w |= ((u >> 20) & 1u) << 31;
    w |= ((u >> 1) & 0x3FFu) << 21;
    w |= ((u >> 11) & 1u) << 20;
    w |= ((u >> 12) & 0xFFu) << 12;
    return w;
}

uint32_t addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, 0x13);
}
uint32_t andi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 7, rd, 0x13);
}
uint32_t ori(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 6, rd, 0x13);
}
uint32_t slli(uint32_t rd, uint32_t rs1, uint32_t shamt) {
    return i_type(static_cast<int32_t>(shamt), rs1, 1, rd, 0x13);
}
uint32_t add(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x00, rs2, rs1, 0, rd, 0x33);
}
uint32_t or_(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x00, rs2, rs1, 6, rd, 0x33);
}
uint32_t lui(uint32_t rd, uint32_t imm20) {
    return ((imm20 & 0xFFFFFu) << 12) | (rd << 7) | 0x37u;
}
uint32_t lw(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 2, rd, 0x03);
}
uint32_t sw(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, 2, 0x23);
}
uint32_t bltu(uint32_t rs1, uint32_t rs2, int32_t imm) {
    return b_type(imm, rs2, rs1, 6, 0x63);
}
uint32_t jal(uint32_t rd, int32_t imm) { return j_type(imm, rd, 0x6F); }
uint32_t ecall() { return 0x00000073u; }
uint32_t ebreak() { return 0x00100073u; }

// §6.4's identity CSRs, in the one accepted form (CSRRS rd, csr, x0).
constexpr uint32_t kCsrWarpId = 0xC00;
constexpr uint32_t kCsrLaneId = 0xC01;
uint32_t csrrs(uint32_t rd, uint32_t csr) {
    return i_type(static_cast<int32_t>(csr), 0, 2, rd, 0x73);
}

// ---- program image assembly ------------------------------------------------

constexpr uint32_t kTextBase = 0x100;
constexpr uint32_t kLanes = SmTopHarness::kLanes;

// One text segment of raw words at `kTextBase`, the shape a raw-binary
// `ProgramImage` takes. Building it here rather than compiling an ELF keeps the
// suite free of a cross-compiler dependency and keeps every encoding visible.
gpu_sim::ProgramImage image_of(const std::vector<uint32_t>& words) {
    gpu_sim::ProgramImage image;
    image.entry_pc = kTextBase;
    gpu_sim::ProgramSegment seg;
    seg.vaddr = kTextBase;
    seg.data.resize(words.size() * 4);
    for (std::size_t i = 0; i < words.size(); i++) {
        seg.data[i * 4 + 0] = static_cast<uint8_t>(words[i]);
        seg.data[i * 4 + 1] = static_cast<uint8_t>(words[i] >> 8);
        seg.data[i * 4 + 2] = static_cast<uint8_t>(words[i] >> 16);
        seg.data[i * 4 + 3] = static_cast<uint8_t>(words[i] >> 24);
    }
    image.segments.push_back(std::move(seg));
    return image;
}

std::array<uint32_t, SmTopHarness::kNumArgs> args_of(uint32_t a0, uint32_t a1 = 0,
                                                     uint32_t a2 = 0) {
    return {a0, a1, a2, 0xA5A5A5A5u, 0x5A5A5A5Au, 0xDEADBEEFu};
}

// The §5.6.1 census plus the standing composition invariants, checked after
// every run rather than restated in each arm.
void expect_clean(const SmTopHarness& m) {
    INFO(m.invariant_error());
    REQUIRE(m.invariant_error().empty());
    INFO("panic warp " << m.panic().warp << " cause " << m.panic().cause);
    REQUIRE_FALSE(m.panic().valid);
}

// The S2 store pattern, hand-computed: eight rows of 32 lanes, one word each,
// every word distinct so a dropped, duplicated or mis-addressed store shows up
// as a value rather than aliasing onto a neighbour's.
constexpr uint32_t kS2Rows = 8;
constexpr uint32_t kS2RowStride = 128;
uint32_t s2_word(uint32_t row, uint32_t lane) {
    return (row << 16) | (lane << 8) | 0x5Au;
}

// The S2 kernel body, parameterized on the register holding the output base.
// x1 carries the base on entry (§6.3's ARG0).
std::vector<uint32_t> s2_body() {
    // 0x100 csrrs x10, lane_id
    // 0x104 slli  x11, x10, 2          lane*4
    // 0x108 add   x12, x1, x11         per-lane cursor
    // 0x10C slli  x13, x10, 8          lane << 8
    // 0x110 ori   x13, x13, 0x5A
    // 0x114 addi  x14, x0, 0           row = 0
    // 0x118 addi  x15, x0, 8           rows
    // 0x11C slli  x16, x14, 16         row << 16      <- loop head
    // 0x120 or    x16, x16, x13
    // 0x124 sw    x16, 0(x12)
    // 0x128 addi  x12, x12, 128
    // 0x12C addi  x14, x14, 1
    // 0x130 bltu  x14, x15, -20        back to 0x11C
    // 0x134 ecall
    return {csrrs(10, kCsrLaneId), slli(11, 10, 2),   add(12, 1, 11),
            slli(13, 10, 8),      ori(13, 13, 0x5A), addi(14, 0, 0),
            addi(15, 0, static_cast<int32_t>(kS2Rows)),
            slli(16, 14, 16),     or_(16, 16, 13),   sw(16, 12, 0),
            addi(12, 12, static_cast<int32_t>(kS2RowStride)),
            addi(14, 14, 1),      bltu(14, 15, -20), ecall()};
}

}  // namespace

// ===========================================================================
// S0/S1 — the whole host path on an arithmetic-only kernel
// ===========================================================================

TEST_CASE("SmTopHarness: an ADDI/ADD chain runs end to end through the host path",
          "[rtl][sm_top][harness]") {
    // The smallest kernel that exercises every load face the harness owns: the
    // program comes through §4.1's image port, the operands come through §6.3's
    // preload, and §6.5's ECALL retires the warp. The Avalon master must stay
    // asleep — this kernel executes no memory operation, so a command on the
    // bus is a crossed dispatch-shim self-select, not a wrong answer.
    //
    //   x1 = 5, x2 = 9 (preloaded)
    //   0x100  ADDI x7, x1, 3    -> 8
    //   0x104  ADD  x8, x7, x2   -> 17
    //   0x108  ECALL
    SmTopHarness m;
    m.load_program(image_of({addi(7, 1, 3), add(8, 7, 2), ecall()}));

    const uint32_t warp = 4;
    const auto args = args_of(5, 9);
    m.preload_args(1u << warp, args);

    const uint64_t before = m.cycles();
    m.launch(kTextBase, 1u << warp);
    REQUIRE(m.run(20000) == RunStatus::Completed);
    const uint64_t took = m.cycles() - before;

    expect_clean(m);
    INFO("cycles to retirement: " << took);
    CHECK(took > 10u);
    CHECK(took < 2000u);
    CHECK_FALSE(m.avalon_commanded());

    // §6.3: ARG0–ARG5 in x1–x6 of every launched warp, every lane.
    for (uint32_t lane = 0; lane < kLanes; lane++) {
        for (uint32_t a = 0; a < SmTopHarness::kNumArgs; a++) {
            INFO("lane " << lane << " x" << (a + 1));
            CHECK(m.read_gpr(warp, a + 1, lane) == args[a]);
        }
        INFO("lane " << lane);
        CHECK(m.read_gpr(warp, 7, lane) == 8u);
        CHECK(m.read_gpr(warp, 8, lane) == 17u);
        // §7: x0 is a never-written row.
        CHECK(m.read_gpr(warp, 0, lane) == 0u);
        // §6.3: x7–x31 start at zero, so a register the kernel never wrote is
        // still zero at termination.
        CHECK(m.read_gpr(warp, 20, lane) == 0u);
    }

    // The warps the launch did not name never ran, so their register files are
    // still at their power-up state.
    for (uint32_t lane = 0; lane < kLanes; lane += 8) {
        CHECK(m.read_gpr(warp ^ 1u, 1, lane) == 0u);
    }
}

// ===========================================================================
// S2 — coalesced stores through the LSU, L1 and the Avalon transport
// ===========================================================================

TEST_CASE("SmTopHarness: a store stride loop lands every word in external memory",
          "[rtl][sm_top][harness]") {
    // §5.3's write-through, no-write-allocate policy is what makes the backing
    // store the whole answer: every store reaches external memory, so after
    // §6.5's drain the harness's memory image holds all 256 words with no
    // flush step. The row stride is a full cache line, so the eight iterations
    // touch eight distinct lines and no two rows can alias.
    SmTopHarness m;
    m.load_program(image_of(s2_body()));

    const uint32_t warp = 2;
    const uint32_t base = 0x20000;
    m.preload_args(1u << warp, args_of(base));

    const uint64_t before = m.cycles();
    m.launch(kTextBase, 1u << warp);
    const auto wall_start = std::chrono::steady_clock::now();
    const RunStatus status = m.run(200000);
    const auto wall_end = std::chrono::steady_clock::now();
    const uint64_t took = m.cycles() - before;

    INFO("warp 2 pc " << std::hex << m.read_pc(warp));
    REQUIRE(status == RunStatus::Completed);
    expect_clean(m);
    // The transport ran: a silent bus here would mean the stores never left the
    // SM, which the value check below would also catch but far less clearly.
    CHECK(m.avalon_writes() > 0u);

    for (uint32_t row = 0; row < kS2Rows; row++) {
        for (uint32_t lane = 0; lane < kLanes; lane++) {
            const uint32_t addr = base + row * kS2RowStride + lane * 4u;
            INFO("row " << row << " lane " << lane << " addr " << std::hex << addr);
            CHECK(m.read_mem_word(addr) == s2_word(row, lane));
        }
    }
    // Nothing outside the named region was touched.
    CHECK(m.read_mem_word(base - 4) == 0u);
    CHECK(m.read_mem_word(base + kS2Rows * kS2RowStride) == 0u);

    const double seconds =
        std::chrono::duration<double>(wall_end - wall_start).count();
    WARN("S2: " << took << " simulated cycles in " << seconds << " s = "
                << (seconds > 0.0 ? static_cast<double>(took) / seconds : 0.0)
                << " cycles/s");
}

// ===========================================================================
// S3 — store, then load the neighbour lane's word back
// ===========================================================================

TEST_CASE("SmTopHarness: a store/load round trip reads the neighbour lane's word",
          "[rtl][sm_top][harness]") {
    // Every lane seeds its own slot and then reads its RIGHT neighbour's, so
    // the load's coalescing pattern is a rotated permutation of the store's,
    // not the identity: a load that returned its own lane's value, or a stale
    // line predating the store, folds into a different sum. §5.4's store→load
    // ordering on one port is what makes the read of the just-written line
    // defined.
    //
    //   seed[lane] = 0x12340000 + lane          (x1 = seed base)
    //   out[lane]  = seed[lane] + seed[(lane+1) & 31]   (x2 = out base)
    SmTopHarness m;
    m.load_program(image_of({
        csrrs(10, kCsrLaneId),  // lane_id
        slli(11, 10, 2),        // lane*4
        add(12, 1, 11),         // &seed[lane]
        lui(13, 0x12340),       //
        add(13, 13, 10),        // 0x12340000 + lane
        sw(13, 12, 0),          // seed[lane] = ...
        addi(14, 10, 1),        //
        andi(14, 14, 31),       // (lane + 1) & 31
        slli(14, 14, 2),        //
        add(14, 1, 14),         // &seed[(lane+1)&31]
        lw(15, 14, 0),          // the neighbour's word
        add(16, 13, 15),        // fold both halves
        add(17, 2, 11),         // &out[lane]
        sw(16, 17, 0),          //
        ecall(),
    }));

    const uint32_t warp = 5;
    const uint32_t seed_base = 0x21000;
    const uint32_t out_base = 0x21100;
    m.preload_args(1u << warp, args_of(seed_base, out_base));

    m.launch(kTextBase, 1u << warp);
    INFO("warp 5 pc " << std::hex << m.read_pc(warp));
    REQUIRE(m.run(200000) == RunStatus::Completed);
    expect_clean(m);
    CHECK(m.avalon_reads() > 0u);
    CHECK(m.avalon_writes() > 0u);

    for (uint32_t lane = 0; lane < kLanes; lane++) {
        const uint32_t seed = 0x12340000u + lane;
        const uint32_t neighbour = 0x12340000u + ((lane + 1u) & 31u);
        INFO("lane " << lane);
        CHECK(m.read_mem_word(seed_base + lane * 4u) == seed);
        CHECK(m.read_mem_word(out_base + lane * 4u) == seed + neighbour);
        // The same value, read out of the register file rather than out of
        // memory: the store path and the probe must agree.
        CHECK(m.read_gpr(warp, 16, lane) == seed + neighbour);
        CHECK(m.read_gpr(warp, 15, lane) == neighbour);
    }
}

// ===========================================================================
// Multi-warp — the S2 pattern at four warps, per-warp disjoint regions
// ===========================================================================

TEST_CASE("SmTopHarness: four warps retire an arithmetic kernel",
          "[rtl][sm_top][harness]") {
    // Full multi-warp dispatch through one register file, one arbiter and one
    // writeback port, with each warp deriving its own operand from §6.4's
    // warp_id: a crossed address anywhere in the spine shows up as one warp
    // holding another's value. No memory operation, so the Avalon master must
    // stay asleep.
    //
    //   0x100  CSRRS x5, warp_id
    //   0x104  ADDI  x6, x5, 1
    //   0x108  ADD   x7, x6, x5
    //   0x10C  ECALL
    SmTopHarness m;
    m.load_program(image_of(
        {csrrs(5, kCsrWarpId), addi(6, 5, 1), add(7, 6, 5), ecall()}));

    const uint32_t mask = 0xFFu;
    m.preload_args(mask, args_of(0));
    m.launch(kTextBase, mask);
    REQUIRE(m.run(50000) == RunStatus::Completed);
    expect_clean(m);
    CHECK_FALSE(m.avalon_commanded());

    for (uint32_t w = 0; w < SmTopHarness::kNumWarps; w++) {
        for (uint32_t lane = 0; lane < kLanes; lane += 7) {
            INFO("warp " << w << " lane " << lane);
            CHECK(m.read_gpr(w, 5, lane) == w);
            CHECK(m.read_gpr(w, 6, lane) == w + 1);
            CHECK(m.read_gpr(w, 7, lane) == 2 * w + 1);
        }
    }
}

// ===========================================================================
// Multi-warp stores — CURRENTLY FAILING, and registered as a tripwire
// ===========================================================================
//
// `[!shouldfail]`: this test states what the spec requires and the RTL does not
// yet do, so Catch2 reports it green while it fails and RED once it starts
// passing — at which point the tag comes off. It is not a skip: the DUT really
// runs, so the arm keeps costing what it would cost anyway and cannot silently
// rot.
//
// THE DEFECT. With entries from two warps live in the coalescing unit at once,
// the §5.2 entry-retire pulse (`eret_valid_q` / `eret_warp_q`, the ONLY
// completion a store has) names the WRONG WARP. The pulse count balances — no
// event is dropped — but §8's per-warp outstanding-LSU counters do not: one
// warp is decremented for another warp's store, underflowing its counter to its
// all-ones value, and §4.3's LSU-outstanding gate then holds that warp
// ineligible forever (`diag_q` reads ISO_LSU_OUTSTANDING). A single warp cannot
// expose it, because every entry in flight then carries the same warp id and a
// mis-tag is indistinguishable from a correct one.
//
// The minimal reproducer is TWO warps executing ONE full-warp `sw` each: both
// warps retire, all eight write beats reach memory with correct data, and the
// two counters end at {0xFF, 0x01} instead of {0, 0}. The datapath is not
// implicated — this is a scoreboard-accounting defect.
TEST_CASE("SmTopHarness: four warps store into disjoint regions",
          "[rtl][sm_top][harness][!shouldfail]") {
    // §6.3's arguments are whole-SM values, so the per-warp region has to be
    // derived in the kernel: each warp offsets ARG0 by warp_id << 10. That is
    // exactly the 8 rows x 128 B the S2 body writes, so the four regions tile
    // without overlapping and a warp straying into a neighbour's region is a
    // wrong VALUE rather than a silent coincidence.
    std::vector<uint32_t> words = {
        csrrs(9, kCsrWarpId),  // warp_id
        slli(9, 9, 10),        // warp * 1024
        add(1, 1, 9),          // per-warp output base
    };
    const std::vector<uint32_t> body = s2_body();
    words.insert(words.end(), body.begin(), body.end());
    // The loop branch inside the body is PC-relative, so prefixing the body
    // shifts nothing: the branch's target moves with it.

    SmTopHarness m;
    m.load_program(image_of(words));

    const uint32_t mask = 0x0Fu;
    const uint32_t base = 0x30000;
    m.preload_args(mask, args_of(base));

    m.launch(kTextBase, mask);
    // The budget is deliberately small: the arm is expected to hang on the
    // defect above, and a large budget would only make the tripwire slow.
    REQUIRE(m.run(60000) == RunStatus::Completed);
    expect_clean(m);

    for (uint32_t w = 0; w < 4; w++) {
        const uint32_t warp_base = base + w * 1024u;
        for (uint32_t row = 0; row < kS2Rows; row++) {
            for (uint32_t lane = 0; lane < kLanes; lane++) {
                const uint32_t addr = warp_base + row * kS2RowStride + lane * 4u;
                INFO("warp " << w << " row " << row << " lane " << lane);
                CHECK(m.read_mem_word(addr) == s2_word(row, lane));
            }
        }
    }
    // The warps the launch did not name wrote nothing.
    CHECK(m.read_mem_word(base + 4u * 1024u) == 0u);
}

// ===========================================================================
// EBREAK — the §4.8.1 panic path
// ===========================================================================

TEST_CASE("SmTopHarness: EBREAK reports a panic on the issue face",
          "[rtl][sm_top][harness]") {
    // §6.5: EBREAK panics the whole SM. §4.8.3's hardware cause codes reserve
    // 0x2 for an illegal encoding; EBREAK's own cause is 0x0, which the spec
    // treats as software-defined via r31 and which this kernel never writes.
    SmTopHarness m;
    m.load_program(image_of({addi(7, 0, 1), ebreak(), ecall()}));

    const uint32_t warp = 3;
    m.preload_args(1u << warp, args_of(0));
    m.launch(kTextBase, 1u << warp);

    REQUIRE(m.run(20000) == RunStatus::Panicked);
    INFO(m.invariant_error());
    REQUIRE(m.invariant_error().empty());
    REQUIRE(m.panic().valid);
    CHECK(m.panic().face == PanicFace::Issue);
    CHECK(m.panic().warp == warp);
    CHECK(m.panic().cause == 0u);
    // `sm_top` exports no PC pin on the issue-side panic face, so §6.1's
    // PANIC_PC cannot be reconstructed at this boundary. The harness says so
    // rather than reporting a PC it did not observe.
    CHECK_FALSE(m.panic().has_pc);
    CHECK_FALSE(m.avalon_commanded());
}

TEST_CASE("SmTopHarness: the word behind a terminating ECALL raises no illegal-instruction panic",
          "[rtl][sm_top][harness]") {
    // §4.8.3's one carve-out: "The one INVALID that does not panic is
    // fetch-ahead padding past a terminating ECALL: such a word is off the
    // committed path (its warp was marked inactive at the ECALL's issue), so
    // the scheduler retires it silently rather than executing it."
    //
    // The carve-out is load-bearing rather than theoretical because §6.5 writes
    // residency at the ECALL's DISPATCH — several cycles after the issue that
    // retired the warp — and fetch keeps running through the gap. The padding
    // therefore reaches issue on a warp that is architecturally already dead,
    // and only the carve-out can withhold its panic; eligibility cannot,
    // because the warp is still resident when the padding is selected.
    //
    // This is the shape EVERY compiled program ends in, which is what makes it
    // a whole-suite hazard rather than a corner: a terminating ECALL with the
    // next word already fetched. `unimp` (0xC0001073) is the canonical padding
    // word — a CSRRW, which is not one of §6.4's accepted CSR forms, so it
    // decodes to INVALID — and the zeroed instruction memory past the image is
    // INVALID as well, so a window even one word wider than this program's
    // still lands on an illegal encoding here.
    SmTopHarness m;
    m.load_program(image_of({addi(3, 0, 1), ecall(), 0xC0001073u}));

    const uint32_t warp = 5;
    m.preload_args(1u << warp, args_of(0));
    m.launch(kTextBase, 1u << warp);

    REQUIRE(m.run(20000) == RunStatus::Completed);
    expect_clean(m);
    // The instruction BEFORE the ECALL still committed: the carve-out
    // suppresses a panic, not the program.
    for (uint32_t lane = 0; lane < kLanes; lane += 8) {
        INFO("lane " << lane);
        CHECK(m.read_gpr(warp, 3, lane) == 1u);
    }
    CHECK_FALSE(m.avalon_commanded());
}

// ===========================================================================
// Timeout — a kernel that never retires
// ===========================================================================

TEST_CASE("SmTopHarness: a kernel that never retires times out",
          "[rtl][sm_top][harness]") {
    // A branch to itself: the warp stays resident forever, so §6.5's
    // `all_inactive` never stands and the run must end on the budget rather
    // than hang. The negative arm of the completion predicate — without it a
    // wrong predicate that never fires would be indistinguishable from a slow
    // kernel.
    SmTopHarness m;
    m.load_program(image_of({jal(0, 0)}));

    const uint32_t warp = 1;
    m.preload_args(1u << warp, args_of(0));
    m.launch(kTextBase, 1u << warp);

    const uint64_t before = m.cycles();
    REQUIRE(m.run(3000) == RunStatus::Timeout);
    CHECK(m.cycles() - before == 3000u);
    INFO(m.invariant_error());
    CHECK(m.invariant_error().empty());
    CHECK_FALSE(m.panic().valid);
    CHECK(m.dut().all_inactive == 0);
    // The warp is still spinning on its own two words: the fetch PC file holds
    // either the branch itself or the word after it, depending on where in the
    // redirect turnaround the budget expired.
    const uint32_t pc = m.read_pc(warp);
    INFO("warp 1 pc " << std::hex << pc);
    CHECK((pc == kTextBase || pc == kTextBase + 4u));
    CHECK_FALSE(m.avalon_commanded());
}
