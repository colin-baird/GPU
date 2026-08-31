// The multi-SM harness smoke for `SocTopHarness` — drives the whole 2-SM
// machine the way a HOST does: one broadcast program image, one argument
// preload, one launch pulse starting both SMs, one shared external memory
// behind two independent Avalon ports, and the §6.5 all-SMs-DONE join.
//
// WHAT THIS COVERS. That the composition is WIRED AND DIFFERENTIATED: both
// SMs run the one broadcast image, each reads its own §6.4 sm_id/num_sms
// straps, their stores land in the one shared store at disjoint addresses
// derived from those straps, both ports carry traffic, and the machine
// reaches the join with every SM's drain terms holding at once.
//
// EVERY EXPECTATION IS HAND-DERIVED from §2.1's field layouts, §6.3's
// argument registers, §6.4's five identity CSRs and §6.5's ECALL/EBREAK —
// nothing read off the DUT and nothing off the simulator.
//
// SMOKE TIER ONLY (rtl/CLAUDE.md's settle-first rule): soc_top opens its own
// exploration window; the directed suites are owed once it settles.
#include "catch.hpp"

#include "soc_top_harness.h"

#include <cstdint>
#include <vector>

using rtl_harness::SocPanicFace;
using rtl_harness::SocRunStatus;
using rtl_harness::SocTopHarness;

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
uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t opc) {
    const uint32_t u = static_cast<uint32_t>(imm) & 0xFFFu;
    return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           ((u & 0x1Fu) << 7) | opc;
}

uint32_t addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, 0x13);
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
uint32_t mul(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x01, rs2, rs1, 0, rd, 0x33);
}
uint32_t sw(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, 2, 0x23);
}
uint32_t lw(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 2, rd, 0x03);
}
uint32_t ecall() { return 0x00000073u; }
uint32_t ebreak() { return 0x00100073u; }

// §6.4's identity CSRs, in the one accepted form (CSRRS rd, csr, x0).
constexpr uint32_t kCsrWarpId = 0xC00;
constexpr uint32_t kCsrLaneId = 0xC01;
constexpr uint32_t kCsrNumWarps = 0xC02;
constexpr uint32_t kCsrSmId = 0xC03;
constexpr uint32_t kCsrNumSms = 0xC04;
uint32_t csrrs(uint32_t rd, uint32_t csr) {
    return i_type(static_cast<int32_t>(csr), 0, 2, rd, 0x73);
}

constexpr uint32_t kTextBase = 0x100;
constexpr uint32_t kLanes = SocTopHarness::kLanes;
constexpr uint32_t kNumSms = SocTopHarness::kNumSms;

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

void expect_clean(const SocTopHarness& m) {
    INFO(m.invariant_error());
    REQUIRE(m.invariant_error().empty());
    INFO("panic sm " << m.panic().sm << " warp " << m.panic().warp << " cause "
                     << m.panic().cause);
    REQUIRE_FALSE(m.panic().valid);
}

// The identity-witness kernel: every lane of every warp of every SM stores
// (num_sms<<24)|(sm_id<<16)|(warp<<8)|lane at the SM-global thread slot
// base + ((sm_id*num_warps + warp)*32 + lane)*4 — the same SM-global index
// the multi-SM crt0 keys its arenas on. One broadcast image; the straps are
// the only thing separating the two SMs' address ranges and values.
std::vector<uint32_t> identity_body() {
    return {csrrs(10, kCsrWarpId),  // x10 = warp
            csrrs(11, kCsrLaneId),  // x11 = lane
            csrrs(12, kCsrNumWarps),
            csrrs(13, kCsrSmId),
            csrrs(14, kCsrNumSms),
            mul(15, 13, 12),        // sm * num_warps
            add(15, 15, 10),        // gwarp
            slli(16, 15, 5),
            add(16, 16, 11),        // gtid
            slli(16, 16, 2),
            add(16, 1, 16),         // &out[gtid]
            slli(17, 14, 24),
            slli(18, 13, 16),
            or_(17, 17, 18),
            slli(18, 10, 8),
            or_(17, 17, 18),
            or_(17, 17, 11),        // the witness word
            sw(17, 16, 0),
            ecall()};
}

}  // namespace

TEST_CASE("SocTopHarness: both SMs run the broadcast image and their strap-keyed "
          "stores land disjointly in the one shared memory",
          "[rtl][soc_top][harness]") {
    constexpr uint32_t kOutBase = 0x20000;
    constexpr uint32_t kWarps = 2;
    constexpr uint32_t kWarpMask = (1u << kWarps) - 1u;

    SocTopHarness m;
    m.load_program(image_of(identity_body()));
    m.preload_args(kWarpMask, {kOutBase, 0, 0, 0, 0, 0});
    m.launch(kTextBase, kWarpMask);

    REQUIRE(m.run(200000) == SocRunStatus::Completed);
    expect_clean(m);

    // Every SM's port carried the stores (each SM writes its own range, so
    // both censuses must be nonzero — a machine that wired one SM's master to
    // both planes shows up here before any value compare).
    for (uint32_t s = 0; s < kNumSms; s++) {
        INFO("SM " << s);
        CHECK(m.avalon_writes(s) > 0);
    }

    for (uint32_t s = 0; s < kNumSms; s++) {
        for (uint32_t w = 0; w < kWarps; w++) {
            for (uint32_t lane = 0; lane < kLanes; lane++) {
                const uint32_t gtid = ((s * kWarps + w) * kLanes) + lane;
                const uint32_t expect =
                    (kNumSms << 24) | (s << 16) | (w << 8) | lane;
                INFO("sm " << s << " warp " << w << " lane " << lane);
                CHECK(m.read_mem_word(kOutBase + gtid * 4) == expect);
            }
        }
    }
}

TEST_CASE("SocTopHarness: a two-stripe kernel drives at least two channels of "
          "every SM's splitter, reads and writes both",
          "[rtl][soc_top][harness]") {
    // The multi-channel liveness witness. The harness build elaborates
    // soc_top at CH_SEL_LSB = 12 (4 KB stripes) precisely so ordinary
    // kernels span channels; this arm is the assertion that the override,
    // the address decode and the per-channel slave models are actually LIVE
    // -- were the whole seam inert (every command on one channel), every
    // other gate would still pass and the reorder core would be dead code.
    // Two words one stripe apart: 0x20000 -> channel (0x20 & 3) = 0, and
    // +0x1000 -> channel 1. Every lane of both SMs stores the same value at
    // the same addresses (the identical-value carve-out), then loads both
    // back -- the loads are the read-side traffic, and their values ride the
    // §5.4 same-address store->load guarantee through the splitter.
    constexpr uint32_t kBase = 0x20000;
    constexpr uint32_t kStripe = 0x1000;  // one channel stripe at CH_SEL_LSB=12
    constexpr uint32_t kWitness = 0x5A5Au;

    const std::vector<uint32_t> body = {
        addi(2, 1, 0),                              // x2 = &stripe0 word
        addi(3, 0, 1),
        slli(3, 3, 12),                             // x3 = kStripe
        add(4, 2, 3),                               // x4 = &stripe1 word
        addi(5, 0, static_cast<int32_t>(kWitness & 0x7FFu)),
        sw(5, 2, 0),
        sw(5, 4, 0),
        lw(6, 2, 0),
        lw(7, 4, 0),
        add(8, 6, 7),
        ecall()};

    SocTopHarness m;
    m.load_program(image_of(body));
    m.preload_args(1u, {kBase, 0, 0, 0, 0, 0});
    m.launch(kTextBase, 1u);

    REQUIRE(m.run(200000) == SocRunStatus::Completed);
    expect_clean(m);

    for (uint32_t s = 0; s < kNumSms; s++) {
        INFO("SM " << s);
        uint32_t ch_written = 0;
        uint32_t ch_read = 0;
        for (uint32_t c = 0; c < SocTopHarness::kNumChannels; c++) {
            if (m.avalon_writes(s, c) > 0) ch_written++;
            if (m.avalon_reads(s, c) > 0) ch_read++;
        }
        CHECK(ch_written >= 2);
        CHECK(ch_read >= 2);
    }

    CHECK(m.read_mem_word(kBase) == (kWitness & 0x7FFu));
    CHECK(m.read_mem_word(kBase + kStripe) == (kWitness & 0x7FFu));
}

TEST_CASE("SocTopHarness: an ECALL-only kernel reaches the all-SMs join with "
          "both buses silent",
          "[rtl][soc_top][harness]") {
    SocTopHarness m;
    m.load_program(image_of({addi(10, 0, 1), ecall()}));
    m.preload_args(0x1, {0, 0, 0, 0, 0, 0});
    m.launch(kTextBase, 0x1);

    REQUIRE(m.run(50000) == SocRunStatus::Completed);
    expect_clean(m);
    for (uint32_t s = 0; s < kNumSms; s++) {
        INFO("SM " << s);
        CHECK_FALSE(m.avalon_commanded(s));
    }
}

TEST_CASE("SocTopHarness: EBREAK panics the launch and names the SM",
          "[rtl][soc_top][harness]") {
    SocTopHarness m;
    m.load_program(image_of({ebreak()}));
    m.preload_args(0x1, {0, 0, 0, 0, 0, 0});
    m.launch(kTextBase, 0x1);

    REQUIRE(m.run(50000) == SocRunStatus::Panicked);
    REQUIRE(m.panic().valid);
    CHECK(m.panic().face == SocPanicFace::Issue);
    // The broadcast image EBREAKs on every SM the same cycle; the record
    // latches the lowest-indexed one (the harness's scan order).
    CHECK(m.panic().sm == 0);
    CHECK(m.invariant_error().empty());
}
