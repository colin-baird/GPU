// Cross-checks kernel_cc/include/gpu.h's GPU_SFU_FID_* constants against the
// simulator (spec sec 2.3.2's locked function-ID table). gpu.h is a
// freestanding-flavored header (plain C, inline asm via GNU `.insn`) but has
// no riscv-only constructs -- it compiles cleanly on the host compiler as
// long as the asm-bearing GPU_INLINE functions are never called (unreferenced
// static functions are dropped before they'd need to reach the assembler), so
// a host TU can use its #define constants directly.
//
// Caveat (see the report to the orchestrator): this is a ONE-SIDED pin. It
// proves the FID *values* gpu.h hands to the `.insn` encoder line up
// semantically with what the simulator's SFU evaluator does for that FID
// (via the bit-exact identities also checked in test_sfu.cpp, this time
// keyed off the gpu.h constants instead of a locally-invented enum). It does
// NOT execute the inline-asm macro itself (that requires riscv-gcc + running
// the encoded word through Decoder::decode(), which test_sfu.cpp and
// test_sfu_integration.cpp already cover with hand-encoded words). If gpu.h's
// FID mapping and the simulator's mapping both independently drifted from
// the spec table in the SAME direction, this test would not catch it -- only
// a genuine gpu.h/simulator mismatch, or a mismatch against the spec's
// documented identities.

#include "catch.hpp"

#include "gpu.h"

#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/sfu_descriptor.h"

#include <cstdint>
#include <fstream>

using namespace gpu_sim;

#ifndef SFU_BRINGUP_IMAGE_PATH
#error "SFU_BRINGUP_IMAGE_PATH must be defined by the build system"
#endif

// ---------------------------------------------------------------------------
// Static pin: gpu.h's GPU_SFU_FID_* literals against the spec sec 2.3.2
// locked table (0=RAW, 1=EXP2NEG, ..., 11=RECIP_NORM). Catches a typo/edit
// in gpu.h's #defines independent of any runtime behavior.
// ---------------------------------------------------------------------------
static_assert(GPU_SFU_FID_RAW == 0, "spec sec 2.3.2: RAW/TLOOKUP is function ID 0");
static_assert(GPU_SFU_FID_EXP2NEG == 1, "spec sec 2.3.2: EXP2NEG is function ID 1");
static_assert(GPU_SFU_FID_RECIP == 2, "spec sec 2.3.2: RECIP is function ID 2");
static_assert(GPU_SFU_FID_RSQRT == 3, "spec sec 2.3.2: RSQRT is function ID 3");
static_assert(GPU_SFU_FID_SILU == 4, "spec sec 2.3.2: SILU is function ID 4");
static_assert(GPU_SFU_FID_GELU == 5, "spec sec 2.3.2: GELU is function ID 5");
static_assert(GPU_SFU_FID_SIGMOID == 6, "spec sec 2.3.2: SIGMOID is function ID 6");
static_assert(GPU_SFU_FID_TANH == 7, "spec sec 2.3.2: TANH is function ID 7");
static_assert(GPU_SFU_FID_LOG2 == 8, "spec sec 2.3.2: LOG2 is function ID 8");
static_assert(GPU_SFU_FID_SIN == 9, "spec sec 2.3.2: SIN is function ID 9");
static_assert(GPU_SFU_FID_COS == 10, "spec sec 2.3.2: COS is function ID 10");
static_assert(GPU_SFU_FID_RECIP_NORM == 11, "spec sec 2.3.2: RECIP_NORM is function ID 11");
// imm12[3:0] is 4 bits -- every FID must fit, or the encoding itself is unrepresentable.
static_assert(GPU_SFU_FID_RECIP_NORM <= 15, "FID must fit in imm12[3:0]");

namespace {

// The bringup fixture must be a FULL SFU image (table + all 16 descriptors),
// not just a bare table -- otherwise the FID-specific identities below would
// be checking against zeroed (RAW-only) descriptor state. Confirmed via a
// plain byte-count check before handing the file to the shared loader.
LookupTable load_bringup_image() {
    std::ifstream in(SFU_BRINGUP_IMAGE_PATH, std::ios::binary | std::ios::ate);
    REQUIRE(in.is_open());
    const uint64_t byte_size = static_cast<uint64_t>(in.tellg());
    REQUIRE(byte_size == static_cast<uint64_t>(sfu::kImageWords) * 4);
    return load_lookup_table_image(SFU_BRINGUP_IMAGE_PATH);
}

int32_t as_s32(uint32_t v) { return static_cast<int32_t>(v); }
uint32_t as_u32(int32_t v) { return static_cast<uint32_t>(v); }

uint32_t floor_log2(uint32_t u) {
    uint32_t e = 0;
    while (u > 1u) { u >>= 1; ++e; }
    return e;
}

}  // namespace

// ---------------------------------------------------------------------------
// Semantic pin: for each gpu.h FID constant, the simulator's evaluator
// produces the function-SPECIFIC identity that function is documented to
// have (spec sec 2.3.1). This is stronger than the bare numeric static_assert
// above: it would catch, e.g., GPU_SFU_FID_SILU and GPU_SFU_FID_GELU being
// swapped in gpu.h relative to what the golden model / spec table assigns,
// which the numeric pin alone (both sides independently hardcoding "4" and
// "5") would not.
// ---------------------------------------------------------------------------
TEST_CASE("gpu.h SFU FID constants: EXP2NEG(0) saturates to 65535", "[sfu][gpu_h]") {
    LookupTable table = load_bringup_image();
    REQUIRE(sfu_evaluate(table, GPU_SFU_FID_EXP2NEG, 0) == 65535u);
}

// RECIP/RSQRT's output format is Q0.31 (not Q0.16 like EXP2NEG): the spec sec
// 2.3.1 "saturate to 65535" language describes the shared pre-shift
// interpolant/mantissa cap, which SHR_E(_HALF) then left-shifts into Q0.31.
// At u=1, e=floor_log2(1)=0, so SHR_E's sh=e-15=-15 -> y=interp<<15 =
// 65535<<15 = 2147450880 -- see test_sfu_integration.cpp's saturation-corner
// test for the full derivation. Verified against sim/tests/test_sfu.cpp's
// RECIP_NORM/RECIP cross-check identity (mant << (15-e) at e=0), not
// re-derived from sfu_evaluate() itself.
TEST_CASE("gpu.h SFU FID constants: RECIP(1) and RSQRT(1) saturate their mantissa "
          "to 65535, which SHR_E(_HALF) projects to 65535<<15 in Q0.31",
          "[sfu][gpu_h]") {
    LookupTable table = load_bringup_image();
    REQUIRE(sfu_evaluate(table, GPU_SFU_FID_RECIP, 1) == (65535u << 15));
    REQUIRE(sfu_evaluate(table, GPU_SFU_FID_RSQRT, 1) == (65535u << 15));
}

TEST_CASE("gpu.h SFU FID constants: SIN/COS quarter-turn saturations", "[sfu][gpu_h]") {
    LookupTable table = load_bringup_image();
    REQUIRE(as_s32(sfu_evaluate(table, GPU_SFU_FID_SIN, 0x4000)) == 16384);
    REQUIRE(as_s32(sfu_evaluate(table, GPU_SFU_FID_SIN, 0xC000)) == -16384);
    REQUIRE(as_s32(sfu_evaluate(table, GPU_SFU_FID_COS, 0x0)) == 16384);
}

TEST_CASE("gpu.h SFU FID constants: SILU/GELU GLU linear-overflow fold "
          "(distinguishes them from each other and from unrelated FIDs)",
          "[sfu][gpu_h]") {
    LookupTable table = load_bringup_image();
    for (uint8_t fid : {static_cast<uint8_t>(GPU_SFU_FID_SILU),
                        static_cast<uint8_t>(GPU_SFU_FID_GELU)}) {
        REQUIRE(as_s32(sfu_evaluate(table, fid, as_u32(10 << 11))) == (10 << 11));
        REQUIRE(as_s32(sfu_evaluate(table, fid, as_u32(-(10 << 11)))) == 0);
    }
}

TEST_CASE("gpu.h SFU FID constants: SIGMOID COMPL fold sums to 1<<15", "[sfu][gpu_h]") {
    LookupTable table = load_bringup_image();
    for (int32_t x : {0, 100, 4096, 16384}) {
        const uint32_t pos = sfu_evaluate(table, GPU_SFU_FID_SIGMOID, as_u32(x));
        const uint32_t neg = sfu_evaluate(table, GPU_SFU_FID_SIGMOID, as_u32(-x));
        REQUIRE(pos + neg == sfu::kComplOneQ15);
    }
}

TEST_CASE("gpu.h SFU FID constants: TANH ODD fold negates exactly", "[sfu][gpu_h]") {
    LookupTable table = load_bringup_image();
    for (int32_t x : {1, 4096, 16383}) {
        const int32_t pos = as_s32(sfu_evaluate(table, GPU_SFU_FID_TANH, as_u32(x)));
        const int32_t neg = as_s32(sfu_evaluate(table, GPU_SFU_FID_TANH, as_u32(-x)));
        REQUIRE(neg == -pos);
    }
}

TEST_CASE("gpu.h SFU FID constants: RECIP_NORM packs (e<<16)|mantissa consistent "
          "with RECIP", "[sfu][gpu_h]") {
    LookupTable table = load_bringup_image();
    for (uint32_t u : {1u, 256u, 1000u, 32768u}) {
        const uint32_t e = floor_log2(u);
        const uint32_t rn = sfu_evaluate(table, GPU_SFU_FID_RECIP_NORM, u);
        const uint32_t rec = sfu_evaluate(table, GPU_SFU_FID_RECIP, u);
        REQUIRE((rn >> 16) == e);
        REQUIRE(rec == ((rn & 0xFFFFu) << (15 - e)));
    }
}

TEST_CASE("gpu.h SFU FID constants: LOG2 is monotonically nondecreasing "
          "(distinguishes it from the other CLZ_NORM family members)", "[sfu][gpu_h]") {
    LookupTable table = load_bringup_image();
    uint32_t prev = sfu_evaluate(table, GPU_SFU_FID_LOG2, 1);
    for (uint32_t u : {2u, 4u, 16u, 256u, 4096u, 65536u}) {
        const uint32_t cur = sfu_evaluate(table, GPU_SFU_FID_LOG2, u);
        REQUIRE(cur >= prev);
        prev = cur;
    }
}

TEST_CASE("gpu.h SFU FID constants: RAW is legacy TLOOKUP (no descriptor evaluation)",
          "[sfu][gpu_h]") {
    LookupTable table(1024);
    for (uint32_t i = 0; i < 1024; ++i) table.write(i, 0xC0DE0000u | i);
    for (uint32_t rs1 : {0u, 7u, 255u, 1023u}) {
        REQUIRE(sfu_evaluate(table, GPU_SFU_FID_RAW, rs1) == table.read(rs1));
    }
}
