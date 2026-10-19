// Adversarial functional-model tests for the asynchronous copy engine's ISA
// surface: CPASYNC / CPSHAPE / CPWAIT (custom-2 funct3 0x4/0x5/0x6), the
// per-warp copy shape register, the LINEAR and TILE destination address
// functions, and the PANIC_COPY_DESC (0xB) descriptor-legality contract.
//
// Scope: FunctionalModel::execute() ONLY. The timing-model copy engine is
// tested separately (test_copy_engine.cpp and peers), so nothing here runs a
// kernel through the timing model or the runner -- the architectural claim
// under test is that a CPASYNC commits the WHOLE copy at issue, in program
// order, exactly like TMMA.
//
// Claim map:
//   LINEAR addressing   -> "CopyEngine ISA: LINEAR copy ..."
//   TILE addressing     -> "CopyEngine ISA: TILE copy ..." (x3, incl. bijection
//                          and the TMMA-interop end-to-end check)
//   Shape snapshot      -> "CopyEngine ISA: CPSHAPE is snapshotted ..."
//   Shape scope/reset   -> "CopyEngine ISA: copy shape is per-warp ...",
//                          "... init_kernel()/reset() clears the copy shape"
//   Legality (0xB)      -> "CopyEngine ISA: illegal descriptors panic ..." (+
//                          the no-CPSHAPE and effect-suppression cases)
//   Row fits the file   -> the covering-line rows of both legality tables, and
//                          "CopyEngine ISA: the row-length rule faults at the
//                          CPASYNC ..."
//   Global OOB (0x7)    -> "CopyEngine ISA: out-of-bounds source ..."
//   Warp uniformity     -> "CopyEngine ISA: partial active mask panics ..."
//   CPWAIT no-op        -> "CopyEngine ISA: CPWAIT is an architectural no-op"

#include "catch.hpp"

#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"
#include "rv32_encode.h"

#include <cstdint>
#include <set>
#include <vector>

using namespace gpu_sim;

namespace {

// --- encoding helpers -------------------------------------------------------
// The positional encoders, ADDI / BLT / SETRPC, and the three copy-engine
// mnemonics (CPASYNC / CPSHAPE / CPWAIT) all come from rv32_encode.h; only the
// tensor mnemonics this file needs are local.

uint32_t encode_csrrs_lane_id(uint32_t rd) {
    return i_type(isa::CSR_LANE_ID, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
}
uint32_t encode_tmma(uint32_t rs1, uint32_t rd_field, int32_t row, bool hi) {
    return i_type(row, rs1, hi ? isa::FUNCT3_TMMA_HI : isa::FUNCT3_TMMA_LO,
                  rd_field, isa::OP_TENSOR);
}
uint32_t encode_tmemrd(uint32_t rd, int32_t row) {
    return i_type(row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}

SimConfig make_config(uint32_t num_warps = 1) {
    SimConfig c;
    c.num_warps = num_warps;
    c.start_pc = 0;
    // The covering-line tables below are derived at an eight-buffer file
    // (see "covering-line geometry"), pinned here rather than inherited from
    // the SimConfig default so the tables stay exact if the default moves.
    c.copy_engine_max_inflight = 8;
    return c;
}

uint32_t lane_range_mask(uint32_t lo, uint32_t hi) {
    uint32_t m = 0;
    for (uint32_t l = lo; l <= hi; ++l) m |= (1u << l);
    return m;
}

// Deterministic non-zero global-memory pattern. Never 0, so "this SMEM byte was
// written" and "this SMEM byte is untouched" are distinguishable.
uint8_t pattern(uint32_t addr) {
    return static_cast<uint8_t>((addr * 31u + 7u) | 1u);
}

// The value an untouched scratchpad byte holds: the model's power-up poison
// (SharedMemory::kPoisonWord), since nothing clears the scratchpad (spec 6.6).
uint8_t untouched(uint32_t addr) {
    return static_cast<uint8_t>(SharedMemory::kPoisonWord >> ((addr & 3u) * 8u));
}
void fill_global(FlatMemory& mem, uint32_t base, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes; ++i) mem.write8(base + i, pattern(base + i));
}

// The TILE destination address, recomputed here as an independent closed
// form rather than by calling isa::copy_tile_dest_addr() -- the point of the TILE
// tests is that the model's walk matches an INDEPENDENT statement of the
// layout (plain row-major grouped address, then the self-keyed XOR swizzle).
uint32_t ref_tile_dest(uint32_t dest_base, uint32_t row_bytes, uint32_t r,
                       uint32_t j) {
    uint32_t d = dest_base + (r / 16u) * (row_bytes / 16u) * 256u +
                 (j / 16u) * 256u + (r % 16u) * 16u + (j % 16u);
    return d ^ ((d >> 4) & 0x70u);
}

// --- covering-line geometry -------------------------------------------------
// The "a row fits the line-buffer file" rule (spec sec 2.7.2) is evaluated
// against the geometry these fixtures pin in make_config(): cache_line_size_bytes =
// 128 and copy_engine_max_inflight = 8. A row is legal iff
//   ceil((offset_in_line + L) / 128) <= 8   <=>   offset_in_line + L <= 1024,
// where offset_in_line = (G + r*S) mod 128 for EVERY row r. The worst
// word-aligned offset is 124 (S % 4 == 0 and G % 4 == 0 make 125..127
// unreachable), which caps L at 900 there and at 1024 at a line-aligned G.
// Every table row below is derived from that inequality alone -- the spec's
// arithmetic, not the model's.
constexpr uint32_t kLineBytes = 128;
constexpr uint32_t kInflightBudget = 8;
constexpr uint32_t kWorstOffset = kLineBytes - 4;              // 124
constexpr uint32_t kGLineAligned = 0x1000;                     // offset 0
constexpr uint32_t kGWorstOffset = kGLineAligned + kWorstOffset;  // offset 124
// L bounds that follow, at the two offsets the tables pin.
constexpr uint32_t kMaxLAtWorstOffset = 900;   // 124 + 900 == 1024
constexpr uint32_t kMaxLAtLineAligned = 1024;  //   0 + 1024 == 1024

// The tables are only meaningful at the geometry they were derived for.
void require_fixture_geometry(const SimConfig& c) {
    REQUIRE(c.cache_line_size_bytes == kLineBytes);
    REQUIRE(c.copy_engine_max_inflight == kInflightBudget);
}

// A one-instruction program: CPASYNC with G in x1 and D in x2.
struct CopyFixture {
    SimConfig config;
    FunctionalModel model;

    CopyFixture(uint32_t gsrc, uint32_t sdst, uint32_t stride, uint32_t rows,
                uint32_t row_bytes, uint32_t mode, uint32_t src_bytes = 0)
        : config(make_config()), model(config) {
        config.kernel_args[0] = stride;                              // x1 = S
        config.kernel_args[1] = isa::pack_copy_shape(rows, row_bytes, mode);   // x2 = packed
        config.kernel_args[2] = gsrc;                                // x3 = G
        config.kernel_args[3] = sdst;                                // x4 = D
        model.init_kernel(config);
        if (src_bytes > 0) fill_global(model.memory(), gsrc, src_bytes);
        model.instruction_memory().write(0, CPSHAPE(1, 2));
        model.instruction_memory().write(1, CPASYNC(3, 4));
    }

    void run() {
        model.execute(0, 0);
        model.execute(0, 4);
    }
};

}  // namespace

// ===========================================================================
// LINEAR mode
// ===========================================================================

TEST_CASE("CopyEngine ISA: LINEAR copy packs strided global rows contiguously",
          "[functional][copy]") {
    // R = 4 rows of L = 64 bytes, read at global stride S = 128 (so half of
    // each source stride is skipped -- a real 2D sub-tile, not a memcpy) and
    // packed at D + r*L.
    const uint32_t kGsrc = 0x2000, kSdst = 0x400;
    const uint32_t kRows = 4, kRowBytes = 64, kStride = 128;
    CopyFixture f(kGsrc, kSdst, kStride, kRows, kRowBytes,
                  isa::COPY_MODE_LINEAR, kRows * kStride);
    f.run();
    REQUIRE_FALSE(f.model.is_panicked());

    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t j = 0; j < kRowBytes; ++j) {
            const uint32_t src = kGsrc + r * kStride + j;
            REQUIRE(f.model.shared_memory().read_byte(kSdst + r * kRowBytes + j)
                    == pattern(src));
        }
    }
    // The skipped half of every source row must NOT appear anywhere in the
    // destination extent, and the byte just past the destination is untouched.
    const uint32_t past_end = kSdst + kRows * kRowBytes;
    REQUIRE(f.model.shared_memory().read_byte(past_end) == untouched(past_end));
    REQUIRE(f.model.shared_memory().read_byte(kSdst - 1) == untouched(kSdst - 1));
}

TEST_CASE("CopyEngine ISA: LINEAR single-row minimum descriptor (R=1, L=4)",
          "[functional][copy]") {
    // The smallest legal descriptor: exactly one 4-byte word.
    const uint32_t kGsrc = 0x1000, kSdst = 0x80;
    CopyFixture f(kGsrc, kSdst, /*stride=*/4, /*rows=*/1, /*row_bytes=*/4,
                  isa::COPY_MODE_LINEAR, 64);
    f.run();
    REQUIRE_FALSE(f.model.is_panicked());
    for (uint32_t j = 0; j < 4; ++j) {
        REQUIRE(f.model.shared_memory().read_byte(kSdst + j) == pattern(kGsrc + j));
    }
    REQUIRE(f.model.shared_memory().read_byte(kSdst + 4) == untouched(kSdst + 4));
}

// ===========================================================================
// TILE mode
// ===========================================================================

TEST_CASE("CopyEngine ISA: TILE copy matches the independent swizzled grouped "
          "layout byte for byte",
          "[functional][copy]") {
    // 32 source rows x 64 bytes: two row-groups of four 256-B tile slots each,
    // i.e. every term of the closed form (group stride, chunk stride,
    // within-tile row, byte-in-chunk) is exercised, and the XOR swizzle sees
    // several distinct tile keys T.
    const uint32_t kGsrc = 0x4000, kSdst = 0x1000;  // 256-B aligned destination
    const uint32_t kRows = 32, kRowBytes = 64, kStride = 96;
    CopyFixture f(kGsrc, kSdst, kStride, kRows, kRowBytes, isa::COPY_MODE_TILE,
                  kRows * kStride);
    f.run();
    REQUIRE_FALSE(f.model.is_panicked());

    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t j = 0; j < kRowBytes; ++j) {
            const uint32_t dest = ref_tile_dest(kSdst, kRowBytes, r, j);
            REQUIRE(f.model.shared_memory().read_byte(dest)
                    == pattern(kGsrc + r * kStride + j));
        }
    }
}

TEST_CASE("CopyEngine ISA: TILE destinations are a per-tile bijection",
          "[functional][copy]") {
    // The property the spec 2.2 swizzle rests on (the C++ restatement of
    // tools/tensor_layout_check.py's per-tile bijection check): within each
    // 256-B tile slot the copy writes all 256 byte offsets exactly once, so no
    // source byte is dropped and none is written twice. If the XOR were not a
    // permutation, some byte would collide and the count would break.
    const uint32_t kSdst = 0x1000, kRows = 32, kRowBytes = 64;
    const uint32_t kTiles = (kRows / 16) * (kRowBytes / 16);
    std::vector<std::set<uint32_t>> seen(kTiles);
    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t j = 0; j < kRowBytes; ++j) {
            const uint32_t dest = ref_tile_dest(kSdst, kRowBytes, r, j);
            REQUIRE(dest >= kSdst);
            const uint32_t tile = (dest - kSdst) / 256u;
            REQUIRE(tile < kTiles);
            REQUIRE(seen[tile].insert((dest - kSdst) % 256u).second);
        }
    }
    for (uint32_t t = 0; t < kTiles; ++t) REQUIRE(seen[t].size() == 256u);
    // And the shared helper the functional model uses agrees with the
    // independent reference everywhere.
    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t j = 0; j < kRowBytes; ++j) {
            REQUIRE(isa::copy_tile_dest_addr(kSdst, kRowBytes, r, j)
                    == ref_tile_dest(kSdst, kRowBytes, r, j));
        }
    }
}

TEST_CASE("CopyEngine ISA: TILE-staged operands feed TMMA directly",
          "[functional][copy][tensor]") {
    // End-to-end interop: the whole point of TILE mode is that the engine
    // produces exactly the layout the tensor streamer reads. Stage a 16x16 A
    // tile and a 16x16 B tile out of global memory with two CPASYNCs, then run
    // TMMA.LO + TMEMRD and compare against the plain integer matmul of the
    // same source bytes. A wrong row permutation would silently reorder A's
    // rows / B's k-index and break the product.
    auto config = make_config();
    const uint32_t kA = 0x8000, kB = 0x9000;   // global sources
    const uint32_t kASmem = 0x0000, kBSmem = 0x0100;  // 256-B tile slots
    config.kernel_args[0] = 16;                                    // x1 = S
    config.kernel_args[1] = isa::pack_copy_shape(16, 16, isa::COPY_MODE_TILE);  // x2
    config.kernel_args[2] = kA;      // x3
    config.kernel_args[3] = kASmem;  // x4
    config.kernel_args[4] = kB;      // x5
    config.kernel_args[5] = kBSmem;  // x6
    FunctionalModel model(config);
    model.init_kernel(config);

    auto a_val = [](uint32_t i, uint32_t k) {
        return static_cast<int8_t>(static_cast<int32_t>((i * 3 + k) % 7) - 3);
    };
    auto b_val = [](uint32_t k, uint32_t j) {
        return static_cast<int8_t>(static_cast<int32_t>((k + j * 2) % 5) - 2);
    };
    for (uint32_t i = 0; i < 16; ++i) {
        for (uint32_t k = 0; k < 16; ++k) {
            model.memory().write8(kA + i * 16 + k,
                                  static_cast<uint8_t>(a_val(i, k)));
            model.memory().write8(kB + i * 16 + k,
                                  static_cast<uint8_t>(b_val(i, k)));
        }
    }

    model.instruction_memory().write(0, CPSHAPE(1, 2));
    model.instruction_memory().write(1, CPASYNC(3, 4));
    model.instruction_memory().write(2, CPASYNC(5, 6));
    model.instruction_memory().write(3, encode_tmma(4, 6, 0, /*hi=*/false));
    model.instruction_memory().write(4, encode_tmemrd(7, 0));
    for (uint32_t i = 0; i < 4; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());

    for (uint32_t row = 0; row < 16; ++row) {
        model.instruction_memory().write(4, encode_tmemrd(7, static_cast<int32_t>(row)));
        auto evt = model.execute(0, 16);
        for (uint32_t col = 0; col < 16; ++col) {
            int32_t expect = 0;
            for (uint32_t k = 0; k < 16; ++k) {
                expect += static_cast<int32_t>(a_val(row, k)) *
                          static_cast<int32_t>(b_val(k, col));
            }
            REQUIRE(static_cast<int32_t>(evt.results[col]) == expect);
        }
    }
}

// ===========================================================================
// CPSHAPE semantics
// ===========================================================================

TEST_CASE("CopyEngine ISA: CPSHAPE is snapshotted at CPASYNC, not applied "
          "retroactively",
          "[functional][copy]") {
    // Order: CPSHAPE A, CPASYNC, CPSHAPE B, (second) CPASYNC. The first copy
    // must have used shape A even though B was written before the test looks --
    // a descriptor already issued is immutable.
    auto config = make_config();
    const uint32_t kGsrc = 0x3000, kD1 = 0x200, kD2 = 0x600;
    config.kernel_args[0] = 8;                                        // x1 = S_A
    config.kernel_args[1] = isa::pack_copy_shape(2, 8, isa::COPY_MODE_LINEAR);  // x2 = A
    config.kernel_args[2] = kGsrc;                                    // x3 = G
    config.kernel_args[3] = kD1;                                      // x4
    config.kernel_args[4] = isa::pack_copy_shape(4, 16, isa::COPY_MODE_LINEAR); // x5 = B
    config.kernel_args[5] = kD2;                                      // x6
    FunctionalModel model(config);
    model.init_kernel(config);
    fill_global(model.memory(), kGsrc, 256);

    model.instruction_memory().write(0, CPSHAPE(1, 2));   // shape A
    model.instruction_memory().write(1, CPASYNC(3, 4));   // copy #1
    model.instruction_memory().write(2, CPSHAPE(1, 5));   // shape B
    model.instruction_memory().write(3, CPASYNC(3, 6));   // copy #2
    for (uint32_t i = 0; i < 4; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());

    // Copy #1 used shape A: exactly 2 rows x 8 bytes at stride 8 = 16 bytes.
    for (uint32_t i = 0; i < 16; ++i) {
        REQUIRE(model.shared_memory().read_byte(kD1 + i) == pattern(kGsrc + i));
    }
    // Byte 16 would have been written had shape B (4x16 = 64 bytes) been
    // applied retroactively.
    REQUIRE(model.shared_memory().read_byte(kD1 + 16) == untouched(kD1 + 16));
    // Copy #2 used shape B: 4 rows x 16 bytes, still at the stride-8 CPSHAPE A
    // left in rs1 (only the packed word changed), so the source rows overlap.
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t j = 0; j < 16; ++j) {
            REQUIRE(model.shared_memory().read_byte(kD2 + r * 16 + j)
                    == pattern(kGsrc + r * 8 + j));
        }
    }
    REQUIRE(model.shared_memory().read_byte(kD2 + 64) == untouched(kD2 + 64));
}

TEST_CASE("CopyEngine ISA: copy shape is per-warp and does not cross-talk",
          "[functional][copy]") {
    auto config = make_config(/*num_warps=*/2);
    const uint32_t kGsrc = 0x3000, kD0 = 0x200, kD1 = 0x600;
    config.kernel_args[0] = 4;                                        // x1 = S
    config.kernel_args[1] = isa::pack_copy_shape(1, 4, isa::COPY_MODE_LINEAR);  // x2
    config.kernel_args[2] = kGsrc;                                    // x3
    config.kernel_args[3] = kD0;                                      // x4
    config.kernel_args[4] = isa::pack_copy_shape(8, 32, isa::COPY_MODE_LINEAR); // x5
    config.kernel_args[5] = kD1;                                      // x6
    FunctionalModel model(config);
    model.init_kernel(config);
    fill_global(model.memory(), kGsrc, 1024);

    model.instruction_memory().write(0, CPSHAPE(1, 2));   // warp 0: 1x4
    model.instruction_memory().write(1, CPSHAPE(1, 5));   // warp 1: 8x32
    model.instruction_memory().write(2, CPASYNC(3, 4));   // warp 0
    model.instruction_memory().write(3, CPASYNC(3, 6));   // warp 1
    model.execute(0, 0);
    model.execute(1, 4);
    model.execute(0, 8);
    model.execute(1, 12);
    REQUIRE_FALSE(model.is_panicked());

    // Warp 0's copy stayed 4 bytes; warp 1's shape did not leak into it.
    REQUIRE(model.shared_memory().read_byte(kD0 + 3) == pattern(kGsrc + 3));
    REQUIRE(model.shared_memory().read_byte(kD0 + 4) == untouched(kD0 + 4));
    // Warp 1 copied 8 rows x 32 bytes at stride 4 (overlapping source rows --
    // legal, and it proves warp 1 used its OWN shape, not warp 0's 1x4).
    REQUIRE(model.shared_memory().read_byte(kD1 + 8 * 32 - 1)
            == pattern(kGsrc + 7 * 4 + 31));
    REQUIRE(model.shared_memory().read_byte(kD1 + 8 * 32) == untouched(kD1 + 8 * 32));
}

TEST_CASE("CopyEngine ISA: init_kernel()/reset() clears the copy shape",
          "[functional][copy][panic]") {
    // The reset shape is all-zero, which is deliberately ILLEGAL (R = 0), so a
    // CPASYNC that inherits a previous launch's shape is impossible: it faults
    // instead.
    auto config = make_config();
    config.kernel_args[0] = 4;                                        // x1 = S
    config.kernel_args[1] = isa::pack_copy_shape(1, 4, isa::COPY_MODE_LINEAR);  // x2
    config.kernel_args[2] = 0x1000;                                   // x3 = G
    config.kernel_args[3] = 0x100;                                    // x4 = D
    FunctionalModel model(config);
    model.init_kernel(config);
    model.instruction_memory().write(0, CPSHAPE(1, 2));
    model.instruction_memory().write(1, CPASYNC(3, 4));
    model.execute(0, 0);
    model.execute(0, 4);
    REQUIRE_FALSE(model.is_panicked());

    // Re-launch, then issue the CPASYNC alone.
    model.init_kernel(config);
    model.execute(0, 4);
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_cause() == isa::PANIC_COPY_DESC);
    REQUIRE(model.panic_pc() == 4);
}

TEST_CASE("CopyEngine ISA: CPASYNC before any CPSHAPE panics (cause 0xB)",
          "[functional][copy][panic]") {
    auto config = make_config();
    config.kernel_args[2] = 0x1000;  // x3 = G
    config.kernel_args[3] = 0x100;   // x4 = D
    FunctionalModel model(config);
    model.init_kernel(config);
    model.instruction_memory().write(0, CPASYNC(3, 4));
    model.execute(0, 0);
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_cause() == isa::PANIC_COPY_DESC);
}

// ===========================================================================
// Descriptor legality (PANIC_COPY_DESC, cause 0xB)
// ===========================================================================

TEST_CASE("CopyEngine ISA: illegal descriptors panic with cause 0xB",
          "[functional][copy][panic]") {
    struct Case {
        const char* name;
        uint32_t stride, rows, row_bytes, mode, gsrc, sdst;
    };
    // Each row violates exactly ONE rule; every other field is legal, so a
    // panic can only be attributed to the named violation.
    const Case cases[] = {
        {"R = 0",              64, 0,  64, isa::COPY_MODE_LINEAR, 0x1000, 0x100},
        {"L = 0",              64, 4,   0, isa::COPY_MODE_LINEAR, 0x1000, 0x100},
        {"L < 4",              64, 4,   2, isa::COPY_MODE_LINEAR, 0x1000, 0x100},
        {"L % 4 != 0",         64, 4,   6, isa::COPY_MODE_LINEAR, 0x1000, 0x100},
        {"S % 4 != 0",         66, 4,  64, isa::COPY_MODE_LINEAR, 0x1000, 0x100},
        {"G % 4 != 0",         64, 4,  64, isa::COPY_MODE_LINEAR, 0x1002, 0x100},
        {"LINEAR D % 4 != 0",  64, 4,  64, isa::COPY_MODE_LINEAR, 0x1000, 0x102},
        {"TILE L % 16 != 0",   64, 16, 20, isa::COPY_MODE_TILE,   0x1000, 0x100},
        {"TILE D % 256 != 0",  64, 16, 64, isa::COPY_MODE_TILE,   0x1000, 0x110},
        {"reserved mode 2",    64, 4,  64, 2,                     0x1000, 0x100},
        {"reserved mode 15",   64, 4,  64, 15,                    0x1000, 0x100},

        // ---- "a row fits the line-buffer file" (spec sec 2.7.2) -----------
        // Every row here needs NINE 128-B line buffers where the file holds
        // eight, and violates nothing else. The engine holds a row's whole
        // covering set until the row is written, so these could not assemble
        // at all -- they fault at issue rather than running slowly.
        //
        // The bound is a function of the intra-line OFFSET, not of L alone:
        // at the worst word-aligned offset (124) the cap is 900, and L % 4 == 0
        // makes 901..903 unencodable, so 904 is the first illegal length there.
        {"L = 904 at the worst word-aligned offset (124)",
         1024, 1, kMaxLAtWorstOffset + 4, isa::COPY_MODE_LINEAR,
         kGWorstOffset, 0x100},
        // ... while at a line-aligned G the cap is 1024, so only 1028 fails.
        {"L = 1028 at a line-aligned G",
         1024, 1, kMaxLAtLineAligned + 4, isa::COPY_MODE_LINEAR,
         kGLineAligned, 0x100},
        // THE WORST ROW IS NOT ROW 0. S = 4 off a line-aligned G walks the
        // offset up by 4 per row: row 0 sits at 0 (904 fits in eight lines)
        // and row 31 at 124 (it does not). A check that probed only row 0 --
        // or only the first few rows -- would wrongly admit this.
        {"S = 4, R = 32: row 31 (offset 124) overflows though row 0 fits",
         4, 32, kMaxLAtWorstOffset + 4, isa::COPY_MODE_LINEAR,
         kGLineAligned, 0x100},
        // The same claim at the minimum row count that can express it: S = 64
        // gives period 2, so row 1 sits at offset 64 and is the only offender.
        {"S = 64, R = 2: row 1 (offset 64) overflows though row 0 fits",
         64, 2, 964, isa::COPY_MODE_LINEAR, kGLineAligned, 0x100},
        // S = 0 pins every row at row 0's offset (period 1), so the row-0
        // bound is the whole descriptor's bound.
        {"S = 0, L = 904 with every row at offset 124",
         0, 8, kMaxLAtWorstOffset + 4, isa::COPY_MODE_LINEAR,
         kGWorstOffset, 0x100},
        // TILE mode obeys the same capacity rule, but its own L % 16 == 0 rule
        // moves the boundary: 912 is the first 16-B multiple past 900. D is
        // 256-B aligned and L is a 16-B multiple, so the covering-line rule is
        // the only violation.
        {"TILE L = 912 at offset 124",
         1024, 16, 912, isa::COPY_MODE_TILE, kGWorstOffset, 0x1000},
    };
    require_fixture_geometry(make_config());
    for (const Case& c : cases) {
        INFO("descriptor violation: " << c.name);
        CopyFixture f(c.gsrc, c.sdst, c.stride, c.rows, c.row_bytes, c.mode,
                      /*src_bytes=*/4096);
        f.run();
        REQUIRE(f.model.is_panicked());
        REQUIRE(f.model.panic_cause() == isa::PANIC_COPY_DESC);
        REQUIRE(f.model.panic_pc() == 4);   // the CPASYNC, not the CPSHAPE
        REQUIRE(f.model.panic_warp() == 0);
    }
}

TEST_CASE("CopyEngine ISA: a panicking descriptor writes nothing",
          "[functional][copy][panic]") {
    // Legality is checked BEFORE any byte moves: no partial copy is observable
    // (the TMMA operand-alignment precedent).
    const uint32_t kGsrc = 0x1000, kSdst = 0x102;  // LINEAR D misaligned
    CopyFixture f(kGsrc, kSdst, 64, 4, 64, isa::COPY_MODE_LINEAR, 4096);
    f.run();
    REQUIRE(f.model.panic_cause() == isa::PANIC_COPY_DESC);
    for (uint32_t i = 0; i < 512; ++i) {
        REQUIRE(f.model.shared_memory().read_byte(i) == untouched(i));
    }
}

TEST_CASE("CopyEngine ISA: the row-length rule faults at the CPASYNC with no "
          "prefix row written",
          "[functional][copy][panic]") {
    // WHEN the capacity rule is evaluated, and WHAT it may leave behind (spec
    // sec 2.7.2: "checked at issue ... the fault registers at issue on the
    // committed path with the descriptor's own writes suppressed -- no byte is
    // copied").
    //
    // Two separate claims, and the descriptor is chosen so both have teeth:
    //
    //   1. The check belongs to the CPASYNC, not to the CPSHAPE that latched
    //      the shape. CPSHAPE validates nothing (a shape is only illegal in
    //      combination with a base), so it must execute cleanly and the fault
    //      must land on the CPASYNC's PC.
    //   2. NOTHING is copied -- not even the rows that would have fitted. With
    //      S = 4 off a line-aligned G, rows 0..30 each fit the eight-buffer
    //      file on their own and only row 31 (offset 124) does not, so a model
    //      that validated each row as the walker reached it would have written
    //      31 rows x 904 B into the scratchpad before faulting. Zero bytes may
    //      appear anywhere.
    auto config = make_config();
    require_fixture_geometry(config);
    config.kernel_args[0] = 4;                       // x1 = S
    config.kernel_args[1] = isa::pack_copy_shape(32, kMaxLAtWorstOffset + 4,
                                                 isa::COPY_MODE_LINEAR);  // x2
    config.kernel_args[2] = kGLineAligned;           // x3 = G (offset 0)
    config.kernel_args[3] = 0x100;                   // x4 = D
    FunctionalModel model(config);
    model.init_kernel(config);
    fill_global(model.memory(), kGLineAligned, 8192);
    model.instruction_memory().write(0, CPSHAPE(1, 2));
    model.instruction_memory().write(1, CPASYNC(3, 4));

    // Claim 1: the CPSHAPE is clean, and the CPASYNC is what faults.
    model.execute(0, 0);
    REQUIRE_FALSE(model.is_panicked());
    const auto evt = model.execute(0, 4);
    REQUIRE(model.is_panicked());
    CHECK(model.panic_cause() == isa::PANIC_COPY_DESC);
    CHECK(model.panic_pc() == 4);
    CHECK(model.panic_warp() == 0);
    // The resolved descriptor still rides the trace event -- that capture is
    // pure observation, deliberately taken ahead of the legality gate so a
    // faulting descriptor stays visible to a trace consumer.
    CHECK(evt.decoded.type == InstructionType::COPY_ASYNC);
    CHECK(evt.copy_src_base == kGLineAligned);
    CHECK(evt.copy_row_stride == 4);

    // Claim 2: the WHOLE scratchpad is still at its power-up value -- no prefix
    // row, no partial row, no first word.
    for (uint32_t w = 0; w < model.shared_memory().num_words(); ++w) {
        REQUIRE(model.shared_memory().read32(w * 4) == SharedMemory::kPoisonWord);
    }
    // And no architectural side effect anywhere else: CPASYNC has no rd, so
    // every register still holds its launch argument (x1..x4) or zero.
    for (uint32_t r = 1; r < NUM_REGS; ++r) {
        const uint32_t expect = r <= 4 ? config.kernel_args[r - 1] : 0u;
        REQUIRE(model.register_file().read(0, 0, static_cast<uint8_t>(r))
                == expect);
    }
}

TEST_CASE("CopyEngine ISA: legal boundary descriptors do NOT panic",
          "[functional][copy]") {
    // The mirror of the table above: the exact boundary values that the rules
    // ALLOW must still copy (an over-strict check is as wrong as a missing one).
    struct Case {
        const char* name;
        uint32_t stride, rows, row_bytes, mode, gsrc, sdst;
    };
    const Case cases[] = {
        {"LINEAR minimum L = 4",      4,  1, 4,  isa::COPY_MODE_LINEAR,
         0x1000, 0x104},
        {"LINEAR S = 0 (broadcast)",  0,  4, 16, isa::COPY_MODE_LINEAR,
         0x1000, 0x100},
        {"TILE minimum L = 16",       16, 16, 16, isa::COPY_MODE_TILE,
         0x1000, 0x100},
        {"TILE R not a multiple of 16", 64, 8, 64, isa::COPY_MODE_TILE,
         0x1000, 0x100},

        // ---- "a row fits the line-buffer file", the ALLOWED side ----------
        // The exact mirrors of the illegal rows above. An over-strict capacity
        // check -- one that ignored the offset, or that probed rows the
        // descriptor does not have -- would reject these, and rejecting a
        // legal descriptor is as wrong as admitting an illegal one.
        //
        // 124 + 900 == 1024 == eight whole lines: the largest row the file can
        // hold at the worst word-aligned offset.
        {"L = 900 exactly fills the file at offset 124",
         1024, 1, kMaxLAtWorstOffset, isa::COPY_MODE_LINEAR,
         kGWorstOffset, 0x100},
        // The SAME L that overflows at offset 124 fits at a line-aligned G --
        // the bound is a property of the offset, not of L.
        {"L = 904 fits at a line-aligned G",
         1024, 1, kMaxLAtWorstOffset + 4, isa::COPY_MODE_LINEAR,
         kGLineAligned, 0x100},
        {"L = 1024 fills all eight buffers at a line-aligned G",
         1024, 2, kMaxLAtLineAligned, isa::COPY_MODE_LINEAR,
         kGLineAligned, 0x100},
        // S = 4, one row short of the offender: row 30 sits at offset 120 and
        // 120 + 904 == 1024 still fits. The R = 32 twin above must fault and
        // this one must not, which is what makes the probe count exact rather
        // than merely conservative.
        {"S = 4, R = 31: the worst row (offset 120) still fits",
         4, 31, kMaxLAtWorstOffset + 4, isa::COPY_MODE_LINEAR,
         kGLineAligned, 0x100},
        // R below the offset sequence's period: only the rows that EXIST are
        // probed (min(R, period)), so rows 0..7 (offsets 0..28) are the whole
        // question and the row-31 offset never arises.
        {"S = 4, R = 8: only the rows that exist are probed",
         4, 8, kMaxLAtWorstOffset + 4, isa::COPY_MODE_LINEAR,
         kGLineAligned, 0x100},
        // R far beyond the period, at the largest encodable R (12-bit field):
        // the offset sequence has repeated 128 times, and L = 900 clears the
        // worst offset it ever reaches, so the descriptor is legal however
        // long it runs.
        {"S = 4, R = 4095: the offset sequence never leaves its period",
         4, 4095, kMaxLAtWorstOffset, isa::COPY_MODE_LINEAR,
         kGLineAligned, 0x100},
        {"S = 64, R = 2: both offsets (0, 64) fit at L = 960",
         64, 2, 960, isa::COPY_MODE_LINEAR, kGLineAligned, 0x100},
        {"S = 0, L = 900 with every row at offset 124",
         0, 8, kMaxLAtWorstOffset, isa::COPY_MODE_LINEAR,
         kGWorstOffset, 0x100},
        // TILE's largest 16-B multiple that fits at offset 124 (124 + 896 ==
        // 1020, eight lines); its 912 twin above must fault.
        {"TILE L = 896 at offset 124",
         1024, 16, 896, isa::COPY_MODE_TILE, kGWorstOffset, 0x1000},
    };
    require_fixture_geometry(make_config());
    for (const Case& c : cases) {
        INFO("legal descriptor: " << c.name);
        CopyFixture f(c.gsrc, c.sdst, c.stride, c.rows, c.row_bytes, c.mode,
                      /*src_bytes=*/4096);
        f.run();
        REQUIRE_FALSE(f.model.is_panicked());
    }
}

TEST_CASE("CopyEngine ISA: the row-length bound scales with the geometry",
          "[functional][copy][panic]") {
    // "It scales with both parameters" (spec sec 2.7.2). The rule is
    // ceil((offset + L) / cache_line_size_bytes) <= copy_engine_max_inflight,
    // not a hard-coded 900/1024 -- so a build with a SMALLER buffer file
    // rejects rows the fixture geometry admits, at exactly the shrunken bound.
    // A check written against the default numbers would pass every case above
    // and fail every one here.
    struct Case { uint32_t inflight, row_bytes; bool legal; };
    const Case cases[] = {
        // Two 128-B buffers: a line-aligned row may be 256 B, no more.
        {2, 256, true},
        {2, 260, false},
        // The length the fixtures' eight-buffer file accepts is far past it.
        {2, kMaxLAtLineAligned, false},
        // Four buffers: the bound doubles again, and 260 becomes legal.
        {4, 260, true},
        {4, 512, true},
        {4, 516, false},
    };
    for (const Case& c : cases) {
        INFO("copy_engine_max_inflight = " << c.inflight
             << ", L = " << c.row_bytes << (c.legal ? " (legal)" : " (illegal)"));
        auto config = make_config();
        config.copy_engine_max_inflight = c.inflight;
        config.kernel_args[0] = 1024;                          // x1 = S
        config.kernel_args[1] = isa::pack_copy_shape(2, c.row_bytes,
                                                     isa::COPY_MODE_LINEAR);
        config.kernel_args[2] = kGLineAligned;                 // x3 = G
        config.kernel_args[3] = 0x100;                         // x4 = D
        FunctionalModel model(config);
        model.init_kernel(config);
        model.instruction_memory().write(0, CPSHAPE(1, 2));
        model.instruction_memory().write(1, CPASYNC(3, 4));
        model.execute(0, 0);
        model.execute(0, 4);
        if (c.legal) {
            REQUIRE_FALSE(model.is_panicked());
        } else {
            REQUIRE(model.is_panicked());
            REQUIRE(model.panic_cause() == isa::PANIC_COPY_DESC);
            REQUIRE(model.panic_pc() == 4);
        }
    }
}

TEST_CASE("CopyEngine ISA: out-of-bounds source panics with cause 0x7 and "
          "writes nothing",
          "[functional][copy][panic]") {
    auto config = make_config();
    const uint32_t kGsrc = config.external_memory_size_bytes - 64;
    config.kernel_args[0] = 64;                                        // x1 = S
    config.kernel_args[1] = isa::pack_copy_shape(4, 64, isa::COPY_MODE_LINEAR);  // x2
    config.kernel_args[2] = kGsrc;                                     // x3
    config.kernel_args[3] = 0x100;                                     // x4
    FunctionalModel model(config);
    model.init_kernel(config);
    model.instruction_memory().write(0, CPSHAPE(1, 2));
    model.instruction_memory().write(1, CPASYNC(3, 4));
    model.execute(0, 0);
    model.execute(0, 4);
    // Row 0 is exactly in bounds; rows 1..3 run off the end. The whole
    // descriptor is rejected -- not the first row copied and then a fault.
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_cause() == isa::PANIC_MEM_OOB);
    REQUIRE(model.panic_pc() == 4);
    for (uint32_t i = 0; i < 512; ++i) {
        REQUIRE(model.shared_memory().read_byte(0x100 + i) == untouched(0x100 + i));
    }
}

// ===========================================================================
// Warp uniformity and CPWAIT
// ===========================================================================

TEST_CASE("CopyEngine ISA: partial active mask panics (cause 0x3)",
          "[functional][copy][panic]") {
    // All three copy ops are warp-uniform (operands taken from lane 0), so any
    // of them inside a divergent region is a fatal PANIC_PARTIAL_MASK_OP.
    struct Case { const char* name; uint32_t instr; };
    const Case cases[] = {
        {"CPSHAPE", CPSHAPE(1, 2)},
        {"CPASYNC", CPASYNC(3, 4)},
        {"CPWAIT",  CPWAIT(0)},
    };
    for (const Case& c : cases) {
        INFO("uniform-only op under a partial mask: " << c.name);
        auto config = make_config();
        config.kernel_args[0] = 64;
        config.kernel_args[1] = isa::pack_copy_shape(4, 64, isa::COPY_MODE_LINEAR);
        config.kernel_args[2] = 0x1000;
        config.kernel_args[3] = 0x100;
        FunctionalModel model(config);
        model.init_kernel(config);
        // 0: x7=lane_id; 4: x8=16; 8: SETRPC arm; 12: BLT (divergent -- the
        // fall-through keeps lanes 16-31); 16: the op under test.
        model.instruction_memory().write(0, encode_csrrs_lane_id(7));
        model.instruction_memory().write(1, ADDI(8, 0, 16));
        model.instruction_memory().write(2, SETRPC(1000));
        model.instruction_memory().write(3, BLT(7, 8, 1000));
        model.instruction_memory().write(4, c.instr);
        for (uint32_t i = 0; i < 4; ++i) model.execute(0, i * 4);
        REQUIRE_FALSE(model.is_panicked());
        REQUIRE(model.active_mask(0) == lane_range_mask(16, 31));

        model.execute(0, 16);
        REQUIRE(model.is_panicked());
        REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
        REQUIRE(model.panic_pc() == 16);
        // The op's architectural effect is suppressed too: nothing copied.
        REQUIRE(model.shared_memory().read_byte(0x100) == untouched(0x100));
    }
}

TEST_CASE("CopyEngine ISA: CPWAIT is an architectural no-op",
          "[functional][copy]") {
    // Like TWAIT, CPWAIT's entire effect is the scheduler's issue-stage gate:
    // functionally it changes no register, no memory, no shape, and never
    // faults -- at any threshold, including one no counter could reach.
    auto config = make_config();
    const uint32_t kGsrc = 0x1000, kSdst = 0x100;
    config.kernel_args[0] = 4;                                        // x1 = S
    config.kernel_args[1] = isa::pack_copy_shape(1, 4, isa::COPY_MODE_LINEAR);  // x2
    config.kernel_args[2] = kGsrc;                                    // x3
    config.kernel_args[3] = kSdst;                                    // x4
    FunctionalModel model(config);
    model.init_kernel(config);
    fill_global(model.memory(), kGsrc, 64);

    model.instruction_memory().write(0, CPSHAPE(1, 2));
    model.instruction_memory().write(1, CPWAIT(0));
    model.instruction_memory().write(2, CPASYNC(3, 4));
    model.instruction_memory().write(3, CPWAIT(4095));
    for (uint32_t i = 0; i < 4; ++i) {
        auto evt = model.execute(0, i * 4);
        REQUIRE_FALSE(model.is_panicked());
        if (i == 1 || i == 3) {
            REQUIRE(evt.decoded.type == InstructionType::COPY_WAIT);
            REQUIRE(evt.is_load == false);
            REQUIRE(evt.is_store == false);
            REQUIRE(evt.is_branch == false);
        }
    }
    // The CPWAIT between CPSHAPE and CPASYNC did not disturb the shape.
    for (uint32_t j = 0; j < 4; ++j) {
        REQUIRE(model.shared_memory().read_byte(kSdst + j) == pattern(kGsrc + j));
    }
    REQUIRE(model.shared_memory().read_byte(kSdst + 4) == untouched(kSdst + 4));
    for (uint32_t r = 1; r < NUM_REGS; ++r) {
        // No GPRF write anywhere on the CPWAIT path (r1..r6 keep their launch
        // arguments, r7+ stay zero).
        const uint32_t expect = r <= 6 ? config.kernel_args[r - 1] : 0u;
        REQUIRE(model.register_file().read(0, 0, static_cast<uint8_t>(r)) == expect);
    }
}

// ===========================================================================
// Descriptor capture for the timing model
// ===========================================================================

TEST_CASE("CopyEngine ISA: CPASYNC publishes the resolved descriptor on the "
          "TraceEvent",
          "[functional][copy]") {
    // The timing-model copy engine must be able to schedule a descriptor
    // WITHOUT reading functional-model state (the tensor_a_base precedent), so
    // the resolved {G, D, S, packed shape} rides the trace event.
    const uint32_t kGsrc = 0x2000, kSdst = 0x1000;
    const uint32_t kRows = 8, kRowBytes = 32, kStride = 64;
    CopyFixture f(kGsrc, kSdst, kStride, kRows, kRowBytes, isa::COPY_MODE_TILE,
                  kRows * kStride);
    f.model.execute(0, 0);
    auto evt = f.model.execute(0, 4);
    REQUIRE_FALSE(f.model.is_panicked());
    REQUIRE(evt.decoded.type == InstructionType::COPY_ASYNC);
    REQUIRE(evt.copy_src_base == kGsrc);
    REQUIRE(evt.copy_dest_base == kSdst);
    REQUIRE(evt.copy_row_stride == kStride);
    REQUIRE(evt.copy_shape_packed
            == isa::pack_copy_shape(kRows, kRowBytes, isa::COPY_MODE_TILE));
    // Non-copy instructions leave the fields alone.
    auto shape_evt = f.model.execute(0, 0);
    REQUIRE(shape_evt.copy_src_base == 0);
    REQUIRE(shape_evt.copy_dest_base == 0);
    REQUIRE(shape_evt.copy_row_stride == 0);
    REQUIRE(shape_evt.copy_shape_packed == 0);
}
