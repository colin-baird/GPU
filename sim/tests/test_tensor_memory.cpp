// Adversarial tests for FunctionalTensorMemory, the SM-global Tensor Memory
// (TMEM) storage class that replaced the per-warp FunctionalAccumulatorFile
// (spec sec 2.2, 2.2.1, 7.1). Storage-only: TMMA/TMEMLD/TMEMRD/TMEMZ
// functional wiring is covered by test_functional.cpp; timing/orchestrator
// behavior is Phase 3 scope (test_tensor_orchestrator.cpp).
//
// Claim map:
//   T1  Constructor sizes num_rows() from tmem_rows.
//   T2  zero_row clears all 32 columns; other rows untouched.
//   T3  load_row overwrites all 32 columns.
//   T4  accumulate adds (not overwrites); repeated calls sum.
//   T5  accumulate_half writes only the selected 16-column half.
//   T6  accumulate wraps on INT32 overflow (two's-complement).
//   T7  Out-of-range row: writes are silently dropped (zero_row/load_row/accumulate).
//   T8  Out-of-range row: reads return 0 (read/read_row).
//   T9  reset() clears every row back to zero.
//   T10 Columns are independent (writing col j doesn't disturb col j+1).

#include "catch.hpp"

#include "gpu_sim/functional/tensor_memory.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>
#include <limits>

using namespace gpu_sim;

TEST_CASE("TensorMemory: constructor sizes num_rows from tmem_rows", "[tensor_memory]") {
    FunctionalTensorMemory tmem8(8);
    REQUIRE(tmem8.num_rows() == 8);

    FunctionalTensorMemory tmem128(128);
    REQUIRE(tmem128.num_rows() == 128);

    FunctionalTensorMemory tmem1(1);
    REQUIRE(tmem1.num_rows() == 1);
}

TEST_CASE("TensorMemory: starts zeroed", "[tensor_memory]") {
    FunctionalTensorMemory tmem(4);
    for (uint32_t row = 0; row < 4; ++row) {
        for (uint32_t col = 0; col < TMEM_BANKS; ++col) {
            REQUIRE(tmem.read(row, col) == 0);
        }
    }
}

TEST_CASE("TensorMemory: load_row overwrites all 32 columns", "[tensor_memory]") {
    FunctionalTensorMemory tmem(4);
    std::array<uint32_t, TMEM_BANKS> words{};
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) words[c] = 1000 + c;

    tmem.load_row(2, words);

    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(tmem.read(2, c) == 1000 + c);
    }
    // Neighboring rows untouched.
    REQUIRE(tmem.read(1, 0) == 0);
    REQUIRE(tmem.read(3, 0) == 0);

    // A second load_row is an OVERWRITE, not an accumulate.
    std::array<uint32_t, TMEM_BANKS> words2{};
    words2.fill(7);
    tmem.load_row(2, words2);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(tmem.read(2, c) == 7);
    }
}

TEST_CASE("TensorMemory: zero_row clears all columns, leaves other rows alone",
          "[tensor_memory]") {
    FunctionalTensorMemory tmem(3);
    std::array<uint32_t, TMEM_BANKS> words{};
    words.fill(0xDEADBEEF);
    tmem.load_row(0, words);
    tmem.load_row(1, words);

    tmem.zero_row(0);

    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(tmem.read(0, c) == 0);
        REQUIRE(tmem.read(1, c) == 0xDEADBEEF);  // untouched
    }
}

TEST_CASE("TensorMemory: accumulate adds, does not overwrite", "[tensor_memory]") {
    FunctionalTensorMemory tmem(2);
    tmem.accumulate(0, 5, 100);
    REQUIRE(tmem.read(0, 5) == 100);

    tmem.accumulate(0, 5, 23);
    REQUIRE(tmem.read(0, 5) == 123);

    tmem.accumulate(0, 5, -50);
    REQUIRE(static_cast<int32_t>(tmem.read(0, 5)) == 73);
}

TEST_CASE("TensorMemory: accumulate columns are independent", "[tensor_memory]") {
    FunctionalTensorMemory tmem(1);
    tmem.accumulate(0, 0, 10);
    tmem.accumulate(0, 1, 20);

    REQUIRE(tmem.read(0, 0) == 10);
    REQUIRE(tmem.read(0, 1) == 20);
    for (uint32_t c = 2; c < TMEM_BANKS; ++c) {
        REQUIRE(tmem.read(0, c) == 0);
    }
}

TEST_CASE("TensorMemory: accumulate_half writes only the selected 16-column half",
          "[tensor_memory]") {
    FunctionalTensorMemory tmem(2);
    int32_t vals[16];
    for (int i = 0; i < 16; ++i) vals[i] = i + 1;

    // LO half: columns 0-15.
    tmem.accumulate_half(0, /*half=*/false, vals);
    for (uint32_t j = 0; j < 16; ++j) {
        REQUIRE(tmem.read(0, j) == static_cast<uint32_t>(vals[j]));
    }
    for (uint32_t j = 16; j < TMEM_BANKS; ++j) {
        REQUIRE(tmem.read(0, j) == 0);
    }

    // HI half: columns 16-31, LO half of the same row untouched by a fresh call.
    tmem.accumulate_half(0, /*half=*/true, vals);
    for (uint32_t j = 0; j < 16; ++j) {
        REQUIRE(tmem.read(0, j) == static_cast<uint32_t>(vals[j]));  // still LO values
    }
    for (uint32_t j = 0; j < 16; ++j) {
        REQUIRE(tmem.read(0, 16 + j) == static_cast<uint32_t>(vals[j]));
    }

    // A second accumulate_half on the same half ACCUMULATES (+=), doesn't overwrite.
    tmem.accumulate_half(0, /*half=*/false, vals);
    for (uint32_t j = 0; j < 16; ++j) {
        REQUIRE(tmem.read(0, j) == static_cast<uint32_t>(2 * vals[j]));
    }
}

TEST_CASE("TensorMemory: accumulate wraps on INT32 overflow", "[tensor_memory]") {
    FunctionalTensorMemory tmem(1);

    tmem.accumulate(0, 0, std::numeric_limits<int32_t>::max());
    tmem.accumulate(0, 0, 1);
    REQUIRE(static_cast<int32_t>(tmem.read(0, 0)) == std::numeric_limits<int32_t>::min());

    // Wrap the other direction too.
    tmem.accumulate(0, 1, std::numeric_limits<int32_t>::min());
    tmem.accumulate(0, 1, -1);
    REQUIRE(static_cast<int32_t>(tmem.read(0, 1)) == std::numeric_limits<int32_t>::max());
}

TEST_CASE("TensorMemory: out-of-range row writes are silently dropped", "[tensor_memory]") {
    FunctionalTensorMemory tmem(4);

    // zero_row on an out-of-range row: no-op, no throw, no crash.
    tmem.zero_row(4);
    tmem.zero_row(1000);

    // accumulate on an out-of-range row: no-op.
    tmem.accumulate(4, 0, 42);
    tmem.accumulate(999, 0, 42);

    // load_row on an out-of-range row: no-op.
    std::array<uint32_t, TMEM_BANKS> words{};
    words.fill(0xFF);
    tmem.load_row(4, words);

    // accumulate_half on an out-of-range row: no-op.
    int32_t vals[16];
    for (int i = 0; i < 16; ++i) vals[i] = i;
    tmem.accumulate_half(4, false, vals);

    // In-range rows remain untouched by all the above.
    for (uint32_t row = 0; row < 4; ++row) {
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
            REQUIRE(tmem.read(row, c) == 0);
        }
    }
}

TEST_CASE("TensorMemory: out-of-range row reads return 0", "[tensor_memory]") {
    FunctionalTensorMemory tmem(4);
    tmem.accumulate(0, 0, 999);  // sanity: in-range writes work

    REQUIRE(tmem.read(4, 0) == 0);
    REQUIRE(tmem.read(1000, 31) == 0);

    auto row = tmem.read_row(4);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(row[c] == 0);
    }
}

TEST_CASE("TensorMemory: read_row round-trips a loaded row", "[tensor_memory]") {
    FunctionalTensorMemory tmem(2);
    std::array<uint32_t, TMEM_BANKS> words{};
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) words[c] = c * c;

    tmem.load_row(1, words);
    auto out = tmem.read_row(1);

    REQUIRE(out == words);
}

TEST_CASE("TensorMemory: reset clears every row", "[tensor_memory]") {
    FunctionalTensorMemory tmem(3);
    std::array<uint32_t, TMEM_BANKS> words{};
    words.fill(0x12345678);
    tmem.load_row(0, words);
    tmem.load_row(1, words);
    tmem.load_row(2, words);
    tmem.accumulate(2, 5, 77);

    tmem.reset();

    for (uint32_t row = 0; row < 3; ++row) {
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
            REQUIRE(tmem.read(row, c) == 0);
        }
    }
    REQUIRE(tmem.num_rows() == 3);  // reset does not resize
}
