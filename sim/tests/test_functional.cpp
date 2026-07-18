#include "catch.hpp"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include <array>

using namespace gpu_sim;

// Instruction encoding helpers
static uint32_t r_type(uint32_t funct7, uint32_t rs2, uint32_t rs1,
                        uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
}

static uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t funct3,
                        uint32_t rd, uint32_t opcode) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (funct3 << 12) | (rd << 7) | opcode;
}

static uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1,
                        uint32_t funct3, uint32_t opcode) {
    uint32_t imm_hi = (imm >> 5) & 0x7F;
    uint32_t imm_lo = imm & 0x1F;
    return (imm_hi << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (imm_lo << 7) | opcode;
}

static uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1,
                        uint32_t funct3, uint32_t opcode) {
    uint32_t bit12 = (imm >> 12) & 1;
    uint32_t bit11 = (imm >> 11) & 1;
    uint32_t bits10_5 = (imm >> 5) & 0x3F;
    uint32_t bits4_1 = (imm >> 1) & 0xF;
    return (bit12 << 31) | (bits10_5 << 25) | (rs2 << 20) | (rs1 << 15) |
           (funct3 << 12) | (bits4_1 << 8) | (bit11 << 7) | opcode;
}

static SimConfig make_config() {
    SimConfig c;
    c.num_warps = 1;
    c.kernel_args[0] = 0;
    c.kernel_args[1] = 0;
    c.kernel_args[2] = 0;
    c.kernel_args[3] = 0;
    c.start_pc = 0;
    return c;
}

TEST_CASE("Functional: ADDI chain", "[functional]") {
    auto config = make_config();
    FunctionalModel model(config);

    // Program: ADDI x5, x0, 10; ADDI x6, x5, 20; ADDI x7, x6, 30
    model.instruction_memory().write(0, i_type(10, 0, 0, 5, isa::OP_ALU_I));  // x5 = 0 + 10
    model.instruction_memory().write(1, i_type(20, 5, 0, 6, isa::OP_ALU_I));  // x6 = 10 + 20
    model.instruction_memory().write(2, i_type(30, 6, 0, 7, isa::OP_ALU_I));  // x7 = 30 + 30

    auto evt1 = model.execute(0, 0);
    REQUIRE(evt1.results[0] == 10);
    REQUIRE(model.register_file().read(0, 0, 5) == 10);

    auto evt2 = model.execute(0, 4);
    REQUIRE(evt2.results[0] == 30);
    REQUIRE(model.register_file().read(0, 0, 6) == 30);

    auto evt3 = model.execute(0, 8);
    REQUIRE(evt3.results[0] == 60);
    REQUIRE(model.register_file().read(0, 0, 7) == 60);
}

TEST_CASE("Functional: Write to x0 discarded", "[functional]") {
    auto config = make_config();
    FunctionalModel model(config);

    model.instruction_memory().write(0, i_type(42, 0, 0, 0, isa::OP_ALU_I));  // x0 = 0 + 42
    model.execute(0, 0);
    REQUIRE(model.register_file().read(0, 0, 0) == 0);
}

TEST_CASE("Functional: Load and Store", "[functional]") {
    auto config = make_config();
    FunctionalModel model(config);

    // Store 0x12345678 to address 0x1000, then load it back
    // First put the value in a register: LUI x5, 0x12345; ADDI x5, x5, 0x678
    // Simpler: use kernel arg
    config.kernel_args[0] = 0x12345678;  // r1 = 0x12345678
    config.kernel_args[1] = 0x1000;       // r2 = 0x1000
    model.init_kernel(config);

    // SW x1, 0(x2)  -- store r1 to [r2+0]
    model.instruction_memory().write(0, s_type(0, 1, 2, 2, isa::OP_STORE));  // SW
    // LW x5, 0(x2)  -- load from [r2+0] to x5
    model.instruction_memory().write(1, i_type(0, 2, 2, 5, isa::OP_LOAD));   // LW

    auto evt_store = model.execute(0, 0);
    REQUIRE(evt_store.is_store == true);
    REQUIRE(evt_store.mem_addresses[0] == 0x1000);

    auto evt_load = model.execute(0, 4);
    REQUIRE(evt_load.is_load == true);
    REQUIRE(evt_load.results[0] == 0x12345678);
    REQUIRE(model.register_file().read(0, 0, 5) == 0x12345678);
}

TEST_CASE("Functional: Branch taken", "[functional]") {
    auto config = make_config();
    FunctionalModel model(config);

    // BEQ x0, x0, +8 -- always taken (0 == 0)
    model.instruction_memory().write(0, b_type(8, 0, 0, 0, isa::OP_BRANCH));
    auto evt = model.execute(0, 0);
    REQUIRE(evt.is_branch == true);
    REQUIRE(evt.branch_taken == true);
    REQUIRE(evt.branch_target == 8);
}

TEST_CASE("Functional: Branch not taken", "[functional]") {
    auto config = make_config();
    config.kernel_args[0] = 1;  // r1 = 1
    FunctionalModel model(config);

    // BEQ x1, x0, +8 -- not taken (1 != 0)
    model.instruction_memory().write(0, b_type(8, 0, 1, 0, isa::OP_BRANCH));
    auto evt = model.execute(0, 0);
    REQUIRE(evt.is_branch == true);
    REQUIRE(evt.branch_taken == false);
}

TEST_CASE("Functional: ECALL marks warp inactive", "[functional]") {
    auto config = make_config();
    FunctionalModel model(config);

    // ECALL
    model.instruction_memory().write(0, i_type(0, 0, 0, 0, isa::OP_SYSTEM));
    REQUIRE(model.is_warp_active(0) == true);
    auto evt = model.execute(0, 0);
    REQUIRE(evt.is_ecall == true);
    REQUIRE(model.is_warp_active(0) == false);
}

TEST_CASE("Functional: EBREAK panics", "[functional]") {
    auto config = make_config();
    FunctionalModel model(config);

    // Set r31 (panic cause) first
    model.instruction_memory().write(0, i_type(42, 0, 0, 31, isa::OP_ALU_I));  // x31 = 42
    model.instruction_memory().write(1, i_type(1, 0, 0, 0, isa::OP_SYSTEM));    // EBREAK

    model.execute(0, 0);  // Set x31
    auto evt = model.execute(0, 4);  // EBREAK
    REQUIRE(evt.is_ebreak == true);
    REQUIRE(evt.panic_cause == 42);
    REQUIRE(model.is_panicked() == true);
    REQUIRE(model.panic_warp() == 0);
    REQUIRE(model.panic_cause() == 42);
}

TEST_CASE("Functional: CSR reads", "[functional]") {
    SimConfig config;
    config.num_warps = 4;
    FunctionalModel model(config);

    // CSRRS x5, warp_id, x0
    model.instruction_memory().write(0, i_type(isa::CSR_WARP_ID, 0, 2, 5, isa::OP_SYSTEM));
    // CSRRS x6, lane_id, x0
    model.instruction_memory().write(1, i_type(isa::CSR_LANE_ID, 0, 2, 6, isa::OP_SYSTEM));
    // CSRRS x7, num_warps, x0
    model.instruction_memory().write(2, i_type(isa::CSR_NUM_WARPS, 0, 2, 7, isa::OP_SYSTEM));

    // Execute for warp 2
    auto evt1 = model.execute(2, 0);
    REQUIRE(evt1.results[0] == 2);   // warp_id = 2
    REQUIRE(evt1.is_csr == true);

    auto evt2 = model.execute(2, 4);
    REQUIRE(evt2.results[0] == 0);   // lane_id for lane 0 = 0
    REQUIRE(evt2.results[15] == 15); // lane_id for lane 15 = 15
    REQUIRE(evt2.results[31] == 31); // lane_id for lane 31 = 31

    auto evt3 = model.execute(2, 8);
    REQUIRE(evt3.results[0] == 4);   // num_warps = 4
}

namespace {

// Encoders for the custom-0 (OP_TENSOR) instructions and TMEMLD (custom-2,
// funct3=FUNCT3_TMEMLD). Mirrors the i_type()/s_type() helpers already
// defined above in this file.
uint32_t encode_tmma(uint32_t rs1, uint32_t rd_field, int32_t tmem_row, bool hi) {
    return i_type(tmem_row, rs1, hi ? isa::FUNCT3_TMMA_HI : isa::FUNCT3_TMMA_LO,
                  rd_field, isa::OP_TENSOR);
}
uint32_t encode_tmemrd(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t encode_tmemz(int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMZ, 0, isa::OP_TENSOR);
}
uint32_t encode_tmemld(uint32_t rs1, int32_t tmem_row) {
    return i_type(tmem_row, rs1, isa::FUNCT3_TMEMLD, 0, isa::OP_SHLD);
}

// Stage a TENSOR_ARRAY_DIM x TENSOR_ARRAY_DIM row-major INT8 tile into
// functional shared memory at `base` (spec §2.2: A[i][k] at base + i*16 + k,
// B[k][j] at base + k*16 + j -- both are the same row-major layout).
template <typename Fn>
void stage_tile(SharedMemory& mem, uint32_t base, Fn value_at) {
    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        for (uint32_t col = 0; col < TENSOR_ARRAY_DIM; ++col) {
            mem.write_byte(base + row * TENSOR_ARRAY_DIM + col,
                            static_cast<uint8_t>(value_at(row, col)));
        }
    }
}

}  // namespace

TEST_CASE("Functional: TMMA.LO computes a 16x16x16 tile matmul into TMEM row 0",
          "[functional][tensor]") {
    // Spec §2.2: stage A/B tiles into shared memory, zero the target TMEM
    // rows, issue TMMA.LO, and read the result back with TMEMRD. The
    // reference GEMM is computed independently below (NOT via
    // execute_tmma_tile) so this is a true oracle check.
    auto config = make_config();
    const uint32_t a_base = 0;
    const uint32_t b_base = 1024;
    config.kernel_args[0] = a_base;  // x1 = a_base
    config.kernel_args[1] = b_base;  // x2 = b_base
    FunctionalModel model(config);

    // Small, deterministic, overflow-safe values.
    auto a_val = [](uint32_t i, uint32_t k) -> int8_t {
        return static_cast<int8_t>(static_cast<int32_t>((i * 3 + k) % 7) - 3);  // [-3, 3]
    };
    auto b_val = [](uint32_t k, uint32_t j) -> int8_t {
        return static_cast<int8_t>(static_cast<int32_t>((k + j * 2) % 5) - 2);  // [-2, 2]
    };
    stage_tile(model.shared_memory(), a_base, a_val);
    stage_tile(model.shared_memory(), b_base, b_val);

    // TMEMZ rows 0-15 (the full output block TMMA.LO row 0 can touch).
    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        model.instruction_memory().write(row, encode_tmemz(static_cast<int32_t>(row)));
    }
    // TMMA.LO x1(a_base), x2(b_base), row 0.
    model.instruction_memory().write(16, encode_tmma(1, 2, 0, /*hi=*/false));
    // TMEMRD x5, row 0.
    model.instruction_memory().write(17, encode_tmemrd(5, 0));

    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        model.execute(0, row * 4);
    }
    model.execute(0, 16 * 4);
    auto readout = model.execute(0, 17 * 4);

    // Independent reference GEMM for output row i=0: expected[j] = sum_k
    // A[0][k] * B[k][j].
    for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
        int32_t expected = 0;
        for (uint32_t k = 0; k < TENSOR_ARRAY_DIM; ++k) {
            expected += static_cast<int32_t>(a_val(0, k)) * static_cast<int32_t>(b_val(k, j));
        }
        REQUIRE(static_cast<int32_t>(readout.results[j]) == expected);
        REQUIRE(static_cast<int32_t>(model.register_file().read(0, j, 5)) == expected);
    }
    // TMMA.LO only writes columns 0-15 (the LO half); columns 16-31 of row 0
    // are untouched (still zero from TMEMZ).
    for (uint32_t j = TENSOR_ARRAY_DIM; j < TMEM_BANKS; ++j) {
        REQUIRE(readout.results[j] == 0);
    }
}

TEST_CASE("Functional: TMMA.HI targets columns 16-31, independent of LO",
          "[functional][tensor]") {
    auto config = make_config();
    const uint32_t a_base = 0;
    const uint32_t b_base = 1024;
    config.kernel_args[0] = a_base;
    config.kernel_args[1] = b_base;
    FunctionalModel model(config);

    auto a_val = [](uint32_t i, uint32_t k) -> int8_t {
        return static_cast<int8_t>(static_cast<int32_t>((i + k) % 4) - 1);  // [-1, 2]
    };
    auto b_val = [](uint32_t k, uint32_t j) -> int8_t {
        return static_cast<int8_t>(static_cast<int32_t>((k * 2 + j) % 5) - 2);  // [-2, 2]
    };
    stage_tile(model.shared_memory(), a_base, a_val);
    stage_tile(model.shared_memory(), b_base, b_val);

    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        model.instruction_memory().write(row, encode_tmemz(static_cast<int32_t>(row)));
    }
    model.instruction_memory().write(16, encode_tmma(1, 2, 0, /*hi=*/true));
    model.instruction_memory().write(17, encode_tmemrd(5, 0));

    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        model.execute(0, row * 4);
    }
    model.execute(0, 16 * 4);
    auto readout = model.execute(0, 17 * 4);

    // LO half (columns 0-15) untouched: still zero.
    for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
        REQUIRE(readout.results[j] == 0);
    }
    // HI half (columns 16-31) holds the reference GEMM for output row i=0.
    for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
        int32_t expected = 0;
        for (uint32_t k = 0; k < TENSOR_ARRAY_DIM; ++k) {
            expected += static_cast<int32_t>(a_val(0, k)) * static_cast<int32_t>(b_val(k, j));
        }
        REQUIRE(static_cast<int32_t>(readout.results[16 + j]) == expected);
    }
}

TEST_CASE("Functional: chained TMMA.LO accumulates (+=), not overwrites",
          "[functional][tensor]") {
    auto config = make_config();
    const uint32_t a_base = 0;
    const uint32_t b_base = 1024;
    config.kernel_args[0] = a_base;
    config.kernel_args[1] = b_base;
    FunctionalModel model(config);

    auto a_val = [](uint32_t i, uint32_t k) -> int8_t {
        return static_cast<int8_t>(static_cast<int32_t>((i + 2 * k) % 3) - 1);  // [-1, 1]
    };
    auto b_val = [](uint32_t k, uint32_t j) -> int8_t {
        return static_cast<int8_t>(static_cast<int32_t>((k + j) % 3) - 1);  // [-1, 1]
    };
    stage_tile(model.shared_memory(), a_base, a_val);
    stage_tile(model.shared_memory(), b_base, b_val);

    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        model.instruction_memory().write(row, encode_tmemz(static_cast<int32_t>(row)));
    }
    // Two chained TMMA.LOs into the same row.
    model.instruction_memory().write(16, encode_tmma(1, 2, 0, /*hi=*/false));
    model.instruction_memory().write(17, encode_tmma(1, 2, 0, /*hi=*/false));
    model.instruction_memory().write(18, encode_tmemrd(5, 0));

    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        model.execute(0, row * 4);
    }
    model.execute(0, 16 * 4);
    model.execute(0, 17 * 4);
    auto readout = model.execute(0, 18 * 4);

    for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
        int32_t one_pass = 0;
        for (uint32_t k = 0; k < TENSOR_ARRAY_DIM; ++k) {
            one_pass += static_cast<int32_t>(a_val(0, k)) * static_cast<int32_t>(b_val(k, j));
        }
        REQUIRE(static_cast<int32_t>(readout.results[j]) == 2 * one_pass);
    }
}

TEST_CASE("Functional: TMEMZ zeros exactly one row, all 32 columns", "[functional][tensor]") {
    auto config = make_config();
    FunctionalModel model(config);

    // Pre-seed row 2 via TMEMLD so the zero is load-bearing, and row 3 as a
    // neighbor that must survive.
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        model.shared_memory().write32(c * 4, 0xCAFEBABE);
    }
    model.instruction_memory().write(0, encode_tmemld(/*rs1=x1(unused,0)*/ 0, 2));
    model.instruction_memory().write(1, encode_tmemld(0, 3));
    model.instruction_memory().write(2, encode_tmemz(2));
    model.instruction_memory().write(3, encode_tmemrd(5, 2));
    model.instruction_memory().write(4, encode_tmemrd(6, 3));

    model.execute(0, 0);
    model.execute(0, 4);
    model.execute(0, 8);
    auto row2 = model.execute(0, 12);
    auto row3 = model.execute(0, 16);

    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(row2.results[c] == 0);              // zeroed
        REQUIRE(row3.results[c] == 0xCAFEBABE);      // untouched neighbor
    }
}

TEST_CASE("Functional: TMEMLD overwrites a TMEM row from 32 SMEM words", "[functional][tensor]") {
    auto config = make_config();
    const uint32_t addr = 256;
    config.kernel_args[0] = addr;  // x1 = SMEM byte base
    FunctionalModel model(config);

    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        model.shared_memory().write32(addr + 4 * c, 1000 + c);
    }
    model.instruction_memory().write(0, encode_tmemld(1, 9));
    model.instruction_memory().write(1, encode_tmemrd(5, 9));

    model.execute(0, 0);
    auto readout = model.execute(0, 4);

    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(readout.results[c] == 1000 + c);
    }
    // TMEMLD's immediate is NOT added to the address -- it is entirely the
    // TMEM row. Reading a DIFFERENT row must not see the loaded data.
    model.instruction_memory().write(2, encode_tmemrd(6, 10));
    auto other_row = model.execute(0, 8);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(other_row.results[c] == 0);
    }
}

TEST_CASE("Functional: TWAIT is a functional no-op", "[functional][tensor]") {
    auto config = make_config();
    FunctionalModel model(config);
    model.instruction_memory().write(0, i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR));
    auto evt = model.execute(0, 0);
    REQUIRE(evt.decoded.type == InstructionType::TWAIT);
    // No GPRF/TMEM state change; nothing to assert beyond "did not throw or panic".
    REQUIRE_FALSE(model.is_panicked());
}

TEST_CASE("Functional: TLOOKUP", "[functional]") {
    auto config = make_config();
    config.kernel_args[0] = 5;  // r1 = 5 (table index)
    FunctionalModel model(config);

    // Set up lookup table
    model.lookup_table().write(261, 0xDEADBEEF);  // table[5 + 256] = 0xDEADBEEF

    // TLOOKUP x5, x1, 256
    model.instruction_memory().write(0, i_type(256, 1, 0, 5, isa::OP_TLOOKUP));
    auto evt = model.execute(0, 0);
    REQUIRE(evt.is_tlookup == true);
    REQUIRE(evt.results[0] == 0xDEADBEEF);
    REQUIRE(model.register_file().read(0, 0, 5) == 0xDEADBEEF);
}

TEST_CASE("Functional: Kernel args loaded", "[functional]") {
    SimConfig config;
    config.num_warps = 2;
    config.kernel_args[0] = 100;
    config.kernel_args[1] = 200;
    config.kernel_args[2] = 300;
    config.kernel_args[3] = 400;
    FunctionalModel model(config);

    for (WarpId w = 0; w < 2; ++w) {
        for (LaneId l = 0; l < WARP_SIZE; ++l) {
            REQUIRE(model.register_file().read(w, l, 0) == 0);
            REQUIRE(model.register_file().read(w, l, 1) == 100);
            REQUIRE(model.register_file().read(w, l, 2) == 200);
            REQUIRE(model.register_file().read(w, l, 3) == 300);
            REQUIRE(model.register_file().read(w, l, 4) == 400);
            REQUIRE(model.register_file().read(w, l, 5) == 0);
        }
    }
}

TEST_CASE("Functional: LUI + ADDI", "[functional]") {
    auto config = make_config();
    FunctionalModel model(config);

    // LUI x5, 0x12345
    model.instruction_memory().write(0, (0x12345 << 12) | (5 << 7) | isa::OP_LUI);
    // ADDI x5, x5, 0x678
    model.instruction_memory().write(1, i_type(0x678, 5, 0, 5, isa::OP_ALU_I));

    model.execute(0, 0);
    REQUIRE(model.register_file().read(0, 0, 5) == 0x12345000);

    model.execute(0, 4);
    REQUIRE(model.register_file().read(0, 0, 5) == 0x12345678);
}

TEST_CASE("Functional: Byte load sign extension", "[functional]") {
    auto config = make_config();
    config.kernel_args[0] = 0x1000;  // r1 = base address
    FunctionalModel model(config);

    // Write 0xFF to address 0x1000
    model.memory().write8(0x1000, 0xFF);

    // LB x5, 0(x1) -- sign-extended: 0xFF -> -1 -> 0xFFFFFFFF
    model.instruction_memory().write(0, i_type(0, 1, 0, 5, isa::OP_LOAD));
    model.execute(0, 0);
    REQUIRE(model.register_file().read(0, 0, 5) == 0xFFFFFFFF);

    // LBU x6, 0(x1) -- zero-extended: 0xFF -> 0x000000FF
    model.instruction_memory().write(1, i_type(0, 1, 4, 6, isa::OP_LOAD));
    model.execute(0, 4);
    REQUIRE(model.register_file().read(0, 0, 6) == 0x000000FF);
}

TEST_CASE("Functional: JAL", "[functional]") {
    auto config = make_config();
    FunctionalModel model(config);

    // JAL x1, +16: encode imm[20|10:1|11|19:12]
    uint32_t imm20 = 0;
    uint32_t imm10_1 = 8;  // 16 >> 1 = 8
    uint32_t imm11 = 0;
    uint32_t imm19_12 = 0;
    uint32_t instr = (imm20 << 31) | (imm10_1 << 21) | (imm11 << 20) |
                     (imm19_12 << 12) | (1 << 7) | isa::OP_JAL;
    model.instruction_memory().write(0, instr);

    auto evt = model.execute(0, 0);
    REQUIRE(evt.is_branch == true);
    REQUIRE(evt.branch_taken == true);
    REQUIRE(evt.branch_target == 16);
    REQUIRE(evt.results[0] == 4);  // Return address = PC + 4
    REQUIRE(model.register_file().read(0, 0, 1) == 4);
}

TEST_CASE("Functional: Multi-warp independence", "[functional]") {
    SimConfig config;
    config.num_warps = 4;
    config.kernel_args[0] = 0;
    FunctionalModel model(config);

    // ADDI x5, x0, 100
    model.instruction_memory().write(0, i_type(100, 0, 0, 5, isa::OP_ALU_I));

    // Execute for each warp -- each should get independent result
    model.execute(0, 0);
    model.execute(1, 0);
    model.execute(2, 0);
    model.execute(3, 0);

    for (WarpId w = 0; w < 4; ++w) {
        REQUIRE(model.register_file().read(w, 0, 5) == 100);
    }
}

TEST_CASE("Functional: Store byte/halfword", "[functional]") {
    auto config = make_config();
    config.kernel_args[0] = 0x12345678;
    config.kernel_args[1] = 0x2000;
    FunctionalModel model(config);

    // SB x1, 0(x2) -- store low byte (0x78) at address 0x2000
    model.instruction_memory().write(0, s_type(0, 1, 2, 0, isa::OP_STORE));
    model.execute(0, 0);
    REQUIRE(model.memory().read8(0x2000) == 0x78);

    // SH x1, 4(x2) -- store low halfword (0x5678) at address 0x2004
    model.instruction_memory().write(1, s_type(4, 1, 2, 1, isa::OP_STORE));
    model.execute(0, 4);
    REQUIRE(model.memory().read16(0x2004) == 0x5678);
}

TEST_CASE("Functional: BARRIER is a no-op", "[functional][barrier]") {
    // BARRIER carries no architectural effect in the functional model: the
    // cross-warp ordering it provides is enforced by the timing model's issue
    // gate, not here. Executing it must leave the GPRF, memory, and the trace
    // event untouched (no is_load/is_store/is_ecall/etc.).
    auto config = make_config();
    FunctionalModel model(config);

    // ADDI x5, x0, 42 to establish a value, then BARRIER, then read x5 back.
    model.instruction_memory().write(0, i_type(42, 0, 0, 5, isa::OP_ALU_I));
    model.instruction_memory().write(1, i_type(0, 0, isa::FUNCT3_BARRIER, 0, isa::OP_SHLD));
    model.execute(0, 0);
    REQUIRE(model.register_file().read(0, 0, 5) == 42);

    auto evt = model.execute(0, 4);
    // x5 unchanged; no memory/control side effects flagged.
    REQUIRE(model.register_file().read(0, 0, 5) == 42);
    REQUIRE_FALSE(evt.is_load);
    REQUIRE_FALSE(evt.is_store);
    REQUIRE_FALSE(evt.is_shared_load);
    REQUIRE_FALSE(evt.is_shared_store);
    REQUIRE_FALSE(evt.is_ecall);
    REQUIRE_FALSE(evt.is_ebreak);
    REQUIRE_FALSE(evt.is_branch);
    REQUIRE_FALSE(evt.is_tlookup);
}
