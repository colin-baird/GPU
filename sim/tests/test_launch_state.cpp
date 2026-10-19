// Reset-versus-launch semantics of the SM's on-chip state (spec sec 6.6 "Reset
// versus launch, in one place", sec 6.2, sec 5.7 "Contents at launch are
// undefined", sec 7.1). Written against the SPEC, not the implementation.
//
// The contract pinned here:
//   * A freshly built SM (and a CTRL.RESET, FunctionalModel::reset()) holds a
//     zeroed TMEM and a scratchpad whose contents are undefined; the simulator
//     makes "undefined" visible by poisoning every word with
//     SharedMemory::kPoisonWord, every byte of which is non-zero.
//   * A kernel launch (init_kernel, and the sequencer's run_launch over one
//     persistent model) touches NEITHER: a later kernel sees the rows and
//     words an earlier kernel left.
//   * A launch DOES clear the per-warp TMEM base and copy shape registers.
//   * In a multi-SM run every SM is born with its own zeroed TMEM and poisoned
//     scratchpad, and no SM sees another SM's on-chip state.
//   * The timing path (the sequencer's TimingModel per launch, the lockstep
//     multi-SM machine) and the functional-only path agree on the memory image
//     a chain produces, so the persistence above does not depend on the mode.
//
// No timing claims are involved: every assertion is on architectural state.
// The kernel-level tests matter because a direct-state test cannot see a
// harness that rebuilds the model per launch or a backend that shares one
// context between SMs; the kernels do.

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/isa.h"
#include "launch_sequencer.h"
#include "rv32_encode.h"
#include "runner/backends/perf_sim_backend.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kPoison = SharedMemory::kPoisonWord;

// --- custom-extension encoders not shared through rv32_encode.h -------------
uint32_t SHLD(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}
uint32_t SHST(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SHW, isa::OP_SHST);
}
uint32_t TMEMLD(uint32_t rs1, int32_t row) {
    return i_type(row, rs1, isa::FUNCT3_TMEMLD, 0, isa::OP_SHLD);
}
uint32_t TMEMZ(int32_t row) {
    return i_type(row, 0, isa::FUNCT3_TMEMZ, 0, isa::OP_TENSOR);
}
uint32_t TMEMRD(uint32_t rd, int32_t row) {
    return i_type(row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
// TMMA.LO: rs1 = activation tile base register, the rd field = weight tile
// base register (read as a source, spec sec 2.2).
uint32_t TMMA_LO(uint32_t rs1_a, uint32_t rd_field_b, int32_t row) {
    return i_type(row, rs1_a, isa::FUNCT3_TMMA_LO, rd_field_b, isa::OP_TENSOR);
}
uint32_t TWAIT(int32_t threshold) {
    return i_type(threshold, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}
uint32_t TMEMBASE(int32_t imm) {
    return i_type(imm, 0, isa::FUNCT3_TMEMBASE, 0, isa::OP_SHLD);
}
uint32_t GBARRIER() {
    return i_type(0, 0, isa::FUNCT3_GBARRIER, 0, isa::OP_SHLD);
}

// --- shared geometry ----------------------------------------------------------
// Scratchpad word every reader probes: one bank row of 32 words at 0x200 (lane
// l owns 0x200 + 4 l). 128-B aligned, so it is also a legal TMEMLD base.
constexpr int32_t kSmemProbe = 0x200;
// Two all-ones INT8 tiles for TMMA: A at 0x400, B (weights) at 0x500. Every
// byte is 0x01, so the sec 2.2 row swizzle cannot change what the array reads
// and each output element of one TMMA is exactly TENSOR_ARRAY_DIM.
constexpr int32_t kTileA = 0x400;
constexpr int32_t kTileB = 0x500;
constexpr uint32_t kOnes = 0x01010101u;
// Global output region of the single-SM chains.
constexpr uint32_t kOut = 0x8000;

SimConfig single_sm_config() {
    SimConfig c;
    c.num_warps = 1;
    c.start_pc = 0;
    c.validate();
    return c;
}

// A per-process scratch directory for the raw program images run_launch loads
// by path; removed on destruction.
struct ScratchDir {
    std::filesystem::path path;
    ScratchDir() {
        static int counter = 0;
        path = std::filesystem::temp_directory_path() /
               ("gpu_sim_launch_state_" + std::to_string(::getpid()) + "_" +
                std::to_string(counter++));
        std::filesystem::create_directories(path);
    }
    ~ScratchDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    // Writes `words` as a raw little-endian image (the loader's non-ELF form:
    // one segment at address 0, entry PC 0) and returns its path.
    std::string program(const std::string& name, const std::vector<uint32_t>& words) const {
        const std::filesystem::path file = path / (name + ".bin");
        std::ofstream out(file, std::ios::binary);
        for (uint32_t w : words) {
            const unsigned char bytes[4] = {
                static_cast<unsigned char>(w), static_cast<unsigned char>(w >> 8),
                static_cast<unsigned char>(w >> 16), static_cast<unsigned char>(w >> 24)};
            out.write(reinterpret_cast<const char*>(bytes), 4);
        }
        return file.string();
    }
    std::string file(const std::string& name) const { return (path / name).string(); }
};

// --- kernels --------------------------------------------------------------------

// Reads without writing: lane l stores scratchpad word kSmemProbe + 4 l to
// out[l] and TMEM row 7, column l to out[32 + l]. x1 = output base.
std::vector<uint32_t> probe_kernel() {
    return {
        CSRRS(5, isa::CSR_LANE_ID),  // x5 = lane
        SLLI(6, 5, 2),               // x6 = 4 * lane
        ADD(10, 1, 6),               // x10 = out + 4 * lane
        SHLD(15, 6, kSmemProbe),
        SW(15, 10, 0),
        TMEMRD(16, 7),
        SW(16, 10, 128),
        ECALL(),
    };
}

// The chain's first kernel. x2 = value base V, x3 = 0x01010101.
//   * scratchpad word kSmemProbe + 4 l <- V + l;
//   * TMEM rows 7, 8 and 9 <- that bank row (column c = V + c);
//   * both TMMA tiles staged all-ones, and one TMMA.LO into rows 16..31, so
//     columns 0..15 of those rows hold TENSOR_ARRAY_DIM.
std::vector<uint32_t> writer_kernel() {
    return {
        CSRRS(5, isa::CSR_LANE_ID),
        SLLI(6, 5, 2),
        ADD(13, 2, 5),               // x13 = V + lane
        SHST(13, 6, kSmemProbe),
        ADDI(14, 0, kSmemProbe),
        TMEMLD(14, 7),
        TMEMLD(14, 8),
        TMEMLD(14, 9),
        SHST(3, 6, kTileA),
        SHST(3, 6, kTileA + 128),
        SHST(3, 6, kTileB),
        SHST(3, 6, kTileB + 128),
        ADDI(20, 0, kTileA),
        ADDI(21, 0, kTileB),
        TMMA_LO(20, 21, 16),
        TWAIT(0),
        ECALL(),
    };
}

// The chain's second kernel. x1 = output base, x3 = 0x01010101. It initializes
// nothing it reads from TMEM except row 8 (TMEMZ), restages the tiles itself
// and accumulates one more TMMA.LO into rows 16..31, then stores (lane l):
//   out[0]   scratchpad word kSmemProbe + 4 l   (left by the first kernel)
//   out[128] TMEM row 7  col l                  (left by the first kernel)
//   out[256] TMEM row 8  col l                  (TMEMZ'd here)
//   out[384] TMEM row 9  col l                  (left by the first kernel)
//   out[512] TMEM row 16 col l                  (two launches' TMMAs)
//   out[640] TMEM row 31 col l                  (two launches' TMMAs)
std::vector<uint32_t> reader_kernel() {
    return {
        CSRRS(5, isa::CSR_LANE_ID),
        SLLI(6, 5, 2),
        ADD(10, 1, 6),
        SHST(3, 6, kTileA),
        SHST(3, 6, kTileA + 128),
        SHST(3, 6, kTileB),
        SHST(3, 6, kTileB + 128),
        ADDI(20, 0, kTileA),
        ADDI(21, 0, kTileB),
        TMEMZ(8),
        TMMA_LO(20, 21, 16),
        TWAIT(0),
        SHLD(15, 6, kSmemProbe),
        SW(15, 10, 0),
        TMEMRD(16, 7),
        SW(16, 10, 128),
        TMEMRD(17, 8),
        SW(17, 10, 256),
        TMEMRD(18, 9),
        SW(18, 10, 384),
        TMEMRD(19, 16),
        SW(19, 10, 512),
        TMEMRD(22, 31),
        SW(22, 10, 640),
        ECALL(),
    };
}

constexpr uint32_t kValueBase = 0x5A5A0000u;

LaunchStep step(const std::string& path) {
    LaunchStep s;
    s.elf_path = path;
    s.kernel_args = {kOut, kValueBase, kOnes, 0, 0, 0};
    s.max_cycles = 200000;
    return s;
}

// The functional-only execution of one single-SM launch: load, init_kernel,
// then step every active warp in round-robin until all retire -- the
// single-SM form of the runner's functional-only stepper. Returns false on a
// panic or a runaway.
bool run_functional_launch(FunctionalModel& model, SimConfig& config,
                           const LaunchStep& s) {
    config.start_pc = load_program(model, s.elf_path);
    config.kernel_args = s.kernel_args;
    config.validate();
    model.init_kernel(config);
    std::array<uint32_t, MAX_WARPS> pcs{};
    pcs.fill(config.start_pc);
    for (uint64_t guard = 0; guard < 1'000'000; ++guard) {
        bool any_active = false;
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            if (!model.is_warp_active(w)) continue;
            any_active = true;
            const TraceEvent evt = model.execute(w, pcs[w]);
            if (model.is_panicked()) return false;
            if (evt.div_outcome == DivergenceOutcome::JOIN_SWITCH) {
                pcs[w] = evt.div_next_pc;
            } else if (evt.is_branch && evt.branch_taken) {
                pcs[w] = evt.branch_target;
            } else {
                pcs[w] += 4;
            }
        }
        if (!any_active) return true;
    }
    return false;
}

// Asserts the probe kernel's output at `base` saw a launch-fresh SM: poison
// in every scratchpad word and zero in TMEM row 7.
void require_fresh_probe(const FlatMemory& mem, uint32_t base) {
    for (uint32_t l = 0; l < WARP_SIZE; ++l) {
        INFO("lane " << l);
        REQUIRE(mem.read32(base + 4 * l) == kPoison);
        REQUIRE(mem.read32(base + 128 + 4 * l) == 0u);
    }
}

void require_reader_output(const FlatMemory& mem, uint32_t base) {
    for (uint32_t l = 0; l < WARP_SIZE; ++l) {
        INFO("lane " << l);
        const uint32_t v = kValueBase + l;
        REQUIRE(mem.read32(base + 4 * l) == v);          // scratchpad persisted
        REQUIRE(mem.read32(base + 128 + 4 * l) == v);    // TMEM row 7 persisted
        REQUIRE(mem.read32(base + 256 + 4 * l) == 0u);   // row 8 zeroed this launch
        REQUIRE(mem.read32(base + 384 + 4 * l) == v);    // row 9 untouched by TMEMZ 8
        // Rows 16 and 31: the first launch's TMMA plus this one's. TMMA.LO
        // writes columns 0..15 only; 16..31 were never written.
        const uint32_t acc = l < 16 ? 2 * TENSOR_ARRAY_DIM : 0u;
        REQUIRE(mem.read32(base + 512 + 4 * l) == acc);
        REQUIRE(mem.read32(base + 640 + 4 * l) == acc);
    }
}

// Silences std::cout for the backend's report and register dump.
struct CoutSilencer {
    std::ostringstream sink;
    std::streambuf* saved;
    CoutSilencer() : saved(std::cout.rdbuf(sink.rdbuf())) {}
    ~CoutSilencer() { std::cout.rdbuf(saved); }
};

}  // namespace

// ===========================================================================
// 1. A freshly built SM: TMEM zero, scratchpad poisoned.
// ===========================================================================

TEST_CASE("Launch state: a fresh model holds a zeroed TMEM and a poisoned scratchpad",
          "[functional][launch_state]") {
    // Non-default geometry too, so the fills track the configured sizes rather
    // than a hard-coded extent.
    SimConfig config = single_sm_config();
    SECTION("default geometry") {}
    SECTION("small geometry") {
        config.tmem_rows = 64;
        config.shared_mem_size_words = 1024;
    }
    for (int form = 0; form < 2; ++form) {
        INFO((form == 0 ? "owning constructor" : "shared-memory constructor"));
        FunctionalModel model = form == 0
            ? FunctionalModel(config)
            : FunctionalModel(config, std::make_shared<FlatMemory>(1u << 16));
        const auto& tmem = model.tensor_memory();
        REQUIRE(tmem.num_rows() == config.tmem_rows);
        for (uint32_t r = 0; r < tmem.num_rows(); ++r)
            for (uint32_t c = 0; c < TMEM_BANKS; ++c)
                REQUIRE(tmem.read(r, c) == 0u);
        const auto& smem = model.shared_memory();
        REQUIRE(smem.num_words() == config.shared_mem_size_words);
        for (uint32_t w = 0; w < smem.num_words(); ++w) {
            REQUIRE(smem.read32(4 * w) == kPoison);
            // Every byte non-zero: a sub-word consumer (a TMMA tile byte) of an
            // unwritten word cannot read a coincidental zero either.
            for (uint32_t b = 0; b < 4; ++b) REQUIRE(smem.read_byte(4 * w + b) != 0);
        }
    }
}

TEST_CASE("Launch state: a partial-word write leaves the rest of the word poisoned",
          "[functional][launch_state]") {
    FunctionalModel model(single_sm_config());
    SharedMemory& smem = model.shared_memory();
    smem.write_byte(0x105, 0x11);
    // Little-endian: bytes 0x104..0x107 of the poison word are EF BE AD DE.
    REQUIRE(smem.read32(0x104) == 0xDEAD11EFu);
    REQUIRE(smem.read_byte(0x104) == 0xEF);
    REQUIRE(smem.read_byte(0x106) == 0xAD);
    REQUIRE(smem.read_byte(0x107) == 0xDE);
    // Neighbouring words are untouched.
    REQUIRE(smem.read32(0x100) == kPoison);
    REQUIRE(smem.read32(0x108) == kPoison);
}

// A TMMA over an unstaged weight tile reads poison bytes, not zeros: a kernel
// that forgets to stage an operand gets a visibly wrong, non-zero tile.
TEST_CASE("Launch state: a TMMA over an unstaged operand tile accumulates poison, not zero",
          "[functional][launch_state][tensor]") {
    SimConfig config = single_sm_config();
    config.kernel_args[0] = kTileA;
    config.kernel_args[1] = kTileB;
    FunctionalModel model(config);
    for (uint32_t b = 0; b < 256; b += 4) model.shared_memory().write32(kTileA + b, kOnes);
    model.instruction_memory().write(0, TMMA_LO(1, 2, 0));
    model.execute(0, 0);
    REQUIRE_FALSE(model.is_panicked());
    // A is all ones, so each output element is a column sum of the poisoned B
    // tile: TENSOR_ARRAY_DIM copies of one non-zero signed poison byte.
    for (uint32_t i = 0; i < TENSOR_ARRAY_DIM; ++i) {
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
            const int8_t byte = static_cast<int8_t>(kPoison >> ((j & 3u) * 8));
            INFO("row " << i << " col " << j);
            REQUIRE(static_cast<int32_t>(model.tensor_memory().read(i, j)) ==
                    static_cast<int32_t>(TENSOR_ARRAY_DIM) * byte);
        }
    }
}

// The first launch on a freshly built model, through the sequencer's timing
// path and the functional-only stepper: an unwritten scratchpad word reads as
// poison (a model that zero-fills would hand the kernel a lucky zero) and an
// unwritten TMEM row reads as zero.
TEST_CASE("Launch state: the first kernel reads poison from unwritten scratchpad and zero from TMEM",
          "[integration][launch_state]") {
    ScratchDir dir;
    const std::string probe = dir.program("probe", probe_kernel());
    SECTION("timing path (run_launch)") {
        SimConfig config = single_sm_config();
        FunctionalModel model(config);
        const LaunchResult r = run_launch(model, config, step(probe));
        REQUIRE(r.ok());
        require_fresh_probe(model.memory(), kOut);
    }
    SECTION("functional-only path") {
        SimConfig config = single_sm_config();
        FunctionalModel model(config);
        REQUIRE(run_functional_launch(model, config, step(probe)));
        require_fresh_probe(model.memory(), kOut);
    }
}

// ===========================================================================
// 2. A launch carries TMEM and the scratchpad forward.
// ===========================================================================

TEST_CASE("Launch state: init_kernel preserves every TMEM row and scratchpad word",
          "[functional][launch_state]") {
    SimConfig config = single_sm_config();
    config.tmem_rows = 64;
    FunctionalModel model(config);
    auto tmem_word = [](uint32_t r, uint32_t c) { return 0x10000u * (r + 1) + c; };
    for (uint32_t r = 0; r < model.tensor_memory().num_rows(); ++r) {
        std::array<uint32_t, TMEM_BANKS> row{};
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) row[c] = tmem_word(r, c);
        model.tensor_memory().load_row(r, row);
    }
    // Every other scratchpad word is written; the rest stay poison, and both
    // kinds must come through the launch unchanged.
    for (uint32_t w = 0; w < model.shared_memory().num_words(); w += 2)
        model.shared_memory().write32(4 * w, 0xA5000000u + w);

    // Two launches back to back, with a different config the second time, so
    // no launch-time field (warp count, args) is what keeps the arrays intact.
    model.init_kernel(config);
    SimConfig other = config;
    other.num_warps = 4;
    other.kernel_args = {1, 2, 3, 4, 5, 6};
    model.init_kernel(other);

    for (uint32_t r = 0; r < model.tensor_memory().num_rows(); ++r)
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            REQUIRE(model.tensor_memory().read(r, c) == tmem_word(r, c));
    for (uint32_t w = 0; w < model.shared_memory().num_words(); ++w) {
        INFO("word " << w);
        REQUIRE(model.shared_memory().read32(4 * w) ==
                (w % 2 == 0 ? 0xA5000000u + w : kPoison));
    }
}

// The sequencer over ONE persistent model: kernel B sees what kernel A left in
// TMEM and the scratchpad, a TMEMZ in B clears only its own row, and a TMMA in
// B accumulates on top of A's sums. A harness that rebuilt the model per
// launch would hand B poison and zeros; a launch that cleared TMEM would leave
// rows 7 and 9 empty and rows 16..31 at one TMMA's worth.
TEST_CASE("Launch state: a two-launch chain through run_launch carries TMEM and scratchpad forward",
          "[integration][launch_state][tensor]") {
    ScratchDir dir;
    const std::string a = dir.program("writer", writer_kernel());
    const std::string b = dir.program("reader", reader_kernel());
    SimConfig config = single_sm_config();
    FunctionalModel model(config);

    const std::vector<LaunchResult> results =
        run_sequence(model, config, {step(a), step(b)});
    REQUIRE(results.size() == 2);
    REQUIRE(results[0].ok());
    REQUIRE(results[1].ok());
    require_reader_output(model.memory(), kOut);

    // The kernel's view agrees with the arrays themselves after the chain.
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(model.tensor_memory().read(7, c) == kValueBase + c);
        REQUIRE(model.tensor_memory().read(8, c) == 0u);
        REQUIRE(model.tensor_memory().read(9, c) == kValueBase + c);
    }
}

// ===========================================================================
// 3. A launch clears the per-warp TMEM base and copy shape.
// ===========================================================================

// Launch 1 moves the base to 64 and loads "row 0" (absolute row 64). Launch 2
// never issues TMEMBASE: its "row 0" must resolve to absolute row 0, and the
// row launch 1 wrote at absolute 64 must still hold launch 1's values (TMEM
// persists; only the base register clears).
TEST_CASE("Launch state: a TMEMBASE in one launch does not shift the next launch's rows",
          "[integration][launch_state][tmembase]") {
    ScratchDir dir;
    const std::string first = dir.program("base64", {
        CSRRS(5, isa::CSR_LANE_ID),
        SLLI(6, 5, 2),
        ADD(13, 2, 5),               // V + lane
        SHST(13, 6, kSmemProbe),
        ADDI(14, 0, kSmemProbe),
        TMEMBASE(64),
        TMEMLD(14, 0),               // -> absolute row 64
        TWAIT(0),
        ECALL(),
    });
    const std::string second = dir.program("nobase", {
        CSRRS(5, isa::CSR_LANE_ID),
        SLLI(6, 5, 2),
        ADD(10, 1, 6),
        ADDI(7, 0, 0x77),
        ADD(13, 7, 5),               // 0x77 + lane
        SHST(13, 6, kSmemProbe),
        ADDI(14, 0, kSmemProbe),
        TMEMLD(14, 0),               // must be absolute row 0
        TWAIT(0),
        TMEMRD(16, 0),
        SW(16, 10, 0),
        TMEMRD(17, 64),              // literal 64 under base 0 = absolute 64
        SW(17, 10, 128),
        ECALL(),
    });
    SimConfig config = single_sm_config();
    FunctionalModel model(config);
    const auto results = run_sequence(model, config, {step(first), step(second)});
    REQUIRE(results.size() == 2);
    REQUIRE(results[1].ok());
    REQUIRE(model.tmem_base(0) == 0);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        INFO("column " << c);
        REQUIRE(model.tensor_memory().read(0, c) == 0x77u + c);
        REQUIRE(model.tensor_memory().read(64, c) == kValueBase + c);
        REQUIRE(model.memory().read32(kOut + 4 * c) == 0x77u + c);
        REQUIRE(model.memory().read32(kOut + 128 + 4 * c) == kValueBase + c);
    }
}

// Launch 1 sets a legal shape and copies; launch 2 issues CPASYNC with no
// CPSHAPE of its own and must fault 0xB at that CPASYNC rather than inherit
// launch 1's shape. The scratchpad bytes launch 1 copied stay put.
TEST_CASE("Launch state: a CPASYNC before the launch's first CPSHAPE faults even after a shaped launch",
          "[integration][launch_state][copy][panic]") {
    ScratchDir dir;
    const std::string shaped = dir.program("shaped", {
        CPSHAPE(1, 2),
        CPASYNC(3, 4),
        CPWAIT(0),
        ECALL(),
    });
    const std::string unshaped = dir.program("unshaped", {
        ADDI(0, 0, 0),
        CPASYNC(3, 4),               // pc 4
        CPWAIT(0),
        ECALL(),
    });
    constexpr uint32_t kGsrc = 0x1000;
    constexpr uint32_t kSdst = 0x300;
    SimConfig config = single_sm_config();
    FunctionalModel model(config);
    for (uint32_t i = 0; i < 64; ++i)
        model.memory().write8(kGsrc + i, static_cast<uint8_t>(0x40 + i));
    auto copy_step = [&](const std::string& path) {
        LaunchStep s = step(path);
        s.kernel_args = {64, isa::pack_copy_shape(1, 64, isa::COPY_MODE_LINEAR),
                         kGsrc, kSdst, 0, 0};
        return s;
    };

    const LaunchResult r1 = run_launch(model, config, copy_step(shaped));
    REQUIRE(r1.ok());
    for (uint32_t i = 0; i < 64; ++i)
        REQUIRE(model.shared_memory().read_byte(kSdst + i) == 0x40 + i);

    const LaunchResult r2 = run_launch(model, config, copy_step(unshaped));
    REQUIRE(r2.panicked);
    REQUIRE(model.panic_cause() == isa::PANIC_COPY_DESC);
    REQUIRE(model.panic_pc() == 4);
    // The faulting launch wrote nothing; launch 1's bytes persist.
    for (uint32_t i = 0; i < 64; ++i)
        REQUIRE(model.shared_memory().read_byte(kSdst + i) == 0x40 + i);
}

// ===========================================================================
// 4. reset() (CTRL.RESET) zeroes TMEM and re-poisons the scratchpad.
// ===========================================================================

TEST_CASE("Launch state: reset() zeroes TMEM and re-poisons the scratchpad after both were written",
          "[functional][launch_state]") {
    SimConfig config = single_sm_config();
    config.tmem_rows = 64;
    FunctionalModel model(config);
    std::array<uint32_t, TMEM_BANKS> row{};
    row.fill(0x12345678u);
    for (uint32_t r = 0; r < model.tensor_memory().num_rows(); ++r)
        model.tensor_memory().load_row(r, row);
    for (uint32_t w = 0; w < model.shared_memory().num_words(); ++w)
        model.shared_memory().write32(4 * w, 0u);  // zero: the value poison must replace

    model.reset();
    for (uint32_t r = 0; r < model.tensor_memory().num_rows(); ++r)
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            REQUIRE(model.tensor_memory().read(r, c) == 0u);
    for (uint32_t w = 0; w < model.shared_memory().num_words(); ++w)
        REQUIRE(model.shared_memory().read32(4 * w) == kPoison);

    // A launch after the reset keeps the reset's state rather than restoring
    // anything older.
    model.init_kernel(config);
    REQUIRE(model.tensor_memory().read(0, 0) == 0u);
    REQUIRE(model.shared_memory().read32(0) == kPoison);
}

// Kernel-level form: after a writer launch, reset(), then a probe launch on
// the same model sees exactly what a freshly built SM shows.
TEST_CASE("Launch state: a kernel launched after reset() sees a fresh SM",
          "[integration][launch_state]") {
    ScratchDir dir;
    const std::string a = dir.program("writer", writer_kernel());
    const std::string probe = dir.program("probe", probe_kernel());
    SimConfig config = single_sm_config();
    FunctionalModel model(config);
    REQUIRE(run_launch(model, config, step(a)).ok());
    REQUIRE(model.shared_memory().read32(kSmemProbe) == kValueBase);  // the writer ran
    model.reset();
    REQUIRE(run_launch(model, config, step(probe)).ok());
    require_fresh_probe(model.memory(), kOut);
}

// ===========================================================================
// 5 + 6. Multi-SM: private per-SM state, poisoned at birth; the functional
// epoch rotation and the lockstep timing machine agree.
// ===========================================================================

namespace {

// x1 = output base (SM s writes at x1 + s * 0x1000), x2 = V, x3 = writer SM id
// (0xFF: none). The writer SM stores V + l to scratchpad word kSmemProbe + 4 l
// and loads that bank row into TMEM row 7; every SM then crosses the grid
// barrier and probes both locations exactly as probe_kernel() does. A grid
// barrier orders the probe after the writer on every path, so an SM that saw
// another SM's scratchpad or TMEM would read V + l where it must read the
// poison word and zero.
std::vector<uint32_t> multi_sm_kernel() {
    return {
        CSRRS(5, isa::CSR_LANE_ID),
        SLLI(6, 5, 2),
        CSRRS(11, isa::CSR_SM_ID),
        SLLI(12, 11, 12),
        ADD(10, 1, 12),
        ADD(10, 10, 6),              // x10 = out + sm * 0x1000 + 4 * lane
        BNE(11, 3, 24),              // not the writer -> the barrier
        ADD(13, 2, 5),
        SHST(13, 6, kSmemProbe),
        ADDI(14, 0, kSmemProbe),
        TMEMLD(14, 7),
        TWAIT(0),
        GBARRIER(),                  // index 12
        SHLD(15, 6, kSmemProbe),
        SW(15, 10, 0),
        TMEMRD(16, 7),
        SW(16, 10, 128),
        ECALL(),
    };
}

constexpr uint32_t kMultiOut = 0x8000;
constexpr uint32_t kMultiDumpBytes = 0x2000;  // two SMs' 0x1000 strides

// Runs the multi-SM kernel through the perf_sim backend itself (both its
// functional-only epoch rotation and its lockstep timing machine) and returns
// the output region's bytes.
std::vector<uint8_t> run_backend(uint32_t num_sms, uint32_t writer, bool functional_only,
                                 const ScratchDir& dir, const std::string& tag) {
    ProgramImage image;
    image.entry_pc = 0;
    ProgramSegment seg;
    seg.vaddr = 0;
    for (uint32_t w : multi_sm_kernel()) {
        for (int b = 0; b < 4; ++b) seg.data.push_back(static_cast<uint8_t>(w >> (8 * b)));
    }
    image.segments.push_back(seg);

    SimConfig config;
    config.num_warps = 1;
    config.num_sms = num_sms;
    config.start_pc = 0;
    config.functional_only = functional_only;
    config.kernel_args = {kMultiOut, kValueBase, writer, 0, 0, 0};
    config.validate();

    const std::string dump = dir.file(tag + ".dump");
    std::string dump_arg = "--dump-mem=" + dump + "@" + std::to_string(kMultiOut) + ":" +
                           std::to_string(num_sms * 0x1000u);
    std::string cycles_arg = "--max-cycles=400000";
    std::string prog = "gpu_sim";
    char* argv[] = {prog.data(), dump_arg.data(), cycles_arg.data()};

    PerfSimBackend backend;
    int status = 0;
    {
        CoutSilencer quiet;
        status = backend.run(image, config, 3, argv);
    }
    REQUIRE(status == 0);
    std::ifstream in(dump, std::ios::binary);
    REQUIRE(in.good());
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

uint32_t word_at(const std::vector<uint8_t>& bytes, uint32_t offset) {
    return static_cast<uint32_t>(bytes.at(offset)) |
           (static_cast<uint32_t>(bytes.at(offset + 1)) << 8) |
           (static_cast<uint32_t>(bytes.at(offset + 2)) << 16) |
           (static_cast<uint32_t>(bytes.at(offset + 3)) << 24);
}

}  // namespace

TEST_CASE("Launch state: every SM of a multi-SM run starts with zeroed TMEM and a poisoned scratchpad",
          "[integration][launch_state][multi_sm]") {
    ScratchDir dir;
    for (uint32_t num_sms : {2u, 3u}) {
        for (bool functional_only : {true, false}) {
            INFO("num_sms " << num_sms << (functional_only ? " functional-only" : " timing"));
            const auto bytes = run_backend(num_sms, 0xFF, functional_only, dir,
                                           "fresh" + std::to_string(num_sms) +
                                               (functional_only ? "f" : "t"));
            REQUIRE(bytes.size() == num_sms * 0x1000u);
            for (uint32_t s = 0; s < num_sms; ++s) {
                for (uint32_t l = 0; l < WARP_SIZE; ++l) {
                    INFO("sm " << s << " lane " << l);
                    REQUIRE(word_at(bytes, s * 0x1000 + 4 * l) == kPoison);
                    REQUIRE(word_at(bytes, s * 0x1000 + 128 + 4 * l) == 0u);
                }
            }
        }
    }
}

TEST_CASE("Launch state: one SM's scratchpad and TMEM are invisible to its siblings",
          "[integration][launch_state][multi_sm]") {
    ScratchDir dir;
    constexpr uint32_t kSms = 3;
    for (uint32_t writer = 0; writer < kSms; ++writer) {
        std::vector<uint8_t> functional;
        for (bool functional_only : {true, false}) {
            INFO("writer sm " << writer << (functional_only ? " functional-only" : " timing"));
            const auto bytes = run_backend(kSms, writer, functional_only, dir,
                                           "iso" + std::to_string(writer) +
                                               (functional_only ? "f" : "t"));
            for (uint32_t s = 0; s < kSms; ++s) {
                for (uint32_t l = 0; l < WARP_SIZE; ++l) {
                    INFO("sm " << s << " lane " << l);
                    const uint32_t smem = word_at(bytes, s * 0x1000 + 4 * l);
                    const uint32_t tmem = word_at(bytes, s * 0x1000 + 128 + 4 * l);
                    if (s == writer) {
                        REQUIRE(smem == kValueBase + l);
                        REQUIRE(tmem == kValueBase + l);
                    } else {
                        REQUIRE(smem == kPoison);
                        REQUIRE(tmem == 0u);
                    }
                }
            }
            // The epoch rotation (the memory-image golden) and the lockstep
            // machine produce the same bytes.
            if (functional_only) {
                functional = bytes;
            } else {
                REQUIRE(bytes == functional);
            }
        }
    }
}

// The single-SM two-launch chain through the sequencer's timing path and
// through the functional-only stepper leaves the same global image, the same
// TMEM and the same scratchpad: persistence is a property of the model, not
// of the execution mode.
TEST_CASE("Launch state: a two-launch chain leaves the same state on the timing and functional paths",
          "[integration][launch_state][tensor]") {
    ScratchDir dir;
    const std::string a = dir.program("writer", writer_kernel());
    const std::string b = dir.program("reader", reader_kernel());

    SimConfig timing_config = single_sm_config();
    FunctionalModel timing_model(timing_config);
    REQUIRE(run_launch(timing_model, timing_config, step(a)).ok());
    REQUIRE(run_launch(timing_model, timing_config, step(b)).ok());

    SimConfig functional_config = single_sm_config();
    FunctionalModel functional_model(functional_config);
    REQUIRE(run_functional_launch(functional_model, functional_config, step(a)));
    REQUIRE(run_functional_launch(functional_model, functional_config, step(b)));

    require_reader_output(functional_model.memory(), kOut);
    for (uint32_t off = 0; off < 1024; off += 4)
        REQUIRE(timing_model.memory().read32(kOut + off) ==
                functional_model.memory().read32(kOut + off));
    for (uint32_t r = 0; r < timing_model.tensor_memory().num_rows(); ++r)
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            REQUIRE(timing_model.tensor_memory().read(r, c) ==
                    functional_model.tensor_memory().read(r, c));
    for (uint32_t w = 0; w < timing_model.shared_memory().num_words(); ++w)
        REQUIRE(timing_model.shared_memory().read32(4 * w) ==
                functional_model.shared_memory().read32(4 * w));
}
