// Randomized + corpus EQUIVALENCE GATE for the decode map: every field of the
// `issue_pkg::ib_entry_t` that `decode_cluster` produces for a 32-bit word is
// compared against what `gpu_sim::Decoder::decode()` produces for the same
// word, through the explicit mapping in `decode_ref_map.h`.
//
// This is the one gate that is near-exhaustive over the encoding space rather
// than a sample of it. A decode map is a pure function of 32 bits with no
// state and no sequencing, so millions of words cost only Verilator evals —
// and the arm most likely to be wrong is the one no directed test enumerates,
// the illegal fall-through, which uniform random words hit by default.
//
// WHAT THIS GATE IS AND IS NOT. It proves the RTL and the simulator agree.
// It does NOT prove either is right: both are implementations of spec §2 /
// §4.2 / §4.5 / §4.8.3, and an error the two share passes here silently.
// The directed suite written adversarially from the spec is the arm that
// catches a shared error; this one catches everything else, which is most
// things. A divergence is triaged against the spec before either side moves.
//
// ---------------------------------------------------------------------
// STIMULUS: five arms, all deterministic
//
//   1. KEY SWEEP — every one of the 128 opcodes crossed with every funct3 and
//      the three architecturally meaningful funct7 values plus a random one,
//      over several random fills of the remaining fields. Guarantees that no
//      opcode/funct3 slot, legal or reserved, is reached only by luck.
//   2. SYSTEM imm12 EXHAUSTIVE — the SYSTEM opcode over all 4,096 imm12
//      values, every funct3, with rs1 both x0 and non-zero. This covers the
//      ECALL/EBREAK imm12 ∈ {0,1} test, the identity-CSR address window and
//      its neighbours, the CSRRS-with-rs1≠x0 rejection, and every reserved
//      SYSTEM funct3 — the densest cluster of legality checks in the map.
//   3. CUSTOM-1 imm12 EXHAUSTIVE — all 4,096 imm12 values on both SFU funct3
//      slots, which is the whole `imm12[11:4] != 0` reserved-bit rule plus
//      every one of the 16 function ids.
//   4. STRUCTURED RANDOM — a legal opcode with the remaining fields random
//      and funct7 / imm12 biased toward the values that decode, so the legal
//      space is covered densely instead of being reached by chance.
//   5. UNIFORM RANDOM — plain 32-bit words. Most are illegal, which is the
//      point.
//
// A corpus arm follows when real program images are available (see
// `corpus_dir()`); it is best-effort and reports SKIPPED when they are not.
//
// Two further cases are HIDDEN by their Catch tags, so neither is ever a
// default gate: a `[.long]` random sweep, and a `[.exhaustive]` walk of ALL
// 2^32 words — at roughly a third of a microsecond per word the whole
// encoding space enumerates in about twenty minutes, which retires the
// question of coverage entirely rather than sampling it.
//
// ---------------------------------------------------------------------
// HOW A WORD IS DRIVEN
//
// The DUT is `decode_cluster`, so a word enters at the fetch register and the
// decoded entry leaves at the instruction buffer's head face. One word per
// cycle: the driver presents a word on the fetch register, pops whatever head
// is valid, and matches heads against a FIFO of the words the stage consumed.
// The PC is the match tag — it is a passthrough field, so the match itself
// checks that decode neither reorders entries nor bleeds one word's fields
// into another's. PCs come from a bijective 32-bit scramble rather than a
// counter so all 32 bits of the passthrough are exercised.
//
// The driver honours the one obligation the fetch-side face imposes: while
// `busy_q` is set the word on `fd_instr_q` is HELD, because decode does not
// consume one that cycle.
#include "catch.hpp"

#include "Vdecode_cluster.h"
#include "decode_ref_map.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/elf_loader.h"
#include "issue_tb_common.h"
#include "verilated.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

using dispatch_tb::Rng;
using issue_tb::Entry;

namespace {

// ---- run configuration (explicit seed, deterministic sweep) -----------------

uint32_t seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint32_t>(std::strtoul(env, nullptr, 0))
                          : uint32_t{0x0DECDE01u};
}

// Words per random arm. The default keeps the CTest run to about a second;
// the larger sweeps are the two hidden cases at the bottom, or this override.
size_t random_words() {
    const char* env = std::getenv("DECODE_EQUIV_RANDOM_WORDS");
    return env != nullptr ? static_cast<size_t>(std::strtoull(env, nullptr, 0))
                          : size_t{1000000};
}

// Where to look for program images for the corpus arm. The build tree's test
// directory by default; an absolute override lets the sweep run against any
// collection of built kernels.
std::string corpus_dir() {
    const char* env = std::getenv("DECODE_EQUIV_CORPUS_DIR");
    if (env != nullptr) return std::string(env);
#ifdef DECODE_EQUIV_CORPUS_DIR_DEFAULT
    return std::string(DECODE_EQUIV_CORPUS_DIR_DEFAULT);
#else
    return std::string();
#endif
}

// ---- ib_entry_t unpack (the inverse of issue_tb::pack_entry) ---------------

uint64_t get_bits(const uint32_t* words, int lsb, int width) {
    uint64_t v = 0;
    for (int i = 0; i < width; i++) {
        const int bit = lsb + i;
        if ((words[bit / 32] >> (bit % 32)) & 1u) v |= (uint64_t{1} << i);
    }
    return v;
}

Entry unpack_entry(const uint32_t* words, int warp) {
    const int b = warp * issue_tb::kEntW;
    Entry e;
    e.pc = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBPc, 32));
    e.unit = static_cast<dispatch_tb::Unit>(
        get_bits(words, b + issue_tb::kBUnit, 3));
    e.op = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBOp, 10));
    e.has_rd = get_bits(words, b + issue_tb::kBHasRd, 1) != 0;
    e.rd = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRd, 5));
    e.rs1 = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRs1, 5));
    e.rs2 = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBRs2, 5));
    e.imm = static_cast<uint32_t>(get_bits(words, b + issue_tb::kBImm, 32));
    e.predicted_taken = get_bits(words, b + issue_tb::kBPredTaken, 1) != 0;
    e.is_barrier = get_bits(words, b + issue_tb::kBIsBarrier, 1) != 0;
    e.is_gbarrier = get_bits(words, b + issue_tb::kBIsGbarrier, 1) != 0;
    e.is_twait = get_bits(words, b + issue_tb::kBIsTwait, 1) != 0;
    e.is_cpwait = get_bits(words, b + issue_tb::kBIsCpwait, 1) != 0;
    e.is_tmembase = get_bits(words, b + issue_tb::kBIsTmembase, 1) != 0;
    e.is_ebreak = get_bits(words, b + issue_tb::kBIsEbreak, 1) != 0;
    e.is_invalid = get_bits(words, b + issue_tb::kBIsInvalid, 1) != 0;
    e.is_ecall = get_bits(words, b + issue_tb::kBIsEcall, 1) != 0;
    e.shadow_setting = get_bits(words, b + issue_tb::kBShadowSetting, 1) != 0;
    e.is_tensor_writer =
        get_bits(words, b + issue_tb::kBIsTensorWriter, 1) != 0;
    e.is_cpasync = get_bits(words, b + issue_tb::kBIsCpasync, 1) != 0;
    e.is_cpshape = get_bits(words, b + issue_tb::kBIsCpshape, 1) != 0;
    e.is_setrpc = get_bits(words, b + issue_tb::kBIsSetrpc, 1) != 0;
    e.is_tmemrd = get_bits(words, b + issue_tb::kBIsTmemrd, 1) != 0;
    e.is_load = get_bits(words, b + issue_tb::kBIsLoad, 1) != 0;
    e.is_store = get_bits(words, b + issue_tb::kBIsStore, 1) != 0;
    e.is_shared = get_bits(words, b + issue_tb::kBIsShared, 1) != 0;
    return e;
}

// ---- failure rendering -----------------------------------------------------

std::string hex32(uint32_t v) {
    std::ostringstream os;
    os << "0x" << std::hex << std::setw(8) << std::setfill('0') << v;
    return os.str();
}

std::string render_entry(const Entry& e) {
    std::ostringstream os;
    os << "unit=" << static_cast<uint32_t>(e.unit) << " op=0x" << std::hex
       << e.op << std::dec << " has_rd=" << e.has_rd << " rd=" << e.rd
       << " rs1=" << e.rs1 << " rs2=" << e.rs2 << " imm=" << hex32(e.imm)
       << " pt=" << e.predicted_taken << " flags="
       << (e.is_barrier ? "BARRIER " : "")
       << (e.is_gbarrier ? "GBARRIER " : "") << (e.is_twait ? "TWAIT " : "")
       << (e.is_cpwait ? "CPWAIT " : "") << (e.is_tmembase ? "TMEMBASE " : "")
       << (e.is_ebreak ? "EBREAK " : "") << (e.is_invalid ? "INVALID " : "")
       << (e.is_ecall ? "ECALL " : "") << (e.shadow_setting ? "SHADOW " : "")
       << (e.is_tensor_writer ? "TWRITER " : "")
       << (e.is_cpasync ? "CPASYNC " : "") << (e.is_cpshape ? "CPSHAPE " : "")
       << (e.is_tmemrd ? "TMEMRD " : "") << (e.is_load ? "LOAD " : "")
       << (e.is_store ? "STORE " : "") << (e.is_shared ? "SHARED " : "");
    return os.str();
}

// Names the first field that differs, or an empty string when the two agree
// under the `op` care mask.
std::string first_difference(const Entry& want, const Entry& got,
                             uint32_t op_care) {
    if (want.pc != got.pc) return "pc";
    if (want.unit != got.unit) return "unit";
    if (((want.op ^ got.op) & op_care) != 0) return "op";
    if (want.has_rd != got.has_rd) return "has_rd";
    if (want.rd != got.rd) return "rd";
    if (want.rs1 != got.rs1) return "rs1";
    if (want.rs2 != got.rs2) return "rs2";
    if (want.imm != got.imm) return "imm";
    if (want.predicted_taken != got.predicted_taken) return "predicted_taken";
    if (want.is_barrier != got.is_barrier) return "is_barrier";
    if (want.is_gbarrier != got.is_gbarrier) return "is_gbarrier";
    if (want.is_twait != got.is_twait) return "is_twait";
    if (want.is_cpwait != got.is_cpwait) return "is_cpwait";
    if (want.is_tmembase != got.is_tmembase) return "is_tmembase";
    if (want.is_ebreak != got.is_ebreak) return "is_ebreak";
    if (want.is_invalid != got.is_invalid) return "is_invalid";
    if (want.is_ecall != got.is_ecall) return "is_ecall";
    if (want.shadow_setting != got.shadow_setting) return "shadow_setting";
    if (want.is_tensor_writer != got.is_tensor_writer) return "is_tensor_writer";
    if (want.is_cpasync != got.is_cpasync) return "is_cpasync";
    if (want.is_cpshape != got.is_cpshape) return "is_cpshape";
    if (want.is_setrpc != got.is_setrpc) return "is_setrpc";
    if (want.is_tmemrd != got.is_tmemrd) return "is_tmemrd";
    if (want.is_load != got.is_load) return "is_load";
    if (want.is_store != got.is_store) return "is_store";
    if (want.is_shared != got.is_shared) return "is_shared";
    return std::string();
}

// ---- the driver ------------------------------------------------------------

class Harness {
public:
    Harness() { reset(); }

    void reset() {
        dut_.fd_valid_q = 0;
        dut_.fd_live = 0;
        dut_.fd_oh_q = 0;
        dut_.fd_warp_q = 0;
        dut_.fd_pc_q = 0;
        dut_.fd_instr_q = 0;
        dut_.hd_pop = 0;
        dut_.rdr_oh_q = 0;
        // The §8 scoreboard ports the buffers maintain their per-entry pending
        // bits from (`instr_buffer`'s header): held quiescent, since this arm
        // reads only the decoded entry payload.
        for (int w = 0; w < 8; w++) dut_.pending_q[w] = 0;
        dut_.cmt_valid_q = 0;
        dut_.cmt_warp_q = 0;
        dut_.cmt_dest_q = 0;
        dut_.set_prev_valid_q = 0;
        dut_.set_prev_warp_q = 0;
        dut_.set_prev_reg_q = 0;
        dut_.rst_n = 0;
        tick();
        tick();
        dut_.rst_n = 1;
        dut_.eval();
        inflight_.clear();
    }

    // Streams `count` words from `gen(i)` through the DUT, comparing every
    // resulting head entry against the reference mapping. Returns the number
    // of words compared.
    template <class Gen>
    size_t stream(Gen&& gen, size_t count) {
        size_t issued = 0;
        size_t retired = 0;
        bool have = false;
        uint32_t cur_word = 0;
        uint32_t cur_pc = 0;
        // A stage that dropped an entry would otherwise leave this loop
        // spinning on an empty head face forever; a lost entry has to be a
        // reported failure, not a hang.
        int idle = 0;

        while (retired < count) {
            if (!have && issued < count) {
                cur_word = gen(issued);
                cur_pc = pc_tag(issued);
                have = true;
            }

            dut_.fd_valid_q = have ? 1 : 0;
            dut_.fd_live = have ? 1 : 0;
            dut_.fd_oh_q = 1;   // the one-hot of warp 0
            dut_.fd_warp_q = 0;
            dut_.fd_pc_q = cur_pc;
            dut_.fd_instr_q = cur_word;
            dut_.eval();

            // Pop whatever head stands this cycle; a single-warp stream with
            // an unconditional pop never fills the depth-3 buffer, so the
            // pending slot stays empty and `busy_q` stays low. The decode rank
            // adds one edge of LATENCY and no more, so the in-flight queue
            // below simply carries two words instead of one and the ordered
            // word-to-entry match is untouched.
            uint8_t pops = 0;
            if ((dut_.hd0_valid_q & 1u) != 0u) {
                uint32_t w0[issue_tb::kEntWords];
                for (int i = 0; i < issue_tb::kEntWords; i++) {
                    w0[i] = dut_.hd0_entry_q[i];
                }
                compare(unpack_entry(w0, 0));
                pops = 1;
                retired++;
                idle = 0;
            } else if (!have && issued == count) {
                if (++idle > kDrainLimit) {
                    record("entry never reached the head face", Pending{0, 0},
                           Entry(), Entry(), 0);
                    break;
                }
            }
            dut_.hd_pop = pops;
            dut_.eval();

            // The fetch-side obligation: a word is consumed only on a cycle
            // that begins with `busy_q` low, and is held otherwise.
            const bool consumed = have && dut_.busy_q == 0;

            tick();

            if (consumed) {
                inflight_.push_back(Pending{cur_pc, cur_word});
                have = false;
                issued++;
            }
        }
        dut_.fd_valid_q = 0;
        dut_.hd_pop = 0;
        dut_.eval();
        return retired;
    }

    size_t mismatches() const { return mismatches_; }
    const std::vector<std::string>& reports() const { return reports_; }

    // How many words of the stream decoded to each instruction class. A
    // stimulus generator that quietly stops producing a class would otherwise
    // leave this gate green while testing nothing there, so the arms assert a
    // coverage floor over these counts.
    size_t hits(gpu_sim::InstructionType t) const {
        return type_hits_[static_cast<size_t>(t)];
    }

private:
    struct Pending {
        uint32_t pc;
        uint32_t word;
    };

    // A bijective 32-bit scramble: unique per index, and every bit of the
    // passthrough PC toggles across a sweep (a plain counter would leave the
    // high bits constant).
    static uint32_t pc_tag(size_t index) {
        return static_cast<uint32_t>(index) * 0x9E3779B9u + 0x12345678u;
    }

    void tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
    }

    void compare(const Entry& got) {
        if (inflight_.empty()) {
            record("head entry with no word in flight", Pending{0, 0}, Entry(),
                   got, 0);
            return;
        }
        const Pending p = inflight_.front();
        inflight_.pop_front();

        const gpu_sim::DecodedInstruction d = gpu_sim::Decoder::decode(p.word);
        type_hits_[static_cast<size_t>(d.type)]++;
        const decode_equiv::Reference ref = decode_equiv::reference(d, p.pc);
        const std::string field =
            first_difference(ref.entry, got, ref.op_care);
        if (!field.empty()) {
            record(field, p, ref.entry, got, ref.op_care);
        }
    }

    void record(const std::string& field, const Pending& p, const Entry& want,
                const Entry& got, uint32_t op_care) {
        mismatches_++;
        if (reports_.size() >= kMaxReports) return;
        std::ostringstream os;
        os << "word=" << hex32(p.word) << " pc=" << hex32(p.pc) << " field="
           << field << " op_care=0x" << std::hex << op_care << std::dec
           << "\n      sim -> " << render_entry(want) << "\n      rtl -> "
           << render_entry(got);
        reports_.push_back(os.str());
    }

    static constexpr size_t kMaxReports = 12;
    // Cycles the drain may go quiet with words still owed before the stream
    // is declared broken. The stage is two registered edges deep, so anything
    // beyond a handful of cycles is a lost entry.
    static constexpr int kDrainLimit = 64;

    // One counter per InstructionType, INVALID included (the enum's last
    // member, so its value plus one is the array length).
    static constexpr size_t kNumTypes =
        static_cast<size_t>(gpu_sim::InstructionType::INVALID) + 1;

    Vdecode_cluster dut_;
    std::deque<Pending> inflight_;
    size_t type_hits_[kNumTypes] = {};
    size_t mismatches_ = 0;
    std::vector<std::string> reports_;
};

// Reports every collected mismatch and fails the arm if there was one.
void assert_clean(Harness& h, const char* arm, size_t words) {
    INFO("arm: " << arm << " (" << words << " words, seed " << hex32(seed())
                 << ")");
    for (const std::string& r : h.reports()) INFO(r);
    CHECK(h.mismatches() == 0);
}

// ---- stimulus coverage floor -----------------------------------------------

struct NamedType {
    gpu_sim::InstructionType type;
    const char* name;
};

// Every class the decode map can produce. An arm that claims to cover the
// encoding space has to reach each of them; without this floor a generator
// that stopped emitting, say, TMEMLD would leave the gate green.
#define DECODE_EQUIV_TYPE(t) \
    NamedType { gpu_sim::InstructionType::t, #t }
const NamedType kAllTypes[] = {
    DECODE_EQUIV_TYPE(ALU_R),        DECODE_EQUIV_TYPE(ALU_I),
    DECODE_EQUIV_TYPE(LUI),          DECODE_EQUIV_TYPE(AUIPC),
    DECODE_EQUIV_TYPE(LOAD),         DECODE_EQUIV_TYPE(STORE),
    DECODE_EQUIV_TYPE(BRANCH),       DECODE_EQUIV_TYPE(JAL),
    DECODE_EQUIV_TYPE(JALR),         DECODE_EQUIV_TYPE(MUL),
    DECODE_EQUIV_TYPE(DIV),          DECODE_EQUIV_TYPE(TMMA),
    DECODE_EQUIV_TYPE(TLOOKUP),      DECODE_EQUIV_TYPE(SFU),
    DECODE_EQUIV_TYPE(SHARED_LOAD),  DECODE_EQUIV_TYPE(SHARED_STORE),
    DECODE_EQUIV_TYPE(TMEM_LOAD),    DECODE_EQUIV_TYPE(TMEM_READ),
    DECODE_EQUIV_TYPE(TMEM_ZERO),    DECODE_EQUIV_TYPE(TWAIT),
    DECODE_EQUIV_TYPE(SETRPC),       DECODE_EQUIV_TYPE(JOIN),
    DECODE_EQUIV_TYPE(ECALL),        DECODE_EQUIV_TYPE(EBREAK),
    DECODE_EQUIV_TYPE(CSR),          DECODE_EQUIV_TYPE(FENCE),
    DECODE_EQUIV_TYPE(BARRIER),      DECODE_EQUIV_TYPE(GBARRIER),
    DECODE_EQUIV_TYPE(TMEMBASE),
    DECODE_EQUIV_TYPE(COPY_ASYNC),   DECODE_EQUIV_TYPE(COPY_SHAPE),
    DECODE_EQUIV_TYPE(COPY_WAIT),    DECODE_EQUIV_TYPE(INVALID)};
#undef DECODE_EQUIV_TYPE

void require_types(const Harness& h, const std::vector<NamedType>& types) {
    for (const NamedType& t : types) {
        INFO("words this arm decoded to " << t.name << ": "
                                          << h.hits(t.type));
        CHECK(h.hits(t.type) > 0);
    }
}

std::vector<NamedType> all_types() {
    return std::vector<NamedType>(std::begin(kAllTypes), std::end(kAllTypes));
}

// ---- stimulus arms ---------------------------------------------------------

// The fifteen opcodes the decode map recognizes (§2.1-§2.7), written out here
// rather than taken from the model's own header so the stimulus does not
// inherit a mistake from the thing it drives. A wrong entry cannot go
// unnoticed: the coverage floor below fails the moment an instruction class
// stops being produced.
constexpr uint32_t kLegalOpcodes[] = {
    0x37u,  // LUI
    0x17u,  // AUIPC
    0x6Fu,  // JAL
    0x67u,  // JALR
    0x63u,  // BRANCH
    0x03u,  // LOAD
    0x23u,  // STORE
    0x13u,  // OP-IMM
    0x33u,  // OP
    0x0Fu,  // FENCE
    0x73u,  // SYSTEM
    0x0Bu,  // custom-0: the tensor ops, TWAIT, SETRPC, JOIN
    0x2Bu,  // custom-1: TLOOKUP / SFU
    0x5Bu,  // custom-2: BARRIER, TMEMBASE, SHLD, TMEMLD, the copy ops, GBARRIER
    0x7Bu   // custom-3: SHST
};
constexpr size_t kNumLegalOpcodes =
    sizeof(kLegalOpcodes) / sizeof(kLegalOpcodes[0]);

// The three architecturally meaningful funct7 values; everything else in the
// field is reserved and must decode illegal wherever funct7 is read.
constexpr uint32_t kFunct7[] = {0x00u, 0x20u, 0x01u};

uint32_t with_opcode(uint32_t w, uint32_t opcode) {
    return (w & ~0x7Fu) | (opcode & 0x7Fu);
}
uint32_t with_funct3(uint32_t w, uint32_t f3) {
    return (w & ~(0x7u << 12)) | ((f3 & 0x7u) << 12);
}
uint32_t with_funct7(uint32_t w, uint32_t f7) {
    return (w & 0x01FFFFFFu) | ((f7 & 0x7Fu) << 25);
}
uint32_t with_imm12(uint32_t w, uint32_t imm12) {
    return (w & 0x000FFFFFu) | ((imm12 & 0xFFFu) << 20);
}
uint32_t with_rs1(uint32_t w, uint32_t rs1) {
    return (w & ~(0x1Fu << 15)) | ((rs1 & 0x1Fu) << 15);
}

// Arm 4: a legal opcode with random fields, biased so the legal decodes are
// reached densely rather than by luck — a legal funct7 most of the time, the
// SYSTEM imm12 values that decode, and in-range SFU function ids.
uint32_t structured_word(Rng& rng) {
    uint32_t w = rng.next();
    const uint32_t opc = kLegalOpcodes[rng.below(kNumLegalOpcodes)];
    w = with_opcode(w, opc);
    if (rng.below(10) < 7) w = with_funct7(w, kFunct7[rng.below(3)]);

    if (opc == 0x73u) {
        static const uint32_t kSysImm12[] = {0x000u, 0x001u, 0x002u, 0xC00u,
                                             0xC01u, 0xC02u, 0xC03u, 0xC04u,
                                             0xC05u, 0xC07u, 0xBFFu};
        if (rng.below(10) < 7) w = with_imm12(w, kSysImm12[rng.below(11)]);
        if (rng.below(10) < 6) w = with_rs1(w, 0);
    }
    if (opc == 0x2Bu && rng.below(2) == 0) {
        // The SFU form's reserved imm12[11:4]: half the words land inside the
        // legal function-id window, half outside it.
        w = with_imm12(w, rng.next() & 0xFu);
    }
    return w;
}

// ---- corpus ----------------------------------------------------------------

// Every 32-bit word of every loadable segment of the images under `dir`. The
// whole image is used rather than just `.text`: the decode map is a total
// function of 32 bits, so a data word is legitimate stimulus, and this avoids
// a section-name dependency for no loss of coverage.
std::vector<uint32_t> corpus_words(const std::string& dir, size_t max_words) {
    std::vector<uint32_t> out;
    if (dir.empty()) return out;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return out;

    std::vector<std::string> paths;
    for (std::filesystem::recursive_directory_iterator it(dir, ec), end;
         it != end && !ec; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        if (it->path().extension() == ".elf") paths.push_back(it->path().string());
    }
    std::sort(paths.begin(), paths.end());  // deterministic order

    for (const std::string& p : paths) {
        if (out.size() >= max_words) break;
        gpu_sim::ProgramImage image;
        try {
            image = gpu_sim::load_program_image(p);
        } catch (...) {
            continue;  // an unreadable image is not this gate's problem
        }
        for (const gpu_sim::ProgramSegment& seg : image.segments) {
            for (size_t i = 0; i + 3 < seg.data.size() && out.size() < max_words;
                 i += 4) {
                out.push_back(static_cast<uint32_t>(seg.data[i]) |
                              (static_cast<uint32_t>(seg.data[i + 1]) << 8) |
                              (static_cast<uint32_t>(seg.data[i + 2]) << 16) |
                              (static_cast<uint32_t>(seg.data[i + 3]) << 24));
            }
        }
    }
    return out;
}

}  // namespace

TEST_CASE("Decode equivalence: every opcode/funct3/funct7 key",
          "[rtl][decode][equiv]") {
    // 128 opcodes x 8 funct3 x 4 funct7 x 4 random fills of everything else.
    Rng rng(seed());
    std::vector<uint32_t> words;
    words.reserve(128 * 8 * 4 * 4);
    for (int fill = 0; fill < 4; fill++) {
        for (uint32_t opc = 0; opc < 128; opc++) {
            for (uint32_t f3 = 0; f3 < 8; f3++) {
                for (int k = 0; k < 4; k++) {
                    const uint32_t f7 =
                        k < 3 ? kFunct7[k] : (rng.next() & 0x7Fu);
                    uint32_t w = with_opcode(rng.next(), opc);
                    w = with_funct3(w, f3);
                    w = with_funct7(w, f7);
                    words.push_back(w);
                }
            }
        }
    }
    Harness h;
    const size_t n =
        h.stream([&words](size_t i) { return words[i]; }, words.size());
    assert_clean(h, "key sweep", n);
    CHECK(n == words.size());
}

TEST_CASE("Decode equivalence: SYSTEM imm12 space, exhaustive",
          "[rtl][decode][equiv]") {
    // Every SYSTEM funct3 x every imm12 x rs1 in {x0, x9}. Covers the
    // ECALL/EBREAK imm12 test, the identity-CSR address window and both of
    // its neighbours, the CSRRS rs1 != x0 rejection, and every reserved
    // SYSTEM funct3.
    Rng rng(seed() ^ 0x5A5A5A5Au);
    std::vector<uint32_t> words;
    words.reserve(8 * 4096 * 2);
    for (uint32_t f3 = 0; f3 < 8; f3++) {
        for (uint32_t imm12 = 0; imm12 < 4096; imm12++) {
            for (uint32_t rs1 : {0u, 9u}) {
                uint32_t w = with_opcode(rng.next(), 0x73u);
                w = with_funct3(w, f3);
                w = with_imm12(w, imm12);
                w = with_rs1(w, rs1);
                words.push_back(w);
            }
        }
    }
    Harness h;
    const size_t n =
        h.stream([&words](size_t i) { return words[i]; }, words.size());
    assert_clean(h, "SYSTEM imm12 exhaustive", n);
    CHECK(n == words.size());
    // The SYSTEM opcode's whole legal set, plus the illegal fall-through that
    // every rejected imm12 / funct3 / rs1 combination lands on.
    require_types(h, {{gpu_sim::InstructionType::ECALL, "ECALL"},
                      {gpu_sim::InstructionType::EBREAK, "EBREAK"},
                      {gpu_sim::InstructionType::CSR, "CSR"},
                      {gpu_sim::InstructionType::INVALID, "INVALID"}});
}

TEST_CASE("Decode equivalence: custom-1 imm12 space, exhaustive",
          "[rtl][decode][equiv]") {
    // Every custom-1 funct3 x every imm12: the whole `imm12[11:4] != 0`
    // reserved-bit rule and all 16 SFU function ids.
    Rng rng(seed() ^ 0xA5A5A5A5u);
    std::vector<uint32_t> words;
    words.reserve(8 * 4096);
    for (uint32_t f3 = 0; f3 < 8; f3++) {
        for (uint32_t imm12 = 0; imm12 < 4096; imm12++) {
            uint32_t w = with_opcode(rng.next(), 0x2Bu);
            w = with_funct3(w, f3);
            w = with_imm12(w, imm12);
            words.push_back(w);
        }
    }
    Harness h;
    const size_t n =
        h.stream([&words](size_t i) { return words[i]; }, words.size());
    assert_clean(h, "custom-1 imm12 exhaustive", n);
    CHECK(n == words.size());
    require_types(h, {{gpu_sim::InstructionType::TLOOKUP, "TLOOKUP"},
                      {gpu_sim::InstructionType::SFU, "SFU"},
                      {gpu_sim::InstructionType::INVALID, "INVALID"}});
}

TEST_CASE("Decode equivalence: structured random over the legal opcodes",
          "[rtl][decode][equiv]") {
    Rng rng(seed() ^ 0x1234ABCDu);
    Harness h;
    const size_t count = random_words();
    const size_t n =
        h.stream([&rng](size_t) { return structured_word(rng); }, count);
    assert_clean(h, "structured random", n);
    CHECK(n == count);
    require_types(h, all_types());
}

TEST_CASE("Decode equivalence: uniform random 32-bit words",
          "[rtl][decode][equiv]") {
    // Most of these are illegal, which is the arm's whole purpose: the
    // no-legal-decode fall-through is the path a directed suite under-covers
    // and the one whose residue rules matter most.
    Rng rng(seed() ^ 0xDEADBEEFu);
    Harness h;
    const size_t count = random_words();
    const size_t n = h.stream([&rng](size_t) { return rng.next(); }, count);
    assert_clean(h, "uniform random", n);
    CHECK(n == count);
}

TEST_CASE("Decode equivalence: real program images", "[rtl][decode][equiv]") {
    const std::vector<uint32_t> words = corpus_words(corpus_dir(), 400000);
    if (words.empty()) {
        WARN("corpus arm skipped: no .elf images under '"
             << corpus_dir()
             << "' (set DECODE_EQUIV_CORPUS_DIR to a tree of built kernels)");
        return;
    }
    Harness h;
    const size_t n =
        h.stream([&words](size_t i) { return words[i]; }, words.size());
    assert_clean(h, "corpus", n);
    CHECK(n == words.size());
}

// The decode map is a total function of 32 bits, and one word costs roughly a
// third of a microsecond, so the encoding space is not merely sampleable — it
// is enumerable in about twenty minutes. This case walks all 2^32 words and
// leaves nothing about the map unproven against the golden model. Hidden by
// its tag: it belongs to the asynchronous tier, never to a per-commit gate.
// Run it as `<binary> "[exhaustive]"`.
TEST_CASE("Decode equivalence: the entire 32-bit encoding space",
          "[.exhaustive][rtl][decode][equiv]") {
    constexpr size_t kWords = size_t{1} << 32;
    Harness h;
    const size_t n =
        h.stream([](size_t i) { return static_cast<uint32_t>(i); }, kWords);
    assert_clean(h, "exhaustive 2^32", n);
}

TEST_CASE("Decode equivalence: millions-scale random sweep",
          "[.long][rtl][decode][equiv]") {
    // Hidden by its tag so it is never a default gate. Run it explicitly
    // (`<binary> "[long]"`) or scale the default arms with
    // DECODE_EQUIV_RANDOM_WORDS.
    constexpr size_t kWords = 50000000;
    {
        Rng rng(seed() ^ 0xDEADBEEFu);
        Harness h;
        const size_t n = h.stream([&rng](size_t) { return rng.next(); }, kWords);
        assert_clean(h, "uniform random (long)", n);
    }
    {
        Rng rng(seed() ^ 0x1234ABCDu);
        Harness h;
        const size_t n =
            h.stream([&rng](size_t) { return structured_word(rng); }, kWords);
        assert_clean(h, "structured random (long)", n);
    }
}
