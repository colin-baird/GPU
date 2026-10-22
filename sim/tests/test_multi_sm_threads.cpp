// The lockstep multi-SM machine's thread count (SimConfig::sim_threads) is a
// wall-time knob only: its SMs tick on the simulation thread pool, and every
// simulated quantity — each cycle's per-SM state, the grid-barrier joins and
// their census, the DONE join, which SM the machine reports as panicked, the
// final cycle, every SM's Stats, its registers and the memory image — is the
// same at every count.
//
// Each scenario runs once at one thread (the serial reference) and again at
// several, recording a per-cycle signature of everything a test can observe
// between machine ticks, and the run's end state. The scenarios are built so
// the state the machine reads off its SMs moves on most cycles: SMs that
// reach a barrier at different times, SMs that retire at different times,
// a panic on one SM while the others run, and panics on two SMs in the same
// cycle (the machine must name the lower-numbered one, as a serial sweep in
// SM order does).

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/multi_sm_machine.h"
#include "gpu_sim/timing/timing_model.h"
#include "multi_sm_fixture.h"
#include "rv32_encode.h"

#include <cstdint>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

// A tiny assembler: instructions with forward/backward branch labels.
struct Asm {
    std::vector<uint32_t> code;
    std::map<std::string, size_t> labels;
    struct Fixup {
        size_t at;
        std::string label;
        uint32_t (*make)(uint32_t, uint32_t, int32_t);
        uint32_t rs1, rs2;
    };
    std::vector<Fixup> fixups;

    Asm& op(uint32_t word) {
        code.push_back(word);
        return *this;
    }
    Asm& label(const std::string& name) {
        labels[name] = code.size();
        return *this;
    }
    Asm& branch(uint32_t (*make)(uint32_t, uint32_t, int32_t), uint32_t rs1, uint32_t rs2,
                const std::string& target) {
        fixups.push_back({code.size(), target, make, rs1, rs2});
        code.push_back(0);
        return *this;
    }
    std::vector<uint32_t> done() {
        for (const Fixup& f : fixups) {
            const int32_t off =
                static_cast<int32_t>(labels.at(f.label) * 4) - static_cast<int32_t>(f.at * 4);
            code[f.at] = f.make(f.rs1, f.rs2, off);
        }
        return code;
    }
};

uint32_t ANDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_AND, rd, isa::OP_ALU_I);
}

// x10 = 0x10000 + (sm << 12) + (warp << 7) + (lane << 2) + offset.
void own_address(Asm& a, uint32_t rd, uint32_t sm_reg, int32_t offset) {
    a.op(SLLI(rd, sm_reg, 12))
        .op(CSRRS(11, isa::CSR_WARP_ID))
        .op(SLLI(11, 11, 7))
        .op(ADD(rd, rd, 11))
        .op(CSRRS(11, isa::CSR_LANE_ID))
        .op(SLLI(11, 11, 2))
        .op(ADD(rd, rd, 11))
        .op(ADDI(11, 0, 1))
        .op(SLLI(11, 11, 16))
        .op(ADD(rd, rd, 11));
    if (offset != 0) a.op(ADDI(rd, rd, offset));
}

// A counted delay of `scale * sm + base` iterations (warp-uniform).
void sm_delay(Asm& a, const std::string& tag, int32_t scale, int32_t base) {
    a.op(ADDI(7, 0, scale))
        .op(MUL(7, 6, 7))
        .op(ADDI(7, 7, base))
        .label(tag)
        .op(ADDI(7, 7, -1))
        .branch(BNE, 7, 0, tag);
}

// Two grid-barrier epochs with traffic: each SM writes its band, crosses,
// reads the next SM's band (SM 5 wraps to SM 0) into a second region,
// crosses again, and re-reads its own second region. Arrivals are staggered
// by SM so the join waits on a different SM each time.
std::vector<uint32_t> gbar_exchange_program() {
    Asm a;
    a.op(CSRRS(6, isa::CSR_SM_ID));
    own_address(a, 10, 6, 0);
    // The value: sm * 97 + x10's low bits.
    a.op(ADDI(14, 0, 97)).op(MUL(14, 6, 14)).op(ADD(14, 14, 10));
    sm_delay(a, "d1", 7, 3);
    a.op(SW(14, 10, 0));
    a.op(GBARRIER());
    // next = (sm + 1) % 6
    a.op(ADDI(17, 6, 1)).op(ADDI(18, 0, 6)).branch(BNE, 17, 18, "nowrap").op(ADDI(17, 0, 0));
    a.label("nowrap");
    own_address(a, 16, 17, 0);
    a.op(LW(19, 16, 0)).op(ADD(19, 19, 6));
    // Second region: 0x8000 past the first (two ADDIs: the immediate is 12-bit).
    a.op(ADDI(20, 0, 1)).op(SLLI(20, 20, 15)).op(ADD(20, 10, 20));
    // A reversed stagger: the late SM of the first epoch is early now.
    a.op(ADDI(7, 0, 5)).op(ADDI(21, 0, 5)).op(r_type(isa::FUNCT7_ALT, 6, 21, isa::FUNCT3_ADD_SUB, 21,
                                                       isa::OP_ALU_R));
    a.op(MUL(7, 7, 21)).op(ADDI(7, 7, 2)).label("d2").op(ADDI(7, 7, -1)).branch(BNE, 7, 0, "d2");
    a.op(SW(19, 20, 0));
    a.op(GBARRIER());
    a.op(LW(22, 20, 0)).op(ADD(23, 22, 19));
    // SMs retire at different times.
    sm_delay(a, "d3", 11, 1);
    a.op(ECALL());
    return a.done();
}

// SMs `panic_mask` (bit s = SM s) fault after a delay that depends only on
// whether they fault, so faulting SMs fault in the same cycle; every other
// SM stores in a loop until the inhibit stops it.
std::vector<uint32_t> panic_program(uint32_t panic_mask, bool stagger) {
    Asm a;
    a.op(CSRRS(6, isa::CSR_SM_ID));
    own_address(a, 10, 6, 0);
    // x18 = (panic_mask >> sm) & 1: the same instruction count on every SM,
    // so SMs with equal delays reach their EBREAK in the same cycle.
    a.op(ADDI(18, 0, static_cast<int32_t>(panic_mask)))
        .op(r_type(isa::FUNCT7_BASE, 6, 18, isa::FUNCT3_SRL_SRA, 18, isa::OP_ALU_R))
        .op(ANDI(18, 18, 1));
    a.branch(BNE, 18, 0, "fault");
    // Survivors: store, load, repeat forever.
    a.op(ADDI(15, 0, 0));
    a.label("spin").op(ADDI(15, 15, 1)).op(SW(15, 10, 0)).op(LW(16, 10, 0)).branch(BEQ, 0, 0, "spin");
    a.label("fault");
    if (stagger) {
        sm_delay(a, "pd", 9, 20);
    } else {
        a.op(ADDI(7, 0, 20)).label("pd").op(ADDI(7, 7, -1)).branch(BNE, 7, 0, "pd");
    }
    a.op(SW(6, 10, 0)).op(LW(16, 10, 0)).op(EBREAK());
    return a.done();
}

// A panic on the SM the others wait for at the barrier.
std::vector<uint32_t> panic_at_barrier_program() {
    Asm a;
    a.op(CSRRS(6, isa::CSR_SM_ID));
    own_address(a, 10, 6, 0);
    a.op(SW(6, 10, 0));
    a.op(ADDI(18, 0, 4)).branch(BEQ, 6, 18, "fault");
    a.op(GBARRIER()).op(LW(16, 10, 0)).op(ECALL());
    a.label("fault");
    sm_delay(a, "pd", 1, 60);
    a.op(EBREAK());
    return a.done();
}

struct Signature {
    MultiSmMachine::Status status = MultiSmMachine::Status::CyclesExhausted;
    uint64_t cycles = 0;
    uint32_t panicked_sm = 0;
    uint64_t node_releases = 0;
    uint64_t parked_cycles = 0;  // summed over the SMs
    std::string per_cycle;   // one line per machine cycle
    std::string end_state;   // stats, panic records, registers, memory
};

Signature run_machine(const std::vector<uint32_t>& program, uint32_t num_sms,
                      uint32_t num_warps, uint32_t threads, uint64_t budget = 40000) {
    MachineFixture f(num_sms, num_warps, program, 4, threads);
    Signature sig;
    std::ostringstream cyc;
    bool ended = false;
    for (uint64_t i = 0; i < budget; ++i) {
        const bool more = f.machine->tick();
        ended = !more;
        cyc << f.machine->cycle_count() << (more ? '+' : '.') << ' '
            << f.machine->node().release_count();
        for (const auto& sm : f.sms) {
            cyc << " |" << sm->timing->cycle_count() << ',' << sm->stats.gbarrier_releases << ','
                << sm->stats.gbarrier_parked_cycles << ',' << sm->stats.gbarrier_ready_wait_cycles
                << ',' << sm->timing->current_gbarrier_all_arrived()
                << sm->timing->current_gbarrier_drained() << sm->timing->current_sm_done()
                << sm->timing->current_all_warps_inactive() << sm->port->current_port_idle()
                << sm->model->is_panicked() << ',' << sm->stats.total_instructions_issued;
        }
        cyc << '\n';
        if (!more) break;
    }
    sig.per_cycle = cyc.str();
    sig.cycles = f.machine->cycle_count();
    sig.node_releases = f.machine->node().release_count();
    // The status run() would return, from the same terms.
    sig.panicked_sm = f.machine->panicked_sm();
    bool any_panicked = false;
    for (const auto& sm : f.sms) any_panicked = any_panicked || sm->model->is_panicked();
    std::ostringstream end;
    for (uint32_t s = 0; s < num_sms; ++s) {
        const auto& sm = *f.sms[s];
        sig.parked_cycles += sm.stats.gbarrier_parked_cycles;
        end << "SM " << s << " panicked=" << sm.model->is_panicked()
            << " warp=" << sm.model->panic_warp() << " cause=" << sm.model->panic_cause()
            << " pc=" << sm.model->panic_pc() << "\n";
        sm.stats.report_json(end, num_warps);
        for (uint32_t w = 0; w < num_warps; ++w) {
            end << "w" << w << " active=" << sm.model->is_warp_active(w);
            for (uint32_t r = 1; r < 32; ++r) {
                uint64_t h = 0;
                for (uint32_t l = 0; l < 32; ++l) {
                    h = h * 1000003u + sm.model->register_file().read(w, l, r);
                }
                end << ' ' << h;
            }
            end << '\n';
        }
    }
    uint64_t mem_hash = 1469598103934665603ull;
    const uint8_t* bytes = f.memory->data();
    for (uint32_t i = 0; i < f.memory->size(); ++i) {
        mem_hash = (mem_hash ^ bytes[i]) * 1099511628211ull;
    }
    end << "memory " << mem_hash << "\n";
    sig.end_state = end.str();
    sig.status = !ended        ? MultiSmMachine::Status::CyclesExhausted
                 : any_panicked ? MultiSmMachine::Status::Panicked
                                : MultiSmMachine::Status::Finished;
    return sig;
}

// The per-cycle signatures first differ at this line (for the failure
// message).
std::string first_difference(const std::string& a, const std::string& b) {
    std::istringstream sa(a), sb(b);
    std::string la, lb;
    for (uint64_t line = 0;; ++line) {
        const bool ga = static_cast<bool>(std::getline(sa, la));
        const bool gb = static_cast<bool>(std::getline(sb, lb));
        if (!ga && !gb) return "identical";
        if (!ga || !gb || la != lb) {
            return "line " + std::to_string(line) + ":\n  1 thread: " + (ga ? la : "<end>") +
                   "\n  threaded: " + (gb ? lb : "<end>");
        }
    }
}

void require_identical(const Signature& ref, const Signature& got) {
    INFO(first_difference(ref.per_cycle, got.per_cycle));
    REQUIRE(ref.per_cycle == got.per_cycle);
    CHECK(ref.cycles == got.cycles);
    CHECK(ref.panicked_sm == got.panicked_sm);
    CHECK(ref.node_releases == got.node_releases);
    CHECK(ref.parked_cycles == got.parked_cycles);
    CHECK(ref.status == got.status);
    INFO(first_difference(ref.end_state, got.end_state));
    CHECK(ref.end_state == got.end_state);
}

} // namespace

TEST_CASE("Multi-SM threads: two staggered grid-barrier epochs are identical at every thread count",
          "[multi_sm][threads][gbarrier]") {
    const std::vector<uint32_t> prog = gbar_exchange_program();
    const Signature ref = run_machine(prog, 6, 4, 1);
    // The scenario reaches what it is meant to exercise.
    REQUIRE(ref.status == MultiSmMachine::Status::Finished);
    REQUIRE(ref.node_releases == 2u);
    REQUIRE(ref.parked_cycles > 0u);
    REQUIRE(ref.end_state.find("panicked=1") == std::string::npos);
    for (uint32_t threads : {2u, 3u, 4u, 6u, 12u, 32u}) {
        CAPTURE(threads);
        require_identical(ref, run_machine(prog, 6, 4, threads));
    }
}

TEST_CASE("Multi-SM threads: one SM's panic halts the others identically at every thread count",
          "[multi_sm][threads][panic]") {
    // SM 3 faults; the other five store and load until the inhibit stops
    // them.
    const std::vector<uint32_t> prog = panic_program(1u << 3, false);
    const Signature ref = run_machine(prog, 6, 2, 1);
    REQUIRE(ref.status == MultiSmMachine::Status::Panicked);
    REQUIRE(ref.panicked_sm == 3u);
    for (uint32_t threads : {2u, 4u, 12u}) {
        CAPTURE(threads);
        const Signature got = run_machine(prog, 6, 2, threads);
        CHECK(got.panicked_sm == 3u);
        require_identical(ref, got);
    }
}

TEST_CASE("Multi-SM threads: two SMs faulting in the same cycle name the lower SM at every thread count",
          "[multi_sm][threads][panic]") {
    // SMs 2 and 4 run the same path to the same EBREAK and fault in the same
    // cycle; SM 4's tick may well finish first on the pool, but the machine
    // takes the first panicked SM in SM order, as a serial sweep would.
    const std::vector<uint32_t> prog = panic_program((1u << 2) | (1u << 4), false);
    const Signature ref = run_machine(prog, 6, 2, 1);
    REQUIRE(ref.status == MultiSmMachine::Status::Panicked);
    REQUIRE(ref.panicked_sm == 2u);
    // Both really faulted, in the same cycle.
    REQUIRE(ref.end_state.find("SM 2 panicked=1") != std::string::npos);
    REQUIRE(ref.end_state.find("SM 4 panicked=1") != std::string::npos);
    for (uint32_t threads : {2u, 4u, 6u, 12u}) {
        CAPTURE(threads);
        for (int rep = 0; rep < 3; ++rep) {
            const Signature got = run_machine(prog, 6, 2, threads);
            CHECK(got.panicked_sm == 2u);
            require_identical(ref, got);
        }
    }
    SECTION("every SM faulting at once names SM 0") {
        const std::vector<uint32_t> all = panic_program(0x3F, false);
        const Signature r1 = run_machine(all, 6, 2, 1);
        REQUIRE(r1.panicked_sm == 0u);
        for (uint32_t threads : {4u, 12u}) {
            CAPTURE(threads);
            require_identical(r1, run_machine(all, 6, 2, threads));
        }
    }
    SECTION("staggered faults name the earliest, identically") {
        // SMs 1, 3 and 5 fault, SM 1 first (the delay grows with the SM).
        const std::vector<uint32_t> st = panic_program(0x2A, true);
        const Signature r1 = run_machine(st, 6, 2, 1);
        REQUIRE(r1.panicked_sm == 1u);
        for (uint32_t threads : {4u, 12u}) {
            CAPTURE(threads);
            require_identical(r1, run_machine(st, 6, 2, threads));
        }
    }
}

TEST_CASE("Multi-SM threads: a panic on the SM the barrier waits for is identical at every thread count",
          "[multi_sm][threads][panic][gbarrier]") {
    const std::vector<uint32_t> prog = panic_at_barrier_program();
    const Signature ref = run_machine(prog, 6, 2, 1);
    REQUIRE(ref.status == MultiSmMachine::Status::Panicked);
    REQUIRE(ref.panicked_sm == 4u);
    REQUIRE(ref.node_releases == 0u);
    // The parked SMs were counted parking before the inhibit.
    REQUIRE(ref.parked_cycles > 0u);
    for (uint32_t threads : {2u, 4u, 12u}) {
        CAPTURE(threads);
        require_identical(ref, run_machine(prog, 6, 2, threads));
    }
}

TEST_CASE("Multi-SM threads: run() returns the same status and SM and cycle count at 1 and 4 threads",
          "[multi_sm][threads][panic]") {
    // The machine's own run loop, as the runner drives it.
    for (const auto& prog : {panic_program((1u << 2) | (1u << 4), false), gbar_exchange_program()}) {
        MachineFixture one(6, 2, prog, 4, 1);
        MachineFixture four(6, 2, prog, 4, 4);
        const MultiSmMachine::Status s1 = one.machine->run(40000);
        const MultiSmMachine::Status s4 = four.machine->run(40000);
        CHECK(s1 == s4);
        CHECK(s1 != MultiSmMachine::Status::CyclesExhausted);
        CHECK(one.machine->cycle_count() == four.machine->cycle_count());
        if (s1 == MultiSmMachine::Status::Panicked) {
            CHECK(one.machine->panicked_sm() == 2u);
            CHECK(four.machine->panicked_sm() == 2u);
        }
        for (uint32_t s = 0; s < 6; ++s) {
            std::ostringstream a, b;
            one.sms[s]->stats.report_json(a, 2);
            four.sms[s]->stats.report_json(b, 2);
            CAPTURE(s);
            CHECK(a.str() == b.str());
        }
    }
}
