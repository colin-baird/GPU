// The CL-core harness smoke for `ClCoreHarness` — the F2 launch surface
// driven the way the deployment host drives it: CSR pokes over ocl, the
// instruction image as one dma_pcis write burst, results read back from the
// AXI3 slaves' one shared store. Nothing here touches a bare port, because
// `cl_core` has none left to touch.
//
// WHAT THIS COVERS. That the LIBRARY presents the surface a launch-sequencer
// runner needs, over a machine that is the one it thinks it is:
//
//   - the geometry mirrors hold against the DUT's own ID/GEOM registers
//     (construction checks them and latches an error if they disagree);
//   - `load_program`'s image composition is real — a NOP-filled image with
//     the kernel's segment overlaid, sent in load-window bursts;
//   - MULTI-LAUNCH, the contract that separates this harness from its two
//     siblings: five launches on one powered-up instance. Launches 1–4 each
//     change the image, so the machine is brought back to IDLE through the
//     reset sequence automatically between them. Launch 2 is the §6.3
//     relaunch-sweep witness — it stores x17, which launch 1 left holding a
//     nonzero witness word in every launched lane, and a zero readback is
//     the sweep working. Launch 5 repeats launch 4's image, so it takes the
//     START-from-DONE relaunch with no reload and no reset;
//   - the panic path and recovery: EBREAK reports through the §6.1.1 panic
//     registers, and the next launch runs normally;
//   - RESULT EXTRACTION OVER THE HBM DATA WINDOW: launch 1's results are read
//     back with `window_read`, the path the deployment host has, rather than
//     out of the shared store the models sit on.
//
// EVERY EXPECTATION IS HAND-DERIVED from §2.1's field layouts, §6.1.1's
// register map, §6.3's arguments and relaunch sweep, §6.4's identity CSRs and
// §6.5's ECALL/EBREAK — nothing read off the DUT and nothing off the
// simulator.
//
// SMOKE TIER ONLY (rtl/CLAUDE.md's settle-first rule): `cl_core` and its
// members are in their exploration windows; the directed suites are owed at
// settle.
#include "catch.hpp"

#include "cl_core_harness.h"
#include "rv32_witness_kernels.h"

#include <cstdint>
#include <vector>

using rtl_harness::ClCoreHarness;
using rtl_harness::ClRunStatus;
using rtl_tb::ebreak;
using rtl_tb::identity_body;
using rtl_tb::kTextBase;
using rtl_tb::zero_witness_body;

namespace {

constexpr uint32_t kNumSms = ClCoreHarness::kNumSms;
constexpr uint32_t kLanes = ClCoreHarness::kLanes;
constexpr uint32_t kWarps = 2;
// One launch's budget in SM cycles. Generous: each STATUS poll is a real
// AXI-Lite read, so the host's own cadence is part of the count.
constexpr uint64_t kRunBudget = 400000;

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

// The §6.4 witness word every lane of the identity kernel stores at its
// SM-global thread slot.
uint32_t identity_word(uint32_t sm, uint32_t warp, uint32_t lane) {
    return (kNumSms << 24) | (sm << 16) | (warp << 8) | lane;
}

// The same check over the HBM DATA WINDOW — the extraction path the
// deployment host has, where `read_mem` is the model-shared view of the same
// bytes. One launch is verified this way so the library gate covers the
// window, not just the store behind it.
void check_identity_via_window(ClCoreHarness& m, uint32_t base) {
    const uint32_t words = kNumSms * kWarps * kLanes;
    const std::vector<uint8_t> bytes = m.window_read(base, words * 4);
    REQUIRE(bytes.size() == words * 4);
    for (uint32_t s = 0; s < kNumSms; s++) {
        for (uint32_t w = 0; w < kWarps; w++) {
            for (uint32_t lane = 0; lane < kLanes; lane++) {
                const uint32_t gtid = ((s * kWarps + w) * kLanes) + lane;
                const uint32_t got =
                    static_cast<uint32_t>(bytes[gtid * 4]) |
                    (static_cast<uint32_t>(bytes[gtid * 4 + 1]) << 8) |
                    (static_cast<uint32_t>(bytes[gtid * 4 + 2]) << 16) |
                    (static_cast<uint32_t>(bytes[gtid * 4 + 3]) << 24);
                INFO("sm " << s << " warp " << w << " lane " << lane);
                CHECK(got == identity_word(s, w, lane));
            }
        }
    }
}

void check_identity(const ClCoreHarness& m, uint32_t base) {
    for (uint32_t s = 0; s < kNumSms; s++) {
        for (uint32_t w = 0; w < kWarps; w++) {
            for (uint32_t lane = 0; lane < kLanes; lane++) {
                const uint32_t gtid = ((s * kWarps + w) * kLanes) + lane;
                INFO("sm " << s << " warp " << w << " lane " << lane);
                CHECK(m.read_mem_word(base + gtid * 4) ==
                      identity_word(s, w, lane));
            }
        }
    }
}

}  // namespace

TEST_CASE("ClCoreHarness: five launches on one powered-up instance, over the "
          "host's own CSR and load-window surface",
          "[rtl][cl_core][harness]") {
    ClCoreHarness m;
    // Construction read ID and GEOM0-GEOM2 over AXI-Lite and compared them
    // against the class's mirrors; a clean error string is that comparison
    // passing.
    INFO(m.invariant_error());
    REQUIRE(m.invariant_error().empty());
    REQUIRE(m.launches() == 0);

    // ---- launch 1: the identity witness -----------------------------------
    // `load_program` composes the whole NOP-filled image locally with this
    // segment overlaid at kTextBase and sends it as one burst, so the kernel
    // running at all proves the composition placed it where §6.2's START_PC
    // says it is.
    constexpr uint32_t kBase1 = 0x20000;
    m.load_program(image_of(identity_body()));
    m.preload_args({kBase1, 0, 0, 0, 0, 0});
    m.launch(kTextBase, kWarps);
    REQUIRE(m.run(kRunBudget) == ClRunStatus::Completed);
    INFO(m.invariant_error());
    REQUIRE(m.invariant_error().empty());
    // Read back through the data window — the host's own path — while the
    // machine sits in DONE, which is exactly the state `host_allow` covers so
    // that results can be extracted before any reset.
    check_identity_via_window(m, kBase1);
    INFO(m.invariant_error());
    REQUIRE(m.invariant_error().empty());
    CHECK(m.kernel_cycles() > 0);

    // ---- launch 2: the §6.3 relaunch sweep, with NO explicit reset ---------
    // The machine is sitting in DONE, where §6.1.1 refuses image loads; the
    // harness's own sequencing gate is what brings it back to IDLE for the
    // new image, and this arm is that path under test. The kernel stores
    // x17 WITHOUT WRITING IT — launch 1 left a nonzero witness word there in
    // every launched lane — so a zero readback is the launch FSM's GPR sweep
    // working and a witness word is a relaunch inheriting the last kernel's
    // registers.
    constexpr uint32_t kBase2 = 0x30000;
    m.load_program(image_of(zero_witness_body()));
    m.preload_args({kBase2, 0, 0, 0, 0, 0});
    m.launch(kTextBase, kWarps);
    REQUIRE(m.run(kRunBudget) == ClRunStatus::Completed);
    INFO(m.invariant_error());
    REQUIRE(m.invariant_error().empty());
    for (uint32_t g = 0; g < kNumSms * kWarps * kLanes; g++) {
        INFO("gtid " << g);
        CHECK(m.read_mem_word(kBase2 + g * 4) == 0u);
    }

    // ---- launch 3: the panic path -----------------------------------------
    m.load_program(image_of({ebreak()}));
    m.launch(kTextBase, kWarps);
    REQUIRE(m.run(kRunBudget) == ClRunStatus::Panicked);
    REQUIRE(m.panic().valid);
    CHECK(m.panic().sm == 0);
    // EBREAK reports on the issue-side fault face, which carries warp and
    // cause but NO PC, so PANIC_PC reads 0 and `has_pc` is false. The cause is
    // r31's software-defined value (§4.8.3), which the relaunch sweep zeroed —
    // a third witness that the sweep ran.
    CHECK_FALSE(m.panic().has_pc);
    CHECK(m.panic().pc == 0u);
    CHECK(m.panic().cause == 0u);
    INFO(m.invariant_error());
    CHECK(m.invariant_error().empty());

    // ---- launch 4: full recovery ------------------------------------------
    constexpr uint32_t kBase3 = 0x40000;
    m.load_program(image_of(identity_body()));
    m.preload_args({kBase3, 0, 0, 0, 0, 0});
    m.launch(kTextBase, kWarps);
    REQUIRE(m.run(kRunBudget) == ClRunStatus::Completed);
    check_identity(m, kBase3);
    CHECK_FALSE(m.panic().valid);

    CHECK(m.kernel_cycles() > 0);
    INFO(m.invariant_error());
    CHECK(m.invariant_error().empty());
    CHECK(m.launches() == 4);
    CHECK(m.relaunches() == 0);
    CHECK(m.image_loads() == 4);

    // ---- launch 5: the same image again — the START-from-DONE relaunch -----
    // `load_program` finds the image the machine already holds and leaves
    // the machine in DONE, and `launch` starts from there: no reload and no
    // reset, with the new ARG0 honoured.
    constexpr uint32_t kBase4 = 0x48000;
    m.load_program(image_of(identity_body()));
    m.preload_args({kBase4, 0, 0, 0, 0, 0});
    m.launch(kTextBase, kWarps);
    REQUIRE(m.run(kRunBudget) == ClRunStatus::Completed);
    check_identity(m, kBase4);
    CHECK(m.launches() == 5);
    CHECK(m.relaunches() == 1);
    CHECK(m.image_loads() == 4);
    INFO(m.invariant_error());
    CHECK(m.invariant_error().empty());
}
