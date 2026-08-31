// soc_top_harness — the reusable host-side driver for the Verilated multi-SM
// machine (`rtl/core/soc_top.sv`), the multi-SM peer of `SmTopHarness` and
// the stand-in for the same missing §6.1/§6.7 control plane, extended per the
// multi-SM launch model: the broadcast load faces are driven once and land in
// every SM, one launch pulse starts ALL SMs, and completion is the §6.5
// all-SMs-DONE join — every SM's drain predicate holding at once, plus every
// external port quiet.
//
// THE MEMORY IS ONE SHARED STORE BEHIND N INDEPENDENT PORTS. `soc_top` has no
// memory interconnect: each SM's §5.6.1 Avalon master is its own external
// port plane, and this harness gives each its own `AvalonSlave` model — but
// all of them read and write the ONE `BackingStore` (the shared global
// address space, §5.4). Cross-SM writes to overlapping addresses within a
// launch are undefined by the spec, and the two slave models serve their
// ports independently, so this harness neither detects nor orders such a
// collision — exactly the hardware's posture.
//
// THE BFM SPEAKS TO A PORT VIEW, NOT THE DUT. `rtl_tb::AvalonSlave<Dut>`
// binds the scalar `avl_*` member names; `soc_top` carries them as per-SM
// packed planes. `AvlPortView` below is a plain struct with the scalar names
// the BFM expects; `step()` copies plane slices into the views before the
// slaves observe and copies the slaves' drives back into the planes before
// the DUT evaluates.
//
// ONE KERNEL LAUNCH PER INSTANCE, as for `SmTopHarness` and for the same
// reason: block RAM contents survive `rst_n` and the register-clearing
// `CTRL.RESET` does not exist. Construct, load, launch, run, read back,
// destroy.
#pragma once

#include "Vsoc_top.h"
#include "avalon_slave.h"
#include "backing_store.h"
#include "gpu_sim/elf_loader.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace rtl_harness {

// Why `run()` stopped (the SmTopHarness statuses, over the join).
enum class SocRunStatus {
    Completed,  // §6.5's multi-SM termination: every SM done AND quiet
    Panicked,   // §4.8.1 on ANY SM: the first fault halts the whole launch
    Timeout
};

enum class SocPanicFace { Issue, Divergence };

// The first fault seen on any SM, latched, with the SM that raised it.
struct SocPanicRecord {
    bool valid = false;
    uint32_t sm = 0;
    SocPanicFace face = SocPanicFace::Issue;
    uint32_t warp = 0;
    uint32_t cause = 0;
    bool has_pc = false;  // the issue face publishes no PC (SmTopHarness note)
    uint32_t pc = 0;
};

// The scalar Avalon face `rtl_tb::AvalonSlave` expects, as a plain struct.
// One instance per SM port; `SocTopHarness::step()` is the only reader and
// writer besides the BFM.
struct AvlPortView {
    // Master outputs (harness copies DUT plane -> view; BFM reads).
    uint8_t avl_read = 0;
    uint8_t avl_write = 0;
    uint32_t avl_address = 0;
    uint32_t avl_burstcount = 0;
    uint32_t avl_byteenable = 0;
    uint32_t avl_writedata[rtl_tb::kAvlWords] = {};
    // Slave inputs (BFM writes; harness copies view -> DUT plane).
    uint8_t avl_waitrequest = 0;
    uint8_t avl_readdatavalid = 0;
    uint32_t avl_readdata[rtl_tb::kAvlWords] = {};
};

class SocTopHarness {
public:
    // The Verilated `soc_top`'s elaborated SM count (its NUM_SMS default).
    static constexpr uint32_t kNumSms = 2;
    // Per-SM geometry, as for SmTopHarness (the DUT's elaborated packages).
    static constexpr uint32_t kImemWords = 2048;
    static constexpr uint32_t kImemBytes = kImemWords * 4;
    static constexpr uint32_t kNumWarps = 8;
    static constexpr uint32_t kLanes = 32;
    static constexpr uint32_t kWarpW = 3;       // issue_pkg::WARP_W
    static constexpr uint32_t kNumFixed = 3;    // dispatch_pkg::NUM_FIXED
    static constexpr uint32_t kBurstW = 11;     // lsu_pkg::BURSTCOUNT_W
    static constexpr uint32_t kSmemWords = 8192;
    static constexpr uint32_t kSmemBanks = 16;
    static constexpr uint32_t kNumArgs = 6;
    static constexpr uint32_t kSfuImageWords = 1040;
    // §6.5's settle window, as SmTopHarness derives it (its header note).
    static constexpr uint64_t kSettleCycles = 64;
    static constexpr int kDefaultMemLatencyCycles = 17;

    // `external_store` as for SmTopHarness: null means the instance's own
    // zero-filled ByteStore; non-null is BORROWED and shared by every port.
    explicit SocTopHarness(int fixed_mem_latency_cycles = kDefaultMemLatencyCycles,
                           BackingStore* external_store = nullptr);
#if defined(GPU_SIM_USE_DRAMSIM3)
    // Run-time memory-model choice, as for SmTopHarness. Each SM's port gets
    // its OWN slave in the named mode — in DRAM mode that is one independent
    // DRAMSim3 channel per SM, which is the static-partition topology's
    // per-SM channel group at its smallest.
    explicit SocTopHarness(const rtl_tb::RuntimeMode& memory_model,
                           BackingStore* external_store = nullptr);
#endif
    ~SocTopHarness();

    SocTopHarness(const SocTopHarness&) = delete;
    SocTopHarness& operator=(const SocTopHarness&) = delete;

    // ---- load faces (§6.2 steps 1–3; broadcast — every SM gets the image) --
    void load_program(const gpu_sim::ProgramImage& image);
    void load_lookup_table(const std::string& path);
    void load_data(const std::string& path, uint32_t base_addr);
    void load_data(uint32_t base_addr, const uint8_t* data, std::size_t len);
    void preload_args(uint32_t warp_mask, const std::array<uint32_t, kNumArgs>& args);

    // ---- launch and run ----------------------------------------------------
    // §6.2 step 4 on EVERY SM at once: one shared PC and warp mask, the
    // per-SM valid bits all pulsed together. Legal once per instance.
    void launch(uint32_t start_pc, uint32_t warp_mask);
    void step();
    SocRunStatus run(uint64_t max_cycles);

    // ---- observation -------------------------------------------------------
    std::vector<uint8_t> read_mem(uint32_t addr, uint32_t len) const;
    uint32_t read_mem_word(uint32_t addr) const;
    uint64_t cycles() const { return cycle_; }
    const SocPanicRecord& panic() const { return panic_; }
    bool drained() const;
    const std::string& invariant_error() const { return invariant_error_; }

    // §5.6.1 traffic census, per SM port.
    uint64_t avalon_reads(uint32_t sm) const { return avalon_reads_[sm]; }
    uint64_t avalon_writes(uint32_t sm) const { return avalon_writes_[sm]; }

    // §4.9.1's per-SM ready plane, as `soc_top` re-exports the sync node's own
    // input. Observability: a machine that hangs AT a grid barrier is
    // distinguishable from one hung anywhere else by exactly this plane, and
    // the join needs no driving here — `gbar_sync_node` is inside the DUT.
    uint32_t gbar_ready_plane() const {
        return static_cast<uint32_t>(dut_.gbar_ready_q);
    }
    // The number of cycles on which at least one SM presented ready. A launch
    // whose kernel executes no `GBARRIER` must report zero.
    uint64_t gbar_ready_cycles() const { return gbar_ready_cycles_; }
    bool avalon_commanded(uint32_t sm) const {
        return (avalon_reads_[sm] + avalon_writes_[sm]) != 0;
    }

    const Vsoc_top& dut() const { return dut_; }

private:
    bool machine_quiet() const;
    void idle_inputs();
    void bring_up();
    void tmem_zero_sweep();
    void write_image_word(uint32_t word_index, uint32_t value);
    void check_invariants();
    void observe_pre_edge();
    void apply_accepted_beats(uint32_t sm);
    void fail(const std::string& why);
    void finish_construction();

    // Plane <-> view copies around each eval (header note).
    void pull_port_outputs();
    void push_port_inputs();

    Vsoc_top dut_;
    std::array<AvlPortView, kNumSms> view_;
    // One slave model per port. AvalonSlave is neither movable nor copyable,
    // so the pair is built in place; `bfm(s)` is the indexed access.
    rtl_tb::AvalonSlave<AvlPortView> bfm0_;
    rtl_tb::AvalonSlave<AvlPortView> bfm1_;
    rtl_tb::AvalonSlave<AvlPortView>& bfm(uint32_t sm) {
        return sm == 0 ? bfm0_ : bfm1_;
    }
    const rtl_tb::AvalonSlave<AvlPortView>& bfm(uint32_t sm) const {
        return sm == 0 ? bfm0_ : bfm1_;
    }

    ByteStore own_store_;
    BackingStore* store_ = nullptr;

    uint64_t cycle_ = 0;
    uint64_t settled_cycles_ = 0;
    uint64_t gbar_ready_cycles_ = 0;
    std::array<uint64_t, kNumSms> avalon_reads_ = {};
    std::array<uint64_t, kNumSms> avalon_writes_ = {};
    // Per-port beat position inside the current write burst (SmTopHarness's
    // `write_beat_`, one per independent port).
    std::array<uint32_t, kNumSms> write_beat_ = {};
    bool launched_ = false;
    bool program_loaded_ = false;
    SocPanicRecord panic_;
    std::string invariant_error_;
};

}  // namespace rtl_harness
