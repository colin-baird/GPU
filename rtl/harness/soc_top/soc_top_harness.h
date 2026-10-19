// soc_top_harness — the reusable host-side driver for the Verilated multi-SM
// machine (`rtl/core/soc_top.sv`), the multi-SM peer of `SmTopHarness` and
// the stand-in for the same missing §6.1/§6.7 control plane, extended per the
// multi-SM launch model: the broadcast load faces are driven once and land in
// every SM, one launch pulse starts ALL SMs, and completion is the §6.5
// all-SMs-DONE join — every SM's drain predicate holding at once, plus every
// external port quiet.
//
// THE MEMORY IS ONE SHARED STORE BEHIND N x C INDEPENDENT PORTS. `soc_top`
// has no memory interconnect: each SM's §5.6.1 Avalon master fans out through
// its own `mem_port_splitter` into NUM_CHANNELS external port planes, and this
// harness gives every one of them its own `AvalonSlave` model — but all of
// them read and write the ONE `BackingStore` (the shared global address space,
// §5.4). Cross-SM writes to overlapping addresses within a launch are
// undefined by the spec, and the slave models serve their ports independently,
// so this harness neither detects nor orders such a collision — exactly the
// hardware's posture.
//
// THE CHANNELS ARE DELIBERATELY SKEWED. A uniform-latency harness would make
// the splitter's reorder core dead code in every composed run: returns would
// arrive in issue order anyway and I1 would never be tested. So channel c of
// every SM runs at `base + kLatencySkewCycles * c` cycles in fixed-latency
// mode — deterministic, so a run is still bit-reproducible — and gets its own
// DRAMSim3 engine in DRAM mode. The skew is a gate condition, not a nicety.
//
// THE BFM SPEAKS TO A PORT VIEW, NOT THE DUT. `rtl_tb::AvalonSlave<Dut>`
// binds the scalar `avl_*` member names; `soc_top` carries them as per-SM,
// per-channel packed planes. `AvlPortView` below is a plain struct with the
// scalar names the BFM expects; `step()` copies plane slices into the views
// before the slaves observe and copies the slaves' drives back into the planes
// before the DUT evaluates. A PORT INDEX is `sm * kNumChannels + channel`
// throughout, matching the packed-plane bit and word order.
//
// WRITE COMPLETION IS A SIDEBAND, NOT A BUS RESPONSE. Avalon-MM posts writes
// and synthesizes no response (§5.6.1), so the splitter learns that a write
// reached memory only from `avl_wr_complete`. This harness pulses a port's bit
// for one cycle after the slave model accepts that burst's final beat — the
// local commit point, since that is when the bytes are in the backing store.
//
// ONE KERNEL LAUNCH PER INSTANCE, as for `SmTopHarness` and for the same
// reason: block RAM contents survive `rst_n` and the register-clearing
// `CTRL.RESET` does not exist. Construct, load, launch, run, read back,
// destroy.
//
// ONE DRIVER, SEVERAL ELABORATIONS. The SM count is elaborated, not
// configured, so each machine shape is its own Verilated model under its own
// PREFIX and the driver is a template over that model and its count:
// `SocTopHarness` is the 2-SM machine (`Vsoc_top`), `SocTopHarness6` the
// six-SM deployment shape (`Vsoc_top6`, resources/aws_f2_target.md). The
// member definitions live in `soc_top_harness_impl.h`; each elaboration's
// library explicitly instantiates its one shape in a translation unit that
// includes that model's header, so a consumer of this header needs neither
// model's header to construct a machine. The instantiated count and the
// model's `-GNUM_SMS` agree by construction: one CMake argument feeds both
// the verilate() call and SOC_TOP_ELAB_NUM_SMS.
#pragma once

#include "avalon_slave.h"
#include "backing_store.h"
#include "gpu_sim/elf_loader.h"

#include <array>
#include <cstdint>
#include <memory>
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
// One instance per (SM, channel) port; `SocTopHarnessT::step()` is the only
// reader and writer besides the BFM.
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

template <typename Vtop, uint32_t NumSms>
class SocTopHarnessT {
public:
    // The Verilated `soc_top`'s elaborated SM count (the `-GNUM_SMS` its
    // library's verilate() call passes, from the same CMake argument as the
    // instantiation's count).
    static constexpr uint32_t kNumSms = NumSms;
    // The elaborated per-SM channel count (`soc_top`'s NUM_CHANNELS default,
    // which the CMake `verilate()` call leaves alone; only CH_SEL_LSB is
    // overridden for simulation, so kernels span channels).
    static constexpr uint32_t kNumChannels = 4;
    static constexpr uint32_t kNumPorts = kNumSms * kNumChannels;
    // Per-channel fixed-latency skew (header: the reorder core must be live).
    static constexpr int kLatencySkewCycles = 7;
    // Per-SM geometry, as for SmTopHarness (the DUT's elaborated packages).
    static constexpr uint32_t kImemWords = 8192;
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
    // The sim's latency and the slave delay derived from it, as SmTopHarness.
    static constexpr int kDefaultMemLatencyCycles = 17;
    static constexpr int kDefaultFixedDelayCycles =
        rtl_tb::sm_fixed_delay_for_sim_latency(kDefaultMemLatencyCycles);

    // `external_store` as for SmTopHarness: null means the instance's own
    // zero-filled ByteStore; non-null is BORROWED and shared by every port.
    // `fixed_mem_delay_cycles` is channel 0's slave delay (acceptance to the
    // first beat), not a sim latency — convert a `SimConfig` latency through
    // `rtl_tb::sm_fixed_delay_for_sim_latency` first, as SmTopHarness.
    explicit SocTopHarnessT(int fixed_mem_delay_cycles = kDefaultFixedDelayCycles,
                            BackingStore* external_store = nullptr);
#if defined(GPU_SIM_USE_DRAMSIM3)
    // Run-time memory-model choice, as for SmTopHarness. Every (SM, channel)
    // port gets its OWN slave in the named mode — in DRAM mode that is one
    // independent DRAMSim3 engine per channel, which is the static-partition
    // topology's per-SM channel GROUP made concrete.
    explicit SocTopHarnessT(const rtl_tb::RuntimeMode& memory_model,
                            BackingStore* external_store = nullptr);
#endif
    ~SocTopHarnessT();

    SocTopHarnessT(const SocTopHarnessT&) = delete;
    SocTopHarnessT& operator=(const SocTopHarnessT&) = delete;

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

    // §5.6.1 traffic census. The per-SM form sums that SM's channels, which is
    // what a caller asking "did this SM touch memory" means; the per-channel
    // form is what a caller checking the address map's spread wants.
    uint64_t avalon_reads(uint32_t sm) const { return sm_census(avalon_reads_, sm); }
    uint64_t avalon_writes(uint32_t sm) const { return sm_census(avalon_writes_, sm); }
    uint64_t avalon_reads(uint32_t sm, uint32_t ch) const {
        return avalon_reads_[port_index(sm, ch)];
    }
    uint64_t avalon_writes(uint32_t sm, uint32_t ch) const {
        return avalon_writes_[port_index(sm, ch)];
    }

    // §4.9.1's per-SM ready plane — each SM's own raw predicate, exported
    // BEFORE the splitter-idle fold (the sync node joins on the folded form).
    // Observability: a machine that hangs AT a grid barrier is
    // distinguishable from one hung anywhere else by exactly this plane, and
    // the join needs no driving here — `gbar_sync_node` is inside the DUT.
    uint32_t gbar_ready_plane() const;
    // The number of cycles on which at least one SM presented ready. A launch
    // whose kernel executes no `GBARRIER` must report zero.
    uint64_t gbar_ready_cycles() const { return gbar_ready_cycles_; }
    bool avalon_commanded(uint32_t sm) const {
        return (avalon_reads(sm) + avalon_writes(sm)) != 0;
    }

    const Vtop& dut() const { return *dut_; }

private:
    static constexpr uint32_t port_index(uint32_t sm, uint32_t ch) {
        return sm * kNumChannels + ch;
    }
    static uint64_t sm_census(const std::array<uint64_t, kNumPorts>& counts,
                              uint32_t sm) {
        uint64_t total = 0;
        for (uint32_t c = 0; c < kNumChannels; c++) total += counts[port_index(sm, c)];
        return total;
    }

    bool machine_quiet() const;
    void idle_inputs();
    void bring_up();
    void tmem_zero_sweep();
    void write_image_word(uint32_t word_index, uint32_t value);
    void check_invariants();
    void observe_pre_edge();
    void apply_accepted_beats(uint32_t port);
    void fail(const std::string& why);
    void finish_construction();

    // Plane <-> view copies around each eval (header note).
    void pull_port_outputs();
    void push_port_inputs();

    // Heap-held so this header compiles against a forward declaration of
    // the model (header note): only the instantiating TU sees its layout.
    std::unique_ptr<Vtop> dut_;
    std::array<AvlPortView, kNumPorts> view_;
    // One slave model per (SM, channel) port. AvalonSlave is neither movable
    // nor copyable — the DRAMSim3 read callback captures `this` — so the
    // models live in the heap and only the pointers sit in the vector.
    std::vector<std::unique_ptr<rtl_tb::AvalonSlave<AvlPortView>>> bfm_;
    rtl_tb::AvalonSlave<AvlPortView>& bfm(uint32_t port) { return *bfm_[port]; }
    const rtl_tb::AvalonSlave<AvlPortView>& bfm(uint32_t port) const {
        return *bfm_[port];
    }

    ByteStore own_store_;
    BackingStore* store_ = nullptr;

    uint64_t cycle_ = 0;
    uint64_t settled_cycles_ = 0;
    uint64_t gbar_ready_cycles_ = 0;
    std::array<uint64_t, kNumPorts> avalon_reads_ = {};
    std::array<uint64_t, kNumPorts> avalon_writes_ = {};
    // Per-port beat position inside the current write burst (SmTopHarness's
    // `write_beat_`, one per independent port).
    std::array<uint32_t, kNumPorts> write_beat_ = {};
    // The `avl_wr_complete` sideband: `pending_` is set when a slave accepts a
    // burst's final beat, and becomes the next cycle's one-cycle pulse.
    std::array<bool, kNumPorts> wr_complete_pulse_ = {};
    std::array<bool, kNumPorts> wr_complete_pending_ = {};
    bool launched_ = false;
    bool program_loaded_ = false;
    SocPanicRecord panic_;
    std::string invariant_error_;
};

}  // namespace rtl_harness

// The elaborated shapes. Each is instantiated once, in its own library
// (rtl/harness/soc_top/CMakeLists.txt); everywhere else the extern
// declarations keep the member definitions from being instantiated against a
// model whose header is not included.
class Vsoc_top;
class Vsoc_top6;

namespace rtl_harness {

using SocTopHarness = SocTopHarnessT<Vsoc_top, 2>;
using SocTopHarness6 = SocTopHarnessT<Vsoc_top6, 6>;

extern template class SocTopHarnessT<Vsoc_top, 2>;
extern template class SocTopHarnessT<Vsoc_top6, 6>;

}  // namespace rtl_harness
