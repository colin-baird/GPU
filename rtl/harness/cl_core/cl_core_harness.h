// cl_core_harness — the reusable host-side driver for the Verilated F2 CL
// core (`rtl/core/cl_core.sv`), the third member of the harness family and
// the first one that drives NO BARE PORTS AT ALL.
//
// `SmTopHarness` and `SocTopHarness` exist because their DUTs have no host
// control plane: they stand in for the missing §6.1 CSR file and §6.7 load
// path by wiggling `im_*`, `pl_*`, `tl_*`, `lch_*` and a drain predicate of
// their own. `cl_core` HAS that plane — `soc_csr` on an AXI4-Lite face,
// `load_bridge` on an AXI4 write window — so this class is not a stand-in for
// anything. It is the host: CSR pokes over ocl, image loads as dma_pcis write
// bursts, results read back from the AXI3 slaves' one shared store. Every
// contract it depends on (the launch FSM, the §6.5 join, the first-fault
// latch, the §6.6 reset sequence) lives in the DUT, and this class only
// sequences them, exactly as the deployment host will.
//
// It is a LIBRARY, not a testbench: it links `gpu_sim_lib` for the program /
// SFU-image parsers, carries no Catch2 dependency, and reports contract
// violations as strings for its caller to judge. Its consumers are the
// harness smoke suite (`rtl/tb/cl_core_harness/`), a launch-sequencer runner
// that chains the flagship kernels over this same surface, and the runner's
// `rtl_cl` backend.
//
// ---------------------------------------------------------------------
// MULTI-LAUNCH IS THE CONTRACT — the opposite of both siblings.
//
// `SmTopHarness` and `SocTopHarness` are one-launch-per-instance because
// block RAM survives `rst_n` and nothing exists to restore §6.3's "x7–x31 are
// initialized to 0". Here `soc_csr` closes both halves: its launch FSM sweeps
// x1–x31 for every launched warp on EVERY launch (§6.3's RTL note), and
// `CTRL.RESET` runs the quiesce → soc reset → TMEM sweep sequence (§6.6). So
// an instance is a powered-up MACHINE, and a caller chains as many launches
// through it as it likes.
//
// The sequencing rule that follows is easy to get wrong, so it is enforced
// here rather than left to callers. §6.1.1 gives a launch two starting
// points: IDLE, and DONE (the RELAUNCH — same image, same slice map, the L1
// invalidated and the GPRs re-swept by the control plane itself). Image loads
// and slice writes stay legal only from IDLE, and a machine sitting anywhere
// else refuses them with a sticky error bit instead of an exception. So:
//
//   - `load_program()` compares the composed image with the one the machine
//     already holds. An unchanged image is not reloaded and leaves the
//     machine where it is; a changed one is loaded after `ensure_idle()`,
//     which issues `CTRL.RESET` and waits out the sequence when the machine
//     is anywhere but IDLE.
//   - `launch()` relaunches straight from a clean DONE (no panic, no sticky
//     error) and otherwise goes through `ensure_idle()` first.
//
// A chain that launches one program repeatedly therefore runs every launch
// after the first through the relaunch path, and a chain that alternates
// programs runs each launch through the reset path. §6.6's persistence clause
// holds for the whole load surface: the instruction image, the §2.3.3 table
// copies AND the descriptor file (a reset-less prim_ram_mlab in `sfu_unit`)
// all survive the reset sequence, so a caller reloads only what actually
// changed between launches.
//
// ---------------------------------------------------------------------
// CYCLE COUNTS ARE CONTEXT, NOT A CONTRACT — the `SmTopHarness` stance,
// unchanged. In FIXED mode the AXI3 slave models run at the simulator's own
// nominal external-memory latency, which makes the two memories comparable and
// not identical: the RTL transport carries structural pipe depth the timing
// model does not, and several units ship deliberate registered ranks beyond
// their sim mirrors. Use this harness for ARCHITECTURAL results — the bytes in
// memory, the completion verdict, the panic report. `kernel_cycles()` is the
// hardware's own launch→DONE count and is the number worth reporting; the
// harness-side `cycles()` is a wall-clock-ish slow-domain tick count that
// includes the host's own CSR polling.
//
// ---------------------------------------------------------------------
// TWO ELABORATIONS, ONE DRIVER. The SM count is elaborated, not configured,
// so each machine shape is its own Verilated model under its own PREFIX and
// the driver is a template over that model and its count (the `SocTopHarnessT`
// idiom): `ClCoreHarness` is the 1-SM machine (`Vcl_core`), the launch
// sequencer's chains run on it; `ClCoreHarness2` the 2-SM one
// (`Vcl_core_sms2`), the multi-SM e2e kernels' machine. The member
// definitions live in `cl_core_harness_impl.h`; each elaboration's library
// explicitly instantiates its one shape in a translation unit that includes
// that model's header, so a consumer of this header needs neither model's
// header to construct a machine. The instantiated count and the model's
// `-GNUM_SMS` agree by construction: one CMake argument feeds both.
//
// ---------------------------------------------------------------------
// TWO MEMORY MODES, ONE SET OF SLAVES.
//
//   FIXED — each port's `Axi3Slave` times itself: a fixed read latency
//     skewed per channel plus seeded jitter, a short BRESP delay.
//   HBM FABRIC — the simulator's own F2 fabric model behind the RTL bridges'
//     AXI faces (`gpu_sim::HbmAxiFaces` over `gpu_sim::HbmAxiFabric`, the one
//     implementation the `hbm_f2` memory backend runs too): the CL package's
//     register slices, the HBM IP's ports and switch, the controller
//     latencies and the DRAMSim3 pseudo-channel engine under
//     `hbm_fabric_model = "dramsim3"` — or that model's jitter-free
//     fixed-latency slave under `"axi_fixed"`. Each `Axi3Slave` then runs
//     under EXTERNAL TIMING (axi3_slave.h): the fabric decides every ready
//     and every R / B tick, and the slave keeps the bytes and every protocol
//     monitor.
//
// THE ADDRESS MAP under this elaboration (CH_SEL_LSB = 12, SLICE_REMAP = 0) is
// not the deployment's: the bridges zero-extend the SM byte address, so the
// pseudo-channel an access lands on is SM address bits [31:29] — pseudo-
// channel 0 for everything below 512 MB, from every port. SM s channel c is
// HBM port 4s + c, so at two SMs SM 0's ports sit in pseudo-channel 0's own
// switch block and SM 1's one block away (the switch's distance latency and
// its lateral links apply to them). The simulator run that matches it names
// the same map: `--memory-backend=hbm_f2 --hbm-slice-map=passthrough
// --hbm-ch-sel-lsb=12`, which HBM fabric mode requires of the config it is
// given (a config naming another map describes another machine).
#pragma once

#include "axi3_slave.h"
#include "backing_store.h"
#include "gpu_sim/config.h"
#include "gpu_sim/elf_loader.h"
#include "gpu_sim/timing/hbm_f2.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rtl_harness {

// Why `run()` stopped.
enum class ClRunStatus {
    Completed,  // STATUS.DONE without PANIC — the §6.5 join, in hardware
    Panicked,   // STATUS.PANIC (§4.8.1 on any SM; DONE is set with it)
    Timeout     // the slow-cycle budget ran out, or the harness latched an
                // invariant error (check `invariant_error()` to tell them
                // apart)
};

// The first fault of the launch, read out of the §6.1.1 panic registers.
struct ClPanicRecord {
    bool valid = false;
    uint32_t sm = 0;
    uint32_t warp = 0;
    uint32_t cause = 0;
    // PANIC_PC is populated only for the walk-panic report face; the
    // issue-side fault face (EBREAK included) exports no PC and reads 0 — an
    // `sm_top` export gap logged in UNTESTED.md, not a latch policy. A host
    // cannot see which face raised the fault, so a zero PC is the only
    // available discriminator and `has_pc` is exactly `pc != 0`. Treat a
    // false `has_pc` as "no PC was published", never as "the fault was at 0".
    bool has_pc = false;
    uint32_t pc = 0;
};

// `Vtop` is the Verilated class of an elaboration whose NUM_SMS is `NumSms`
// (TWO ELABORATIONS, header).
template <typename Vtop, uint32_t NumSms>
class ClCoreHarnessT {
public:
    // ---- geometry mirrors (checked against the DUT at construction) --------
    //
    // Every one of these is verified over AXI-Lite once reset releases, the
    // way host software must: read ID and GEOM0–GEOM2 and refuse a machine
    // that is not the one the map was built for (§6.1.1). A mismatch latches
    // an invariant error rather than being silently tolerated.

    // The elaborated SM count. `CTRL.START` launches every SM at once with
    // one shared PC and warp mask, so the launch sequencer's single-SM chains
    // run on the 1-SM elaboration (a wider one would run N copies of a kernel
    // written for one, at N times the simulation cost) and the multi-SM
    // kernels on the 2-SM one.
    static constexpr uint32_t kNumSms = NumSms;
    // The per-SM channel count (`cl_core`'s NUM_CHANNELS default).
    static constexpr uint32_t kNumChannels = 4;
    static constexpr uint32_t kNumPorts = kNumSms * kNumChannels;
    // §3's resident-warp count and §2.6's lane count.
    static constexpr uint32_t kNumWarps = 8;
    static constexpr uint32_t kLanes = 32;
    // §4.1's image, as `cl_core`'s IMEM_WORDS default declares it.
    static constexpr uint32_t kImemWords = 8192;
    static constexpr uint32_t kImemBytes = kImemWords * 4;
    // §5.7's scratchpad geometry as `smem_pkg` elaborates it — a PACKAGE
    // constant, not a launch-time quantity, and GEOM2 is where the host reads
    // it back.
    static constexpr uint32_t kSmemWords = 8192;
    static constexpr uint32_t kSmemBanks = 16;
    // §6.3's ARG0–ARG5 land in x1–x6.
    static constexpr uint32_t kNumArgs = 6;
    // §2.3.3's table + descriptor image, in words.
    static constexpr uint32_t kSfuImageWords = 1040;
    // §5.6.2's AXI address width, the per-port field width in the packed
    // `hbm_*` planes.
    static constexpr uint32_t kAxiAddrW = 34;
    // The splitter's channel-select bit as these elaborations pin it
    // (-GCH_SEL_LSB, CMakeLists.txt): 4 KB channel stripes.
    static constexpr uint32_t kChSelLsb = 12;
    // `cl_core`'s LD_WIN_BIT: the dma_pcis address bit that selects the HBM
    // data window over the image-load window.
    static constexpr uint32_t kWindowBit = 36;
    // One dma beat, in bytes (the window's only legal AxSIZE).
    static constexpr uint32_t kWindowBeatBytes = 64;

    // ---- the two clock domains --------------------------------------------
    //
    // The deployment ratio: 250 MHz SM domain, 450 MHz AXI domain, expressed
    // as 18 and 10 ticks so the two coincide once every 90 and every CDC
    // crossing drifts through all nine phase alignments (the
    // `tb/avl_axi3_bridge/` discipline).
    static constexpr uint64_t kSlowPeriod = 18;
    static constexpr uint64_t kFastPeriod = 10;

    // Per-channel fixed-latency skew. A uniform-latency harness would leave
    // the port splitter's reorder core dead in every composed run — returns
    // would arrive in issue order anyway — so the skew is a gate condition,
    // not a nicety, and it is deterministic so a run stays reproducible.
    static constexpr int kLatencySkewCycles = 7;
    // Matches `SimConfig::external_memory_latency_cycles` so the two memories
    // cost the same nominally. THESE ARE FAST-DOMAIN CYCLES: the AXI3 slave
    // models live in the `axi_clk` domain, so a latency stated here is 10
    // ticks per unit while an SM cycle is 18. See the file header on why none
    // of it makes the cycle counts comparable.
    static constexpr int kDefaultMemLatencyCycles = 17;

    // `fixed_mem_latency_cycles` sets channel 0's read latency in FIXED
    // mode; channel c runs `kLatencySkewCycles` cycles slower than channel
    // c-1.
    //
    // `hbm_config` non-null selects HBM FABRIC mode (header) and is the
    // fabric's configuration — the `hbm_*` keys, the DRAM clock and the
    // DRAMSim3 output directory of the same `SimConfig` a matched simulator
    // run uses. It must describe this machine: `num_sms` = kNumSms,
    // `hbm_channels_per_sm` = kNumChannels, 128 B lines of 32 B beats,
    // `hbm_slice_map = "passthrough"` and `hbm_ch_sel_lsb` = kChSelLsb;
    // anything else throws std::invalid_argument. The pointer is not kept.
    //
    // `external_store` is the memory this instance runs against. Null — the
    // default — means the instance's own `ByteStore`, so a caller gets a
    // private, zero-filled external memory and never has to think about it. A
    // non-null store is BORROWED: the caller owns it, it must outlive the
    // harness, and its contents are neither cleared at construction nor at
    // destruction. Every one of the `kNumPorts` slave models serves that ONE
    // store — the shared global address space of §5.4/§6.8, and under
    // `SLICE_REMAP=0` the AXI address IS the SM byte address, so the store is
    // the flat SM address space with no remapping in between.
    explicit ClCoreHarnessT(int fixed_mem_latency_cycles = kDefaultMemLatencyCycles,
                            BackingStore* external_store = nullptr,
                            const gpu_sim::SimConfig* hbm_config = nullptr);
    ~ClCoreHarnessT();

    ClCoreHarnessT(const ClCoreHarnessT&) = delete;
    ClCoreHarnessT& operator=(const ClCoreHarnessT&) = delete;

    // ---- load faces (§6.2 steps 1–3, over the dma_pcis load window) --------

    // §6.2 step 1, over the load window. The whole `kImemWords` image is
    // composed locally first: filled with a canonical NOP (an unwritten word
    // reads as 0x00000000, which is an INVALID encoding, §2.1, and a
    // speculative fetch past the end of a program would panic on it), then
    // every segment lying below the image top overlaid on it. Segments above
    // the image top are the host's DATA-window role and go straight into the
    // backing store on every call — on the deployment target those bytes
    // reach HBM over the shell's own DMA path, never through this window.
    //
    // The image is written only when it differs from the one the machine
    // holds (header), and then only as far as it needs to be: the FIRST load
    // writes all `kImemWords` words, so every word past any program is a NOP
    // from then on, and each later load writes up to the larger of its own
    // extent and the previous one's, which re-NOPs whatever the previous
    // program left beyond the new one. Bursts are at most 256 beats.
    void load_program(const gpu_sim::ProgramImage& image);

    // §6.2 step 2: the raw §2.3.3 image, word for word, as one burst at the
    // window's SFU sub-window. Words below the table depth address every
    // lane's table copy; the tail routes to the descriptor file.
    void load_lookup_table(const std::string& path);

    // Host preload of an external-memory region through the MODEL-SHARED
    // VIEW: it stores bytes straight into the backing store the AXI3 slave
    // models serve. It is not a hardware path — `window_write()` below is the
    // one the deployment host has — but it is the cheap one, and it is what a
    // chain runner uses when its memory image is shared with a functional
    // model anyway. The file form loads a whole binary at `base_addr` (the
    // runner's `--data=<file>@<addr>`), as the sibling harnesses' does.
    void load_data(const std::string& path, uint32_t base_addr);
    void load_data(uint32_t base_addr, const uint8_t* data, std::size_t len);

    // §6.3's ARG0–ARG5, held for the NEXT launch. They are not written to the
    // CSRs here: config-class writes are legal only from IDLE, and `launch()`
    // is the entry point that knows the machine is there.
    void preload_args(const std::array<uint32_t, kNumArgs>& args);

    // ---- launch and run ----------------------------------------------------

    // §6.2 steps 3–4. Relaunches from a clean DONE, and otherwise brings the
    // machine to IDLE first (see the header's multi-launch note); then writes
    // NUM_WARPS, START_PC and ARG0–ARG5 and `CTRL.START`.
    //
    // `num_warps` is a COUNT, 1..kNumWarps — `soc_csr` derives the launch
    // mask from it (warp i launches iff i < NUM_WARPS), which is why this
    // face takes a count where the bare-port harnesses take a mask.
    void launch(uint32_t start_pc, uint32_t num_warps);

    // Polls STATUS over AXI-Lite until DONE or PANIC. Each poll is a real
    // AXI-Lite read and so advances the machine by roughly ten slow cycles —
    // the host-faithful cadence, and the reason the budget is generous. The
    // budget is measured in SLOW cycles elapsed since the launch write.
    ClRunStatus run(uint64_t max_slow_cycles);

    // ---- the HBM data window (the host's own path to memory) ---------------
    //
    // §6.7's data window as revised for F2: dma_pcis bursts at
    // `1 << kWindowBit`, carrying RAW physical HBM addresses (the §5.6.2 slice
    // map is the host's to apply, and this elaboration runs SLICE_REMAP=0, so
    // an address here is the SM's own byte address). This is THE HARDWARE PATH
    // — the same bursts the `fpga` runner will issue over XDMA — where
    // `load_data`/`read_mem` are the model-shared view of the same bytes.
    //
    // Both are NON-CONST: they are real AXI bursts and advance the machine by
    // however many cycles the transfer takes. Both are legal only while the
    // machine is not running (IDLE, DONE or PANICKED — results are read back
    // in DONE, before any reset); issued while BUSY the hardware answers
    // SLVERR and the call latches an invariant error rather than throwing.
    // Byte-granular: partial head and tail beats travel under WSTRB.
    void window_write(uint32_t addr, const uint8_t* data, uint32_t len);
    std::vector<uint8_t> window_read(uint32_t addr, uint32_t len);
    uint32_t window_read_word(uint32_t addr);

    // ---- observation -------------------------------------------------------

    std::vector<uint8_t> read_mem(uint32_t addr, uint32_t len) const;
    uint32_t read_mem_word(uint32_t addr) const;

    // Slow-domain (SM-clock) cycles since construction, the harness's own
    // count. It includes reset, image loads and the host's CSR polling, so it
    // is a cost measure, not a kernel measure.
    uint64_t cycles() const { return slow_cycles_; }

    // CYCLE_LO/CYCLE_HI: the hardware-measured launch→DONE count, frozen at
    // DONE or PANIC. This is the kernel's cycle count — the number a runner
    // reports. Not const: it is two AXI-Lite reads, which advance the DUT.
    uint64_t kernel_cycles();

    const ClPanicRecord& panic() const { return panic_; }

    // The first contract violation seen, empty while clean: a slave model's
    // monitor firing, a sticky STATUS error latching, a host face wedging, or
    // a geometry mismatch at construction. A caller that never checks this is
    // not running the checks.
    const std::string& invariant_error() const { return invariant_error_; }

    // How many launches this instance has started, and how many of those
    // started from DONE through the relaunch path rather than from IDLE.
    uint64_t launches() const { return launches_; }
    uint64_t relaunches() const { return relaunches_; }
    // How many times the instruction image was (re)written through the load
    // window.
    uint64_t image_loads() const { return image_loads_; }

    // HBM FABRIC mode's fabric (its traffic census and report), null in
    // FIXED mode.
    const gpu_sim::HbmAxiFabric* hbm_fabric() const {
        return hbm_ ? &hbm_->fabric() : nullptr;
    }

    // Escape hatch for a caller that needs a face this class does not expose.
    // Reading is safe at any point; driving inputs is the harness's job.
    const Vtop& dut() const { return *dut_; }

private:
    // The tick at which one of the two clock levels next changes. Ticks
    // between events are skipped: nothing observable happens on them, and the
    // GPT-2 chains run through this loop.
    static uint64_t next_event_tick(uint64_t t);

    // One clock event: the `tb/cl_core/` tick body, at an event tick.
    void step_event(bool live);
    // Advances to the next slow rising edge (one SM cycle of host time).
    void slow_cycle();
    void sample_slow();

    void quiesce_host();
    void bring_up();
    void check_geometry();

    // Plane <-> view copies around each eval.
    void pull_planes();
    void push_planes();
    // HBM FABRIC mode, once per AXI tick between the two: the fabric's
    // verdict on what the bridges present, into each slave's external timing.
    void drive_hbm();

    // The host's blocking AXI-Lite / load-window primitives.
    uint32_t csr_read(uint32_t addr);
    void csr_write(uint32_t addr, uint32_t data);
    uint32_t load_burst(uint32_t window_addr, const std::vector<uint32_t>& words);

    // One data-window burst: `beats` 64-byte beats from `addr` (which the
    // caller has already aligned), with per-beat strobes for a write. Returns
    // the BRESP / RRESP code; read data lands in `out`.
    uint32_t window_write_burst(uint64_t addr, const uint8_t* data,
                                const uint8_t* mask, uint32_t beats);
    uint32_t window_read_burst(uint64_t addr, uint8_t* out, uint32_t beats);

    // §6.2's sequencing gate: brings the machine to IDLE, running the §6.6
    // reset sequence if it is anywhere else. The first statement of every
    // load / config / launch entry point.
    void ensure_idle();
    // Reads STATUS and reports the sticky error bits as harness failures.
    void check_sticky();
    void capture_panic();

    // The one shared store behind every port, with the address guard: under
    // SLICE_REMAP=0 an AXI address is the SM's own 32-bit byte address, so
    // anything wider is a mis-wire rather than a wide machine.
    uint8_t store_read_byte(uint64_t addr);
    void store_write_byte(uint64_t addr, uint8_t value);

    void fail(const std::string& why);

    // Held by pointer so a consumer of this header needs no Verilated header.
    std::unique_ptr<Vtop> dut_;
    std::array<rtl_tb::Axi3PortView, kNumPorts> view_;
    // HBM FABRIC mode only (null in FIXED mode): the fabric, its per-tick
    // face records and the external timing each slave reads.
    std::unique_ptr<gpu_sim::HbmAxiFaces> hbm_;
    std::vector<gpu_sim::HbmAxiFaces::Presented> hbm_in_;
    std::vector<gpu_sim::HbmAxiFaces::Driven> hbm_out_;
    std::array<rtl_tb::Axi3ExternalTiming, kNumPorts> hbm_timing_ = {};
    // One slave model per channel port. `Axi3Slave` is neither movable nor
    // copyable, so the models live in the heap and only pointers sit here.
    std::vector<std::unique_ptr<rtl_tb::Axi3Slave<rtl_tb::Axi3PortView>>> bfm_;
    rtl_tb::Axi3Slave<rtl_tb::Axi3PortView>& bfm(uint32_t port) {
        return *bfm_[port];
    }

    // The instance's own external memory, used only when the constructor was
    // handed no store. `store_` is the one every access goes through.
    ByteStore own_store_;
    BackingStore* store_ = nullptr;

    // Slow-edge samples of the host-face outputs: an AXI4-Lite/AXI4 face is
    // read at its own clock's rising edge, before the edge is applied.
    bool ocl_awready_s_ = false;
    bool ocl_wready_s_ = false;
    bool ocl_bvalid_s_ = false;
    bool ocl_arready_s_ = false;
    bool ocl_rvalid_s_ = false;
    uint32_t ocl_rdata_s_ = 0;
    bool ld_awready_s_ = false;
    bool ld_wready_s_ = false;
    bool ld_bvalid_s_ = false;
    uint32_t ld_bresp_s_ = 0;
    bool ld_arready_s_ = false;
    bool ld_rvalid_s_ = false;
    bool ld_rlast_s_ = false;
    uint32_t ld_rresp_s_ = 0;
    std::array<uint32_t, 16> ld_rdata_s_ = {};

    uint64_t tick_ = 0;
    bool slow_q_ = false;
    bool fast_q_ = false;
    uint64_t slow_cycles_ = 0;
    uint64_t launch_cycle_ = 0;
    uint64_t launches_ = 0;
    uint64_t relaunches_ = 0;
    uint64_t image_loads_ = 0;
    bool program_loaded_ = false;
    // The instruction image the machine holds (valid once `program_loaded_`),
    // and how many leading words of it belong to the program that put it
    // there, rounded up to whole load-window beats — everything past that
    // extent is the NOP fill.
    std::vector<uint32_t> image_;
    uint32_t image_extent_words_ = 0;
    std::array<uint32_t, kNumArgs> args_ = {};
    ClPanicRecord panic_;
    std::string invariant_error_;
};

}  // namespace rtl_harness

// The elaborated shapes. Each is instantiated once, in its own library
// (rtl/harness/cl_core/CMakeLists.txt: `cl_core_harness` /
// `cl_core_harness_xunique` and `cl_core_harness_sms2`); everywhere else the
// extern declarations keep the member definitions from being instantiated
// against a model whose header is not included. A consumer links the library
// whose alias it uses.
class Vcl_core;
class Vcl_core_sms2;

namespace rtl_harness {

using ClCoreHarness = ClCoreHarnessT<Vcl_core, 1>;
using ClCoreHarness2 = ClCoreHarnessT<Vcl_core_sms2, 2>;

extern template class ClCoreHarnessT<Vcl_core, 1>;
extern template class ClCoreHarnessT<Vcl_core_sms2, 2>;

}  // namespace rtl_harness
