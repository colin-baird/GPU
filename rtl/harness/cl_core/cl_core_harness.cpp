#include "cl_core_harness.h"

#include "axi3_planes.h"
#include "gpu_sim/sfu_descriptor.h"

#include <stdexcept>
#include <utility>

namespace rtl_harness {
namespace {

// ADDI x0, x0, 0 — the canonical NOP the image is pre-filled with (an
// unwritten 0x00000000 is an INVALID encoding, §2.1).
constexpr uint32_t kNopWord = 0x00000013u;

// §6.1.1's register map.
constexpr uint32_t kCtrl = 0x000;
constexpr uint32_t kStatus = 0x004;
constexpr uint32_t kNumWarpsReg = 0x008;
constexpr uint32_t kStartPc = 0x00C;
constexpr uint32_t kArg0 = 0x020;
constexpr uint32_t kPanicSm = 0x040;
constexpr uint32_t kPanicWarp = 0x044;
constexpr uint32_t kPanicPc = 0x048;
constexpr uint32_t kPanicCause = 0x04C;
constexpr uint32_t kCycleLo = 0x068;
constexpr uint32_t kCycleHi = 0x06C;
constexpr uint32_t kIdReg = 0x070;
constexpr uint32_t kGeom0 = 0x074;
constexpr uint32_t kGeom1 = 0x078;
constexpr uint32_t kGeom2 = 0x07C;

constexpr uint32_t kCtrlStart = 1u << 0;
constexpr uint32_t kCtrlReset = 1u << 1;

constexpr uint32_t kStBusy = 1u << 0;
constexpr uint32_t kStDone = 1u << 1;
constexpr uint32_t kStPanic = 1u << 2;
constexpr uint32_t kStRstPend = 1u << 3;
constexpr uint32_t kStRstTimeout = 1u << 4;
constexpr uint32_t kStCfgErr = 1u << 5;
constexpr uint32_t kStLoadErr = 1u << 6;
constexpr uint32_t kStAxiErr = 1u << 7;

// "F2GC" — the §6.1.1 identity word.
constexpr uint32_t kIdentValue = 0x46324743u;

// The load window's split (`load_bridge`'s TL_SEL_BIT): the SFU image starts
// here, the instruction image below it.
constexpr uint32_t kSfuWindow = 1u << 20;
// A load-window beat is 512 bits, and one AXI4 burst is at most 256 beats.
constexpr uint32_t kBeatWords = 16;
constexpr uint32_t kMaxBurstBeats = 256;

// Bounds on the blocking host primitives. Generous — a face that has not
// answered in this many SM cycles is wedged, not slow.
constexpr int kHandshakeSlowCycles = 2000;
constexpr int kResetPolls = 4000;

}  // namespace

static_assert(ClCoreHarness::kImemBytes == GPU_INSTR_MEM_BYTES,
              "the harness image size must match the build's instruction memory");
static_assert(ClCoreHarness::kSfuImageWords == gpu_sim::sfu::kImageWords,
              "the harness SFU image size must match the sim's");
// The harness mirrors the DUT's elaborated geometry; the CMake verilate()
// call pins -GNUM_SMS on the RTL end and `check_geometry()` proves the pair
// agree at run time, over the same registers host software reads.
static_assert(ClCoreHarness::kNumSms == 1,
              "ClCoreHarness mirrors the DUT's elaborated NUM_SMS");
static_assert(ClCoreHarness::kNumChannels == 4,
              "ClCoreHarness mirrors the DUT's elaborated NUM_CHANNELS");
static_assert(ClCoreHarness::kImemWords % kBeatWords == 0,
              "the instruction image must fill whole load-window beats");

ClCoreHarness::ClCoreHarness(int fixed_mem_latency_cycles,
                             BackingStore* external_store)
    : store_(external_store != nullptr ? external_store : &own_store_) {
    for (uint32_t p = 0; p < kNumPorts; p++) {
        // A port index is `sm * kNumChannels + channel`, so the skew below is
        // keyed on the channel within its SM's port group.
        const int channel = static_cast<int>(p % kNumChannels);
        rtl_tb::Axi3Config cfg;
        cfg.seed = 0xF2C0DEu + p * 0x1D3u;
        // No ready jitter and no inter-beat gaps: this harness is the
        // performance instrument of the family, and the protocol corners
        // jitter reaches are the directed bridge TB's job. (`ready_pct` is
        // the density with which a ready is held LOW, so zero is
        // always-ready.)
        cfg.ready_pct = 0;
        cfg.rd_gap_pct = 0;
        cfg.rd_latency =
            fixed_mem_latency_cycles + kLatencySkewCycles * channel;
        cfg.b_latency = 2 + channel;
        // Port 0 is the one the host data window shares with SM 0 channel 0
        // through `hbm_port_mux`, so its monitor takes the two-master ID rule
        // and the AXI3 burst shapes the window's chopper emits. Every other
        // port stays strict.
        cfg.muxed_port = (p == 0);
        bfm_.push_back(
            std::make_unique<rtl_tb::Axi3Slave<rtl_tb::Axi3PortView>>(view_[p],
                                                                      cfg));
        // Every port reads and writes the ONE shared store rather than the
        // model's own map, which stays empty and unused.
        bfm(p).byte_reader = [this](uint64_t addr) {
            return store_read_byte(addr);
        };
        bfm(p).byte_writer = [this](uint64_t addr, uint8_t value) {
            store_write_byte(addr, value);
        };
    }
    bring_up();
    check_geometry();
}

ClCoreHarness::~ClCoreHarness() { dut_.final(); }

// ===========================================================================
// The two-clock event loop
// ===========================================================================

// Both clock levels are constant between the multiples of their half periods,
// so only those ticks can change anything: the loop advances straight to the
// next one instead of evaluating a settled netlist nine times over. Tick 0 is
// the exception — the DUT is brought up with both clocks explicitly low,
// which is not the level the phase formula gives at 0, so tick 1 carries both
// rising edges and is an event by construction.
uint64_t ClCoreHarness::next_event_tick(uint64_t t) {
    if (t == 0) return 1;
    const uint64_t slow_half = kSlowPeriod / 2;
    const uint64_t fast_half = kFastPeriod / 2;
    const uint64_t next_slow = ((t / slow_half) + 1) * slow_half;
    const uint64_t next_fast = ((t / fast_half) + 1) * fast_half;
    return (next_slow < next_fast) ? next_slow : next_fast;
}

void ClCoreHarness::step_event(bool live) {
    tick_ = next_event_tick(tick_);
    const bool slow_new = (tick_ % kSlowPeriod) < (kSlowPeriod / 2);
    const bool fast_new = (tick_ % kFastPeriod) < (kFastPeriod / 2);
    const bool slow_rise = slow_new && !slow_q_;
    const bool fast_rise = fast_new && !fast_q_;

    // Pre-eval: each slave stages this cycle's drives into its view, then the
    // views land on the planes together.
    if (live && fast_rise) {
        pull_planes();
        for (uint32_t p = 0; p < kNumPorts; p++) bfm(p).drive();
        push_planes();
    }
    dut_.eval();

    if (live && slow_rise) sample_slow();
    if (live && fast_rise) {
        pull_planes();
        for (uint32_t p = 0; p < kNumPorts; p++) {
            bfm(p).observe();
            if (!bfm(p).error.empty()) {
                fail("AXI3 monitor (channel " + std::to_string(p) + "): " +
                     bfm(p).error);
            }
        }
    }

    dut_.clk = slow_new ? 1 : 0;
    dut_.axi_clk = fast_new ? 1 : 0;
    slow_q_ = slow_new;
    fast_q_ = fast_new;
    dut_.eval();

    if (live && fast_rise) {
        for (uint32_t p = 0; p < kNumPorts; p++) bfm(p).post_edge();
    }
    if (slow_rise) slow_cycles_++;
}

void ClCoreHarness::slow_cycle() {
    do {
        step_event(true);
    } while ((tick_ % kSlowPeriod) != 0);
}

void ClCoreHarness::sample_slow() {
    ocl_awready_s_ = dut_.ocl_awready != 0;
    ocl_wready_s_ = dut_.ocl_wready != 0;
    ocl_bvalid_s_ = dut_.ocl_bvalid != 0;
    ocl_arready_s_ = dut_.ocl_arready != 0;
    ocl_rvalid_s_ = dut_.ocl_rvalid != 0;
    ocl_rdata_s_ = dut_.ocl_rdata;
    ld_awready_s_ = dut_.ld_awready != 0;
    ld_wready_s_ = dut_.ld_wready != 0;
    ld_bvalid_s_ = dut_.ld_bvalid != 0;
    ld_bresp_s_ = dut_.ld_bresp;
    ld_arready_s_ = dut_.ld_arready != 0;
    ld_rvalid_s_ = dut_.ld_rvalid != 0;
    ld_rlast_s_ = dut_.ld_rlast != 0;
    ld_rresp_s_ = dut_.ld_rresp;
    for (uint32_t w = 0; w < kBeatWords; w++) ld_rdata_s_[w] = dut_.ld_rdata[w];
}

void ClCoreHarness::quiesce_host() {
    dut_.ocl_awvalid = 0;
    dut_.ocl_awaddr = 0;
    dut_.ocl_wvalid = 0;
    dut_.ocl_wdata = 0;
    dut_.ocl_wstrb = 0xF;
    dut_.ocl_bready = 0;
    dut_.ocl_arvalid = 0;
    dut_.ocl_araddr = 0;
    dut_.ocl_rready = 0;
    dut_.ld_awvalid = 0;
    dut_.ld_awaddr = 0;
    dut_.ld_awlen = 0;
    dut_.ld_awsize = 6;   // 64-byte beats
    dut_.ld_awburst = 1;  // INCR
    dut_.ld_awid = 0x2A;
    dut_.ld_wvalid = 0;
    for (uint32_t w = 0; w < kBeatWords; w++) dut_.ld_wdata[w] = 0;
    dut_.ld_wstrb = 0;
    dut_.ld_wlast = 0;
    dut_.ld_bready = 0;
    dut_.ld_arvalid = 0;
    dut_.ld_araddr = 0;
    dut_.ld_arlen = 0;
    dut_.ld_arsize = 6;
    dut_.ld_arburst = 1;
    dut_.ld_arid = 0;
    dut_.ld_rready = 0;
}

void ClCoreHarness::bring_up() {
    for (uint32_t p = 0; p < kNumPorts; p++) bfm(p).quiesce_inputs();
    quiesce_host();
    push_planes();
    // The AXI3 slave models need no initialization, so readiness stands high
    // for the life of the instance. A Verilated input defaults to 0, which
    // would refuse every launch this class drives.
    dut_.hbm_ready = 1;
    dut_.rst_n = 0;
    dut_.axi_rst_n = 0;
    dut_.clk = 0;
    dut_.axi_clk = 0;
    dut_.eval();
    // Both resets held across enough slow cycles for the slower domain's
    // longest reset chain, with the AXI domain covered by construction.
    while (tick_ < 8 * kSlowPeriod) step_event(false);
    dut_.rst_n = 1;
    dut_.axi_rst_n = 1;
    dut_.eval();
}

// The geometry-refusal guard, in its host-faithful form: read the identity
// and geometry registers the way software must and refuse a machine that is
// not the one this class mirrors. A kernel staging map built for another
// scratchpad or image size reaches above the DUT's top, where its narrow
// address fields ALIAS rather than fault.
void ClCoreHarness::check_geometry() {
    if (csr_read(kIdReg) != kIdentValue) {
        fail("the ID register does not read the F2 identity word");
        return;
    }
    const uint32_t geom0 = csr_read(kGeom0);
    const uint32_t sms = geom0 & 0xFFu;
    const uint32_t warps = (geom0 >> 8) & 0xFFu;
    const uint32_t channels = (geom0 >> 16) & 0xFFu;
    const uint32_t lanes = (geom0 >> 24) & 0xFFu;
    if (sms != kNumSms || warps != kNumWarps || channels != kNumChannels ||
        lanes != kLanes) {
        fail("GEOM0 describes a machine of another shape");
        return;
    }
    if (csr_read(kGeom1) != kImemWords) {
        fail("GEOM1 names another instruction-image size");
        return;
    }
    if (csr_read(kGeom2) != kSmemWords) {
        fail("GEOM2 names another scratchpad size");
    }
}

// ===========================================================================
// Plane <-> view copies
//
// The packed-plane bit order lives in `tb/mem_common/axi3_planes.h`, shared
// with the composed lifecycle smoke — one statement of it, so a geometry
// change cannot silently diverge two copies.
// ===========================================================================

void ClCoreHarness::pull_planes() {
    rtl_tb::pull_axi3_planes(dut_, view_, kAxiAddrW);
}

void ClCoreHarness::push_planes() {
    rtl_tb::push_axi3_planes(dut_, view_);
}

// ===========================================================================
// The host: blocking AXI-Lite / load-window operations
// ===========================================================================

uint32_t ClCoreHarness::csr_read(uint32_t addr) {
    dut_.ocl_arvalid = 1;
    dut_.ocl_araddr = addr & 0xFFFu;
    bool ar_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !ar_done; g++) {
        slow_cycle();
        ar_done = ocl_arready_s_;
    }
    dut_.ocl_arvalid = 0;
    if (!ar_done) {
        fail("the ocl AR channel never became ready");
        return 0;
    }
    dut_.ocl_rready = 1;
    uint32_t value = 0;
    bool r_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !r_done; g++) {
        slow_cycle();
        if (ocl_rvalid_s_) {
            value = ocl_rdata_s_;
            r_done = true;
        }
    }
    dut_.ocl_rready = 0;
    if (!r_done) fail("the ocl R channel never returned a read");
    return value;
}

void ClCoreHarness::csr_write(uint32_t addr, uint32_t data) {
    dut_.ocl_awvalid = 1;
    dut_.ocl_awaddr = addr & 0xFFFu;
    dut_.ocl_wvalid = 1;
    dut_.ocl_wdata = data;
    bool aw_done = false;
    bool w_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !(aw_done && w_done); g++) {
        slow_cycle();
        if (!aw_done && ocl_awready_s_) {
            aw_done = true;
            dut_.ocl_awvalid = 0;
        }
        if (!w_done && ocl_wready_s_) {
            w_done = true;
            dut_.ocl_wvalid = 0;
        }
    }
    dut_.ocl_awvalid = 0;
    dut_.ocl_wvalid = 0;
    if (!(aw_done && w_done)) {
        fail("the ocl write channels never became ready");
        return;
    }
    dut_.ocl_bready = 1;
    bool b_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !b_done; g++) {
        slow_cycle();
        b_done = ocl_bvalid_s_;
    }
    dut_.ocl_bready = 0;
    if (!b_done) fail("the ocl B channel never answered a write");
}

// One load-window write burst. Words are packed 16 to a beat, with the
// trailing partial beat's unused words left un-strobed — `load_bridge`
// silently skips a partially-strobed word, which is exactly how a host lands
// an image whose tail does not fill a beat. Returns the BRESP code.
uint32_t ClCoreHarness::load_burst(uint32_t window_addr,
                                   const std::vector<uint32_t>& words) {
    const uint32_t beats =
        static_cast<uint32_t>((words.size() + kBeatWords - 1) / kBeatWords);
    if (beats == 0 || beats > kMaxBurstBeats) {
        throw std::runtime_error("load burst is not 1..256 beats");
    }
    dut_.ld_awvalid = 1;
    dut_.ld_awaddr = window_addr;
    dut_.ld_awlen = static_cast<uint8_t>(beats - 1);
    bool aw_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !aw_done; g++) {
        slow_cycle();
        aw_done = ld_awready_s_;
    }
    dut_.ld_awvalid = 0;
    if (!aw_done) {
        fail("the load window's AW channel never became ready");
        return 0;
    }

    for (uint32_t b = 0; b < beats; b++) {
        uint64_t strb = 0;
        for (uint32_t w = 0; w < kBeatWords; w++) {
            const std::size_t i = static_cast<std::size_t>(b) * kBeatWords + w;
            dut_.ld_wdata[w] = (i < words.size()) ? words[i] : 0;
            if (i < words.size()) strb |= 0xFull << (w * 4);
        }
        dut_.ld_wstrb = strb;
        dut_.ld_wlast = (b == beats - 1) ? 1 : 0;
        dut_.ld_wvalid = 1;
        bool w_done = false;
        for (int g = 0; g < kHandshakeSlowCycles && !w_done; g++) {
            slow_cycle();
            w_done = ld_wready_s_;
        }
        if (!w_done) {
            dut_.ld_wvalid = 0;
            dut_.ld_wlast = 0;
            fail("the load window's W channel never took a beat");
            return 0;
        }
    }
    dut_.ld_wvalid = 0;
    dut_.ld_wlast = 0;
    dut_.ld_wstrb = 0;

    dut_.ld_bready = 1;
    uint32_t resp = 0;
    bool b_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !b_done; g++) {
        slow_cycle();
        if (ld_bvalid_s_) {
            resp = ld_bresp_s_;
            b_done = true;
        }
    }
    dut_.ld_bready = 0;
    if (!b_done) fail("the load window's B channel never answered a burst");
    return resp;
}

// ===========================================================================
// Sequencing
// ===========================================================================

void ClCoreHarness::ensure_idle() {
    const uint32_t blocking =
        kStBusy | kStDone | kStPanic | kStRstPend | kStRstTimeout | kStCfgErr |
        kStLoadErr;
    uint32_t st = csr_read(kStatus);
    if ((st & blocking) == 0u) return;

    // §6.6's sequence: quiesce (every bridge idle) → soc reset → TMEM sweep.
    // The instruction and §2.3.3 images survive it in full (block RAM and
    // the reset-less descriptor MLAB alike), so a caller reloads only what
    // changed.
    csr_write(kCtrl, kCtrlReset);
    for (int g = 0; g < kResetPolls; g++) {
        st = csr_read(kStatus);
        if ((st & (kStRstPend | kStBusy | kStDone | kStPanic)) == 0u) {
            // AXI_ERR is deliberately NOT in the completion mask: it is a live
            // OR of the bridges' sticky flags, and the bridges are not reset
            // (they are idle, which is what the quiesce waited for), so it
            // would never clear. `check_sticky()` is what surfaces it.
            check_sticky();
            return;
        }
        if (!invariant_error_.empty()) return;
    }
    fail("the CTRL.RESET sequence never completed");
}

void ClCoreHarness::check_sticky() {
    const uint32_t st = csr_read(kStatus);
    if ((st & kStCfgErr) != 0u) {
        fail("STATUS.CFG_ERR: a config write or START was refused (not IDLE)");
    }
    if ((st & kStLoadErr) != 0u) {
        fail("STATUS.LOAD_ERR: an image load word was dropped");
    }
    if ((st & kStRstTimeout) != 0u) {
        fail("STATUS.RESET_TIMEOUT: the quiesce never completed");
    }
    if ((st & kStAxiErr) != 0u) {
        fail("STATUS.AXI_ERR: a bridge latched an AXI response error");
    }
}

// ===========================================================================
// Load faces
// ===========================================================================

void ClCoreHarness::load_program(const gpu_sim::ProgramImage& image) {
    std::vector<uint32_t> words(kImemWords, kNopWord);
    uint32_t extent = 0;   // words, one past the program's last image word
    for (const gpu_sim::ProgramSegment& seg : image.segments) {
        if (seg.data.empty()) continue;
        const uint32_t base = static_cast<uint32_t>(seg.vaddr);
        if (base >= kImemBytes) {
            // Above the image top: the host's data-window role. On the
            // deployment target these bytes travel the shell's own DMA path
            // into HBM; locally that is the shared store.
            store_->write(base, seg.data.data(), seg.data.size());
            continue;
        }
        if ((base & 3u) != 0u) {
            throw std::runtime_error("instruction segment is not word aligned");
        }
        if (base + seg.data.size() > kImemBytes) {
            throw std::runtime_error("instruction segment overflows the image");
        }
        for (std::size_t off = 0; off + 4 <= seg.data.size(); off += 4) {
            const uint32_t word =
                static_cast<uint32_t>(seg.data[off]) |
                (static_cast<uint32_t>(seg.data[off + 1]) << 8) |
                (static_cast<uint32_t>(seg.data[off + 2]) << 16) |
                (static_cast<uint32_t>(seg.data[off + 3]) << 24);
            words[(base + static_cast<uint32_t>(off)) >> 2] = word;
        }
        const uint32_t end_word = static_cast<uint32_t>(
            (base + seg.data.size() + 3u) >> 2);
        if (end_word > extent) extent = end_word;
    }
    extent = (extent + kBeatWords - 1u) / kBeatWords * kBeatWords;

    // The image the machine already holds is not reloaded, and the machine
    // stays where it is — DONE included, which is what lets the next launch
    // take the relaunch path (header).
    if (program_loaded_ && words == image_) return;

    // Image writes are legal only from IDLE.
    ensure_idle();
    const uint32_t top = !program_loaded_ ? kImemWords
                         : (extent > image_extent_words_) ? extent
                                                          : image_extent_words_;
    const uint32_t burst_words = kMaxBurstBeats * kBeatWords;
    for (uint32_t first = 0; first < top; first += burst_words) {
        const uint32_t last = (first + burst_words < top) ? first + burst_words : top;
        const std::vector<uint32_t> chunk(words.begin() + first, words.begin() + last);
        if (load_burst(first * 4u, chunk) != 0u) {
            fail("the instruction-image load burst was answered with an error");
            return;
        }
    }
    check_sticky();
    image_ = std::move(words);
    image_extent_words_ = extent;
    program_loaded_ = true;
    image_loads_++;
}

void ClCoreHarness::load_lookup_table(const std::string& path) {
    ensure_idle();
    const gpu_sim::LookupTable table = gpu_sim::load_lookup_table_image(path);
    std::vector<uint32_t> words(kSfuImageWords, 0);
    for (uint32_t w = 0; w < kSfuImageWords; w++) {
        if (w >= gpu_sim::sfu::kTableWords) {
            words[w] = table.descriptor(w - gpu_sim::sfu::kTableWords);
        } else if (w < table.num_entries()) {
            words[w] = table.data()[w];
        }
    }
    if (load_burst(kSfuWindow, words) != 0u) {
        fail("the SFU-image load burst was answered with an error");
        return;
    }
    check_sticky();
}

void ClCoreHarness::write_mem(uint32_t base_addr, const uint8_t* data,
                              std::size_t len) {
    store_->write(base_addr, data, len);
}

// ===========================================================================
// The HBM data window
//
// The host's own path to external memory: dma_pcis bursts above the window
// bit, chopped by `host_data_bridge` into AXI3 sub-bursts on the port it
// shares with SM 0 channel 0. Byte granularity comes from WSTRB on the head
// and tail beats; the middle of a transfer is fully strobed.
// ===========================================================================

uint32_t ClCoreHarness::window_write_burst(uint64_t addr, const uint8_t* data,
                                           const uint8_t* mask,
                                           uint32_t beats) {
    dut_.ld_awvalid = 1;
    dut_.ld_awaddr = (1ull << kWindowBit) | addr;
    dut_.ld_awlen = static_cast<uint8_t>(beats - 1);
    bool aw_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !aw_done; g++) {
        slow_cycle();
        aw_done = ld_awready_s_;
    }
    dut_.ld_awvalid = 0;
    dut_.ld_awaddr = 0;
    if (!aw_done) {
        fail("the data window's AW channel never became ready");
        return 0;
    }

    for (uint32_t b = 0; b < beats; b++) {
        const uint8_t* beat = data + static_cast<std::size_t>(b) * kWindowBeatBytes;
        const uint8_t* mbeat = mask + static_cast<std::size_t>(b) * kWindowBeatBytes;
        uint64_t strb = 0;
        for (uint32_t w = 0; w < kBeatWords; w++) {
            uint32_t word = 0;
            for (uint32_t byte = 0; byte < 4; byte++) {
                const uint32_t i = w * 4 + byte;
                word |= static_cast<uint32_t>(beat[i]) << (8u * byte);
                if (mbeat[i] != 0) strb |= 1ull << i;
            }
            dut_.ld_wdata[w] = word;
        }
        dut_.ld_wstrb = strb;
        dut_.ld_wlast = (b == beats - 1) ? 1 : 0;
        dut_.ld_wvalid = 1;
        bool w_done = false;
        for (int g = 0; g < kHandshakeSlowCycles && !w_done; g++) {
            slow_cycle();
            w_done = ld_wready_s_;
        }
        if (!w_done) {
            dut_.ld_wvalid = 0;
            dut_.ld_wlast = 0;
            fail("the data window's W channel never took a beat");
            return 0;
        }
    }
    dut_.ld_wvalid = 0;
    dut_.ld_wlast = 0;
    dut_.ld_wstrb = 0;

    dut_.ld_bready = 1;
    uint32_t resp = 0;
    bool b_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !b_done; g++) {
        slow_cycle();
        if (ld_bvalid_s_) {
            resp = ld_bresp_s_;
            b_done = true;
        }
    }
    dut_.ld_bready = 0;
    if (!b_done) fail("the data window's B channel never answered a burst");
    return resp;
}

uint32_t ClCoreHarness::window_read_burst(uint64_t addr, uint8_t* out,
                                          uint32_t beats) {
    dut_.ld_arvalid = 1;
    dut_.ld_araddr = (1ull << kWindowBit) | addr;
    dut_.ld_arlen = static_cast<uint8_t>(beats - 1);
    bool ar_done = false;
    for (int g = 0; g < kHandshakeSlowCycles && !ar_done; g++) {
        slow_cycle();
        ar_done = ld_arready_s_;
    }
    dut_.ld_arvalid = 0;
    dut_.ld_araddr = 0;
    if (!ar_done) {
        fail("the data window's AR channel never became ready");
        return 0;
    }

    dut_.ld_rready = 1;
    uint32_t resp = 0;
    uint32_t taken = 0;
    for (int g = 0; g < kHandshakeSlowCycles && taken < beats; g++) {
        slow_cycle();
        if (!ld_rvalid_s_) continue;
        for (uint32_t w = 0; w < kBeatWords; w++) {
            const uint32_t word = ld_rdata_s_[w];
            for (uint32_t byte = 0; byte < 4; byte++) {
                out[static_cast<std::size_t>(taken) * kWindowBeatBytes +
                    w * 4 + byte] = static_cast<uint8_t>(word >> (8u * byte));
            }
        }
        if (ld_rresp_s_ > resp) resp = ld_rresp_s_;
        const bool last = ld_rlast_s_;
        taken++;
        if (last && taken != beats) {
            fail("the data window returned RLAST on the wrong beat");
        }
    }
    dut_.ld_rready = 0;
    if (taken != beats) fail("the data window's R channel never finished a burst");
    return resp;
}

void ClCoreHarness::window_write(uint32_t addr, const uint8_t* data,
                                 uint32_t len) {
    if (len == 0) return;
    const uint64_t lo = static_cast<uint64_t>(addr);
    const uint64_t hi = lo + len;
    const uint64_t base = lo & ~static_cast<uint64_t>(kWindowBeatBytes - 1);
    const uint64_t top =
        (hi + kWindowBeatBytes - 1) & ~static_cast<uint64_t>(kWindowBeatBytes - 1);
    const uint64_t total = (top - base) / kWindowBeatBytes;

    for (uint64_t first = 0; first < total; first += kMaxBurstBeats) {
        const uint64_t left = total - first;
        const uint32_t beats = static_cast<uint32_t>(
            (left < kMaxBurstBeats) ? left : kMaxBurstBeats);
        std::vector<uint8_t> buf(static_cast<std::size_t>(beats) * kWindowBeatBytes, 0);
        std::vector<uint8_t> mask(buf.size(), 0);
        const uint64_t burst_base = base + first * kWindowBeatBytes;
        for (std::size_t i = 0; i < buf.size(); i++) {
            const uint64_t a = burst_base + i;
            if (a < lo || a >= hi) continue;
            buf[i] = data[a - lo];
            mask[i] = 1;
        }
        if (window_write_burst(burst_base, buf.data(), mask.data(), beats) != 0u) {
            fail("the HBM data window answered a write with an error");
            return;
        }
    }
}

std::vector<uint8_t> ClCoreHarness::window_read(uint32_t addr, uint32_t len) {
    std::vector<uint8_t> out(len);
    if (len == 0) return out;
    const uint64_t lo = static_cast<uint64_t>(addr);
    const uint64_t hi = lo + len;
    const uint64_t base = lo & ~static_cast<uint64_t>(kWindowBeatBytes - 1);
    const uint64_t top =
        (hi + kWindowBeatBytes - 1) & ~static_cast<uint64_t>(kWindowBeatBytes - 1);
    const uint64_t total = (top - base) / kWindowBeatBytes;

    for (uint64_t first = 0; first < total; first += kMaxBurstBeats) {
        const uint64_t left = total - first;
        const uint32_t beats = static_cast<uint32_t>(
            (left < kMaxBurstBeats) ? left : kMaxBurstBeats);
        std::vector<uint8_t> buf(static_cast<std::size_t>(beats) * kWindowBeatBytes, 0);
        const uint64_t burst_base = base + first * kWindowBeatBytes;
        if (window_read_burst(burst_base, buf.data(), beats) != 0u) {
            fail("the HBM data window answered a read with an error");
            return out;
        }
        for (std::size_t i = 0; i < buf.size(); i++) {
            const uint64_t a = burst_base + i;
            if (a < lo || a >= hi) continue;
            out[static_cast<std::size_t>(a - lo)] = buf[i];
        }
    }
    return out;
}

uint32_t ClCoreHarness::window_read_word(uint32_t addr) {
    const std::vector<uint8_t> bytes = window_read(addr, 4);
    return static_cast<uint32_t>(bytes[0]) |
           (static_cast<uint32_t>(bytes[1]) << 8) |
           (static_cast<uint32_t>(bytes[2]) << 16) |
           (static_cast<uint32_t>(bytes[3]) << 24);
}

void ClCoreHarness::preload_args(const std::array<uint32_t, kNumArgs>& args) {
    args_ = args;
}

// ===========================================================================
// Launch and run
// ===========================================================================

void ClCoreHarness::launch(uint32_t start_pc, uint32_t num_warps) {
    if (!program_loaded_) throw std::runtime_error("launch before load_program");
    if (num_warps == 0 || num_warps > kNumWarps) {
        throw std::runtime_error("launch warp count is not 1..NUM_WARPS");
    }
    // §6.1.1's relaunch: START from a DONE that carries no panic and no
    // sticky error. Any other state goes through the reset sequence first.
    const uint32_t not_clean = kStBusy | kStPanic | kStRstPend | kStRstTimeout |
                               kStCfgErr | kStLoadErr;
    const uint32_t st = csr_read(kStatus);
    const bool relaunch = ((st & kStDone) != 0u) && ((st & not_clean) == 0u);
    if (!relaunch) ensure_idle();

    csr_write(kNumWarpsReg, num_warps);
    csr_write(kStartPc, start_pc);
    for (uint32_t a = 0; a < kNumArgs; a++) {
        csr_write(kArg0 + 4u * a, args_[a]);
    }
    // Every write above is a launch-register write, legal from IDLE and DONE;
    // a sticky CFG_ERR here means the machine was in neither.
    check_sticky();

    panic_ = ClPanicRecord{};
    csr_write(kCtrl, kCtrlStart);
    launch_cycle_ = slow_cycles_;
    launches_++;
    if (!relaunch) return;
    relaunches_++;
    // From DONE, a STATUS read that raced the START could still report the
    // PREVIOUS launch's completion, so `run()` may trust DONE only once it
    // has been seen to fall. Waiting for that here also proves the START was
    // taken: a refused one leaves DONE standing beside a sticky CFG_ERR.
    for (int g = 0; g < kResetPolls; g++) {
        if ((csr_read(kStatus) & kStDone) == 0u) return;
        if (!invariant_error_.empty()) return;
    }
    fail("a START from DONE was never taken");
}

ClRunStatus ClCoreHarness::run(uint64_t max_slow_cycles) {
    const uint64_t deadline = launch_cycle_ + max_slow_cycles;
    while (slow_cycles_ < deadline) {
        const uint32_t st = csr_read(kStatus);
        if (!invariant_error_.empty()) return ClRunStatus::Timeout;
        if ((st & kStPanic) != 0u) {
            capture_panic();
            return ClRunStatus::Panicked;
        }
        if ((st & kStDone) != 0u) {
            check_sticky();
            return ClRunStatus::Completed;
        }
    }
    return ClRunStatus::Timeout;
}

void ClCoreHarness::capture_panic() {
    panic_.valid = true;
    panic_.sm = csr_read(kPanicSm);
    panic_.warp = csr_read(kPanicWarp);
    panic_.cause = csr_read(kPanicCause);
    panic_.pc = csr_read(kPanicPc);
    panic_.has_pc = panic_.pc != 0u;
}

// ===========================================================================
// Observation
// ===========================================================================

uint64_t ClCoreHarness::kernel_cycles() {
    const uint64_t lo = csr_read(kCycleLo);
    const uint64_t hi = csr_read(kCycleHi);
    return (hi << 32) | lo;
}

std::vector<uint8_t> ClCoreHarness::read_mem(uint32_t addr, uint32_t len) const {
    std::vector<uint8_t> out(len);
    if (len != 0) store_->read(addr, out.data(), len);
    return out;
}

uint32_t ClCoreHarness::read_mem_word(uint32_t addr) const {
    return store_->read_word(addr);
}

uint8_t ClCoreHarness::store_read_byte(uint64_t addr) {
    if (addr > 0xFFFFFFFFull) {
        fail("an AXI read address left the 32-bit SM address space");
        return 0;
    }
    uint8_t byte = 0;
    store_->read(static_cast<uint32_t>(addr), &byte, 1);
    return byte;
}

void ClCoreHarness::store_write_byte(uint64_t addr, uint8_t value) {
    if (addr > 0xFFFFFFFFull) {
        fail("an AXI write address left the 32-bit SM address space");
        return;
    }
    store_->write_byte(static_cast<uint32_t>(addr), value);
}

void ClCoreHarness::fail(const std::string& why) {
    if (invariant_error_.empty()) {
        invariant_error_ = "cycle " + std::to_string(slow_cycles_) + ": " + why;
    }
}

}  // namespace rtl_harness
