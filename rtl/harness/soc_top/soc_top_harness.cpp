#include "soc_top_harness.h"

#include "gpu_sim/sfu_descriptor.h"

#include <fstream>
#include <iterator>
#include <stdexcept>

namespace rtl_harness {
namespace {

// ADDI x0, x0, 0 — the canonical NOP the image is pre-filled with, as for
// SmTopHarness (an unwritten 0x00000000 is an INVALID encoding, §2.1).
constexpr uint32_t kNopWord = 0x00000013u;

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>());
}

}  // namespace

static_assert(SocTopHarness::kImemBytes == GPU_INSTR_MEM_BYTES,
              "the harness image size must match the build's instruction memory");
static_assert(SocTopHarness::kSfuImageWords == gpu_sim::sfu::kImageWords,
              "the harness SFU image size must match the sim's");
// The BFM pair, the view array's ctor uses, and bfm()'s 2:1 select are all
// written for exactly two SMs (the CMake verilate() pins -GNUM_SMS=2 on the
// RTL end); a wider machine must grow all three together.
static_assert(SocTopHarness::kNumSms == 2,
              "SocTopHarness's BFM pair is written for exactly two SMs");

SocTopHarness::SocTopHarness(int fixed_mem_latency_cycles,
                             BackingStore* external_store)
    : bfm0_(view_[0], rtl_tb::FixedLatencyMode{fixed_mem_latency_cycles}),
      bfm1_(view_[1], rtl_tb::FixedLatencyMode{fixed_mem_latency_cycles}),
      store_(external_store != nullptr ? external_store : &own_store_) {
    finish_construction();
}

#if defined(GPU_SIM_USE_DRAMSIM3)
namespace {
// Each SM's channel gets its own DRAMSim3 stats directory — the two memory
// systems are independent, and one shared output_dir would interleave their
// stats files.
rtl_tb::RuntimeMode per_sm_mode(const rtl_tb::RuntimeMode& mode, uint32_t sm) {
    rtl_tb::RuntimeMode out = mode;
    if (!out.dram.config_path.empty() && !out.dram.output_dir.empty()) {
        out.dram.output_dir += "-sm" + std::to_string(sm);
    }
    return out;
}
}  // namespace

SocTopHarness::SocTopHarness(const rtl_tb::RuntimeMode& memory_model,
                             BackingStore* external_store)
    : bfm0_(view_[0], per_sm_mode(memory_model, 0)),
      bfm1_(view_[1], per_sm_mode(memory_model, 1)),
      store_(external_store != nullptr ? external_store : &own_store_) {
    finish_construction();
}
#endif

void SocTopHarness::finish_construction() {
    for (uint32_t s = 0; s < kNumSms; s++) {
        if (!bfm(s).error.empty()) throw std::runtime_error(bfm(s).error);
        // Every returned beat comes out of the ONE shared memory image (the
        // SmTopHarness rationale: this master writes what it later reads;
        // here additionally another SM's write-through must be readable, at
        // launch-boundary granularity).
        bfm(s).word_source = [this](uint32_t addr, int beat, int word) {
            return store_->read_word(addr +
                                     static_cast<uint32_t>(beat) * rtl_tb::kBeatBytes +
                                     static_cast<uint32_t>(word) * 4u);
        };
    }
    bring_up();
}

SocTopHarness::~SocTopHarness() { dut_.final(); }

void SocTopHarness::idle_inputs() {
    dut_.lch_valid = 0;
    dut_.lch_pc = 0;
    dut_.lch_warps = 0;
    dut_.im_we = 0;
    dut_.im_waddr = 0;
    dut_.im_wdata = 0;
    dut_.pl_we = 0;
    dut_.pl_warp = 0;
    dut_.pl_reg = 0;
    dut_.pl_data = 0;
    dut_.tl_wen = 0;
    dut_.tl_addr = 0;
    dut_.tl_data = 0;
    dut_.zero_start = 0;
    dut_.panic_issue_inhibit = 0;
    dut_.fl_flush = 0;
}

// Plane -> view: the per-SM slices of the packed master-output planes.
void SocTopHarness::pull_port_outputs() {
    for (uint32_t s = 0; s < kNumSms; s++) {
        AvlPortView& v = view_[s];
        v.avl_read = static_cast<uint8_t>((dut_.avl_read >> s) & 1u);
        v.avl_write = static_cast<uint8_t>((dut_.avl_write >> s) & 1u);
        v.avl_address = static_cast<uint32_t>(dut_.avl_address >> (32u * s));
        v.avl_burstcount =
            static_cast<uint32_t>(dut_.avl_burstcount >> (kBurstW * s)) &
            ((1u << kBurstW) - 1u);
        v.avl_byteenable = static_cast<uint32_t>(dut_.avl_byteenable >> (32u * s));
        for (int w = 0; w < rtl_tb::kAvlWords; w++) {
            v.avl_writedata[w] =
                dut_.avl_writedata[s * static_cast<uint32_t>(rtl_tb::kAvlWords) +
                                   static_cast<uint32_t>(w)];
        }
    }
}

// View -> plane: the slave-driven inputs the BFMs staged this cycle.
void SocTopHarness::push_port_inputs() {
    uint32_t waitreq = 0;
    uint32_t rdvalid = 0;
    for (uint32_t s = 0; s < kNumSms; s++) {
        const AvlPortView& v = view_[s];
        waitreq |= static_cast<uint32_t>(v.avl_waitrequest & 1u) << s;
        rdvalid |= static_cast<uint32_t>(v.avl_readdatavalid & 1u) << s;
        for (int w = 0; w < rtl_tb::kAvlWords; w++) {
            dut_.avl_readdata[s * static_cast<uint32_t>(rtl_tb::kAvlWords) +
                              static_cast<uint32_t>(w)] = v.avl_readdata[w];
        }
    }
    dut_.avl_waitrequest = waitreq;
    dut_.avl_readdatavalid = rdvalid;
}

void SocTopHarness::bring_up() {
    idle_inputs();
    for (uint32_t s = 0; s < kNumSms; s++) bfm(s).quiesce_inputs();
    push_port_inputs();
    dut_.clk = 0;
    dut_.rst_n = 0;
    dut_.eval();
    for (int i = 0; i < 4; i++) step();
    dut_.rst_n = 1;
    dut_.eval();
    for (int i = 0; i < 2; i++) step();
    tmem_zero_sweep();
}

// §6.6's TMEM zero sweep, broadcast: one pulse starts every SM's sweep, and
// completion is ALL busy bits clear. It runs at bring-up because §6.6
// attaches the sweep to CTRL.RESET, not CTRL.START — and though block RAM
// powers up zero anyway, running it exercises every SM's port, proves each
// sweep terminates, and keeps the harness from silently depending on
// power-up state for a property the spec assigns to reset (the SmTopHarness
// rationale, per instance).
void SocTopHarness::tmem_zero_sweep() {
    dut_.zero_start = 1;
    step();
    dut_.zero_start = 0;
    for (uint64_t i = 0; i < 4096; i++) {
        if (dut_.tmem_zero_busy_q == 0) return;
        step();
    }
    throw std::runtime_error("the TMEM zero sweep never completed");
}

// ===========================================================================
// Load faces (broadcast: one drive lands in every SM)
// ===========================================================================

void SocTopHarness::write_image_word(uint32_t word_index, uint32_t value) {
    dut_.im_we = 1;
    dut_.im_waddr = word_index;
    dut_.im_wdata = value;
    step();
    dut_.im_we = 0;
    dut_.im_waddr = 0;
    dut_.im_wdata = 0;
}

void SocTopHarness::load_program(const gpu_sim::ProgramImage& image) {
    if (launched_) throw std::runtime_error("load_program after launch");
    for (uint32_t w = 0; w < kImemWords; w++) write_image_word(w, kNopWord);

    for (const gpu_sim::ProgramSegment& seg : image.segments) {
        if (seg.data.empty()) continue;
        const uint32_t base = static_cast<uint32_t>(seg.vaddr);
        if (base < kImemBytes) {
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
                write_image_word((base + static_cast<uint32_t>(off)) >> 2, word);
            }
        } else {
            store_->write(base, seg.data.data(), seg.data.size());
        }
    }
    program_loaded_ = true;
}

void SocTopHarness::load_lookup_table(const std::string& path) {
    if (launched_) throw std::runtime_error("load_lookup_table after launch");
    const gpu_sim::LookupTable table = gpu_sim::load_lookup_table_image(path);
    for (uint32_t w = 0; w < kSfuImageWords; w++) {
        uint32_t value = 0;
        if (w >= gpu_sim::sfu::kTableWords) {
            value = table.descriptor(w - gpu_sim::sfu::kTableWords);
        } else if (w < table.num_entries()) {
            value = table.data()[w];
        }
        dut_.tl_wen = 1;
        dut_.tl_addr = w;
        dut_.tl_data = value;
        step();
    }
    dut_.tl_wen = 0;
    dut_.tl_addr = 0;
    dut_.tl_data = 0;
}

void SocTopHarness::load_data(const std::string& path, uint32_t base_addr) {
    const std::vector<uint8_t> bytes = read_file(path);
    store_->write(base_addr, bytes.data(), bytes.size());
}

void SocTopHarness::load_data(uint32_t base_addr, const uint8_t* data,
                              std::size_t len) {
    store_->write(base_addr, data, len);
}

void SocTopHarness::preload_args(uint32_t warp_mask,
                                 const std::array<uint32_t, kNumArgs>& args) {
    if (launched_) throw std::runtime_error("preload_args after launch");
    for (uint32_t w = 0; w < kNumWarps; w++) {
        if (((warp_mask >> w) & 1u) == 0u) continue;
        for (uint32_t a = 0; a < kNumArgs; a++) {
            // §6.3: ARG0..ARG5 -> x1..x6. `pl_reg == 0` is an input-contract
            // violation, which the +1 makes structurally impossible.
            dut_.pl_we = 1;
            dut_.pl_warp = w;
            dut_.pl_reg = a + 1;
            dut_.pl_data = args[a];
            step();
        }
    }
    dut_.pl_we = 0;
    dut_.pl_warp = 0;
    dut_.pl_reg = 0;
    dut_.pl_data = 0;
}

// ===========================================================================
// Launch and run
// ===========================================================================

void SocTopHarness::launch(uint32_t start_pc, uint32_t warp_mask) {
    if (launched_) {
        throw std::runtime_error(
            "one kernel launch per instance: block RAM survives rst_n, so a "
            "relaunch would inherit the previous kernel's registers and images");
    }
    if (!program_loaded_) throw std::runtime_error("launch before load_program");
    launched_ = true;
    // The settle window carries no credit across the launch: the machine has
    // been quiescent for the whole load sequence, and the pulse's effect is
    // not visible until its own edge.
    settled_cycles_ = 0;
    dut_.lch_valid = (1u << kNumSms) - 1u;  // every SM, one shared PC/mask
    dut_.lch_pc = start_pc;
    dut_.lch_warps = warp_mask;
    step();
    dut_.lch_valid = 0;
    dut_.lch_pc = 0;
    dut_.lch_warps = 0;
}

void SocTopHarness::step() {
    // Pre-eval: each slave stages this cycle's drives into its view, then the
    // views land on the planes together.
    for (uint32_t s = 0; s < kNumSms; s++) bfm(s).drive();
    push_port_inputs();
    dut_.eval();
    pull_port_outputs();

    observe_pre_edge();
    check_invariants();

    // Post-eval, pre-edge: each port's command monitor and acceptance record.
    for (uint32_t s = 0; s < kNumSms; s++) {
        bfm(s).observe();
        if (!bfm(s).error.empty()) {
            fail("Avalon monitor (SM " + std::to_string(s) + "): " + bfm(s).error);
        }
        apply_accepted_beats(s);
    }

    dut_.clk = 1;
    dut_.eval();
    for (uint32_t s = 0; s < kNumSms; s++) bfm(s).post_edge();
    dut_.clk = 0;
    dut_.eval();
    // Keep the views current at rest: on the sm_top path the BFM reads the
    // LIVE DUT, so a slave model that ever consults a master output in
    // drive() must not see last cycle's copy here.
    pull_port_outputs();
    cycle_++;
}

void SocTopHarness::observe_pre_edge() {
    for (uint32_t s = 0; s < kNumSms; s++) {
        if (view_[s].avl_read) avalon_reads_[s]++;
        if (view_[s].avl_write) avalon_writes_[s]++;
    }
    settled_cycles_ = machine_quiet() ? settled_cycles_ + 1 : 0;
    if (dut_.gbar_ready_q != 0) gbar_ready_cycles_++;

    if (!panic_.valid) {
        // §4.8.1's two report faces, per SM; the first fault on ANY SM
        // latches with its SM index (the multi-SM panic policy: one fault
        // halts the whole launch).
        for (uint32_t s = 0; s < kNumSms; s++) {
            if ((dut_.pf_valid_q >> s) & 1u) {
                panic_.valid = true;
                panic_.sm = s;
                panic_.face = SocPanicFace::Issue;
                panic_.warp =
                    static_cast<uint32_t>(dut_.pf_warp_q >> (kWarpW * s)) &
                    ((1u << kWarpW) - 1u);
                panic_.cause =
                    static_cast<uint32_t>(dut_.pf_cause_q >> (4u * s)) & 0xFu;
                panic_.has_pc = false;
                return;
            }
            if ((dut_.pn_valid >> s) & 1u) {
                panic_.valid = true;
                panic_.sm = s;
                panic_.face = SocPanicFace::Divergence;
                panic_.warp =
                    static_cast<uint32_t>(dut_.pn_warp >> (kWarpW * s)) &
                    ((1u << kWarpW) - 1u);
                panic_.cause =
                    static_cast<uint32_t>(dut_.pn_cause >> (4u * s)) & 0xFu;
                panic_.has_pc = true;
                panic_.pc = static_cast<uint32_t>(dut_.pn_pc >> (32u * s));
                return;
            }
        }
    }
}

// The SmTopHarness standing composition invariants, per SM; every message
// names the SM (the backend prints one RTL_INVARIANT line and exits, so the
// SM index must ride in the text).
void SocTopHarness::check_invariants() {
    if (!invariant_error_.empty()) return;

    for (uint32_t s = 0; s < kNumSms; s++) {
        const std::string sm = "SM " + std::to_string(s) + ": ";
        const bool rdr_alu = ((dut_.rdr_alu_valid >> s) & 1u) != 0;
        const bool rdr_walk = ((dut_.rdr_walk_valid >> s) & 1u) != 0;
        const bool rdr = ((dut_.rdr_valid >> s) & 1u) != 0;
        if (rdr_alu && rdr_walk) {
            fail(sm + "both redirect claimants asserted on one cycle");
        }
        if (rdr != (rdr_alu || rdr_walk)) {
            fail(sm + "the merged redirect valid disagrees with its claimants");
        }

        const uint32_t fx_take =
            (static_cast<uint32_t>(dut_.fx_take) >> (kNumFixed * s)) &
            ((1u << kNumFixed) - 1u);
        const int grants = static_cast<int>((dut_.gwb_accept >> s) & 1u) +
                           static_cast<int>((dut_.swb_take >> s) & 1u) +
                           __builtin_popcount(fx_take) +
                           static_cast<int>((dut_.dv_take >> s) & 1u);
        if (grants > 1) {
            fail(sm + "the writeback port granted more than one client");
        }
        if (((dut_.gwb_valid_q >> s) & 1u) != 0 &&
            ((dut_.gwb_accept >> s) & 1u) == 0) {
            fail(sm + "the gather file presented and did not win tier 1");
        }

        const uint32_t pop =
            (static_cast<uint32_t>(dut_.hd_pop) >> (kNumWarps * s)) &
            ((1u << kNumWarps) - 1u);
        const uint32_t active =
            (static_cast<uint32_t>(dut_.active_q) >> (kNumWarps * s)) &
            ((1u << kNumWarps) - 1u);
        if ((pop & (pop - 1u)) != 0u) {
            fail(sm + "more than one warp popped its buffer in one cycle");
        }
        if ((pop & ~active) != 0u) fail(sm + "an INACTIVE warp issued");
        if (((dut_.wb_stall_q >> s) & 1u) != 0 && pop != 0u) {
            fail(sm + "a warp issued on a frozen cycle");
        }
    }
}

// Accepted write beats land in the ONE shared store, per port, under byte
// enables — the SmTopHarness beat model with a per-port burst-beat counter.
void SocTopHarness::apply_accepted_beats(uint32_t sm) {
    for (const rtl_tb::AcceptedBeat& beat : bfm(sm).accepted) {
        if (beat.is_read) continue;
        const uint32_t base = beat.addr + write_beat_[sm] * rtl_tb::kBeatBytes;
        for (uint32_t b = 0; b < rtl_tb::kBeatBytes; b++) {
            if (((beat.byteenable >> b) & 1u) == 0u) continue;
            const uint32_t word = beat.wdata[b / 4];
            store_->write_byte(base + b,
                               static_cast<uint8_t>(word >> (8u * (b % 4u))));
        }
        write_beat_[sm] =
            (write_beat_[sm] + 1u) % static_cast<uint32_t>(rtl_tb::kBeats);
    }
    bfm(sm).accepted.clear();
}

// §6.5's multi-SM termination: EVERY SM's drain terms and pipeline faces
// quiet, and EVERY port idle — the all-SMs-DONE join as one predicate. Any
// SM's activity restarts the shared settle window, which is why the
// single-SM kSettleCycles bound still covers N SMs: the window measures the
// slowest straggler's tail, not a sum. `fx_valid` here is each SM's fixed
// units' SELECTED face (§4.7): a live skid entry exists only on frozen
// cycles, so on any cycle the machine could be quiescent an empty face means
// both ranks are empty (the SmTopHarness rationale, per plane). Each SM's
// `mem_transport_idle` plane joins its `lsu_idle` plane for the same reason it
// does in the single-SM harness: the cache half of §5.6.1 says nothing about
// that SM's write buffer.
bool SocTopHarness::machine_quiet() const {
    const uint32_t all_sms = (1u << kNumSms) - 1u;
    const bool sm_quiet =
        (dut_.all_inactive == all_sms) && (dut_.lsu_idle == all_sms) &&
        (dut_.mem_transport_idle == all_sms) && (dut_.lsu_busy_q == 0) &&
        (dut_.smem_store_quiescent_q == all_sms) && (dut_.copy_busy_q == 0) &&
        (dut_.tensor_empty == all_sms) && (dut_.tmem_zero_busy_q == 0) &&
        (dut_.any_outstanding_tensor == 0) && (dut_.any_outstanding_copy == 0) &&
        (dut_.any_outstanding_lsu == 0);
    const bool pipe_quiet =
        (dut_.dp_valid_q == 0) && (dut_.cmt_valid_q == 0) &&
        (dut_.gwb_valid_q == 0) && (dut_.swb_valid_q == 0) &&
        (dut_.fx_valid == 0) && (dut_.dv_valid_q == 0) &&
        (dut_.dv_busy_q == 0) && (dut_.hd_pop == 0);
    bool bus_quiet = (dut_.avl_read == 0) && (dut_.avl_write == 0);
    for (uint32_t s = 0; s < kNumSms; s++) {
        bus_quiet = bus_quiet && bfm(s).rd_jobs.empty();
    }
    return sm_quiet && pipe_quiet && bus_quiet;
}

bool SocTopHarness::drained() const {
    return launched_ && settled_cycles_ >= kSettleCycles;
}

SocRunStatus SocTopHarness::run(uint64_t max_cycles) {
    for (uint64_t i = 0; i < max_cycles; i++) {
        if (panic_.valid) return SocRunStatus::Panicked;
        if (drained()) return SocRunStatus::Completed;
        step();
    }
    if (panic_.valid) return SocRunStatus::Panicked;
    return drained() ? SocRunStatus::Completed : SocRunStatus::Timeout;
}

// ===========================================================================
// Observation
// ===========================================================================

std::vector<uint8_t> SocTopHarness::read_mem(uint32_t addr, uint32_t len) const {
    std::vector<uint8_t> out(len);
    if (len != 0) store_->read(addr, out.data(), len);
    return out;
}

uint32_t SocTopHarness::read_mem_word(uint32_t addr) const {
    return store_->read_word(addr);
}

void SocTopHarness::fail(const std::string& why) {
    if (invariant_error_.empty()) {
        invariant_error_ = "cycle " + std::to_string(cycle_) + ": " + why;
    }
}

}  // namespace rtl_harness
