// soc_top_harness_impl.h — the member definitions of `SocTopHarnessT`
// (soc_top_harness.h). Included ONLY by an elaboration's instantiating
// translation unit, after that elaboration's Verilated model header: the
// definitions read the model's port fields, whose C++ types follow the
// elaborated widths (a plane of 64 or fewer bits is a scalar, a wider one a
// word array), so every multi-bit plane is read through `rtl_tb::plane_bits`.
#pragma once

#include "soc_top_harness.h"

#include "gpu_sim/sfu_descriptor.h"
#include "plane_bits.h"

#include <fstream>
#include <iterator>
#include <stdexcept>

namespace rtl_harness {
namespace soc_top_detail {

// ADDI x0, x0, 0 — the canonical NOP the image is pre-filled with, as for
// SmTopHarness (an unwritten 0x00000000 is an INVALID encoding, §2.1).
constexpr uint32_t kNopWord = 0x00000013u;

inline std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>());
}

#if defined(GPU_SIM_USE_DRAMSIM3)
// Every channel gets its own DRAMSim3 stats directory — the engines are
// independent, and one shared output_dir would interleave their stats files.
inline rtl_tb::RuntimeMode per_port_mode(const rtl_tb::RuntimeMode& mode,
                                         uint32_t sm, uint32_t ch, int skew) {
    rtl_tb::RuntimeMode out = mode;
    if (!out.dram.config_path.empty()) {
        if (!out.dram.output_dir.empty()) {
            out.dram.output_dir +=
                "-sm" + std::to_string(sm) + "-ch" + std::to_string(ch);
        }
    } else {
        // Fixed fallback: carry the same per-channel skew the fixed-latency
        // constructor uses, so the reorder core is live in either mode.
        out.fixed.delay += skew;
    }
    return out;
}
#endif

}  // namespace soc_top_detail

// The harness mirrors the DUT's elaborated geometry. NUM_SMS is the template
// argument, equal to the model's -GNUM_SMS by construction (one CMake argument
// feeds both); NUM_CHANNELS stays at soc_top's default on the RTL end, so a
// machine of another channel count must move both sides together.
template <typename Vtop, uint32_t NumSms>
constexpr bool soc_top_geometry_matches() {
    using H = SocTopHarnessT<Vtop, NumSms>;
    static_assert(H::kImemBytes == GPU_INSTR_MEM_BYTES,
                  "the harness image size must match the build's instruction memory");
    static_assert(H::kSfuImageWords == gpu_sim::sfu::kImageWords,
                  "the harness SFU image size must match the sim's");
    static_assert(H::kNumChannels == 4,
                  "SocTopHarness mirrors the DUT's elaborated NUM_CHANNELS");
    static_assert(H::kNumPorts <= 32,
                  "the narrow port planes are gathered into one 32-bit word");
    return true;
}

template <typename Vtop, uint32_t NumSms>
SocTopHarnessT<Vtop, NumSms>::SocTopHarnessT(int fixed_mem_delay_cycles,
                                             BackingStore* external_store)
    : dut_(std::make_unique<Vtop>()),
      store_(external_store != nullptr ? external_store : &own_store_) {
    // Channel c runs kLatencySkewCycles cycles slower than channel c-1, so a
    // read issued to a slow channel is overtaken by a later read to a fast one
    // and the splitter's reorder core is exercised on every composed run
    // (header). Deterministic, so the run stays bit-reproducible.
    for (uint32_t s = 0; s < kNumSms; s++) {
        for (uint32_t c = 0; c < kNumChannels; c++) {
            const int delay = fixed_mem_delay_cycles +
                              kLatencySkewCycles * static_cast<int>(c);
            bfm_.push_back(std::make_unique<rtl_tb::AvalonSlave<AvlPortView>>(
                view_[port_index(s, c)], rtl_tb::FixedLatencyMode{delay}));
        }
    }
    finish_construction();
}

#if defined(GPU_SIM_USE_DRAMSIM3)
template <typename Vtop, uint32_t NumSms>
SocTopHarnessT<Vtop, NumSms>::SocTopHarnessT(const rtl_tb::RuntimeMode& memory_model,
                                             BackingStore* external_store)
    : dut_(std::make_unique<Vtop>()),
      store_(external_store != nullptr ? external_store : &own_store_) {
    // DRAM mode gives each channel its own engine — the per-SM channel group
    // of the static-partition topology, made concrete. The skew is then the
    // engines' own, and needs no injection.
    for (uint32_t s = 0; s < kNumSms; s++) {
        for (uint32_t c = 0; c < kNumChannels; c++) {
            bfm_.push_back(std::make_unique<rtl_tb::AvalonSlave<AvlPortView>>(
                view_[port_index(s, c)],
                soc_top_detail::per_port_mode(
                    memory_model, s, c, kLatencySkewCycles * static_cast<int>(c))));
        }
    }
    finish_construction();
}
#endif

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::finish_construction() {
    for (uint32_t p = 0; p < kNumPorts; p++) {
        if (!bfm(p).error.empty()) throw std::runtime_error(bfm(p).error);
        // Every returned beat comes out of the ONE shared memory image (the
        // SmTopHarness rationale: this master writes what it later reads;
        // here additionally another SM's write-through must be readable, at
        // launch-boundary granularity).
        bfm(p).word_source = [this](uint32_t addr, int beat, int word) {
            return store_->read_word(addr +
                                     static_cast<uint32_t>(beat) * rtl_tb::kBeatBytes +
                                     static_cast<uint32_t>(word) * 4u);
        };
    }
    bring_up();
}

template <typename Vtop, uint32_t NumSms>
SocTopHarnessT<Vtop, NumSms>::~SocTopHarnessT() { dut_->final(); }

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::idle_inputs() {
    dut_->lch_valid = 0;
    dut_->lch_pc = 0;
    dut_->lch_warps = 0;
    dut_->im_we = 0;
    dut_->im_waddr = 0;
    dut_->im_wdata = 0;
    dut_->pl_we = 0;
    dut_->pl_warp = 0;
    dut_->pl_reg = 0;
    dut_->pl_data = 0;
    dut_->tl_wen = 0;
    dut_->tl_addr = 0;
    dut_->tl_data = 0;
    dut_->zero_start = 0;
    dut_->panic_issue_inhibit = 0;
    dut_->fl_flush = 0;
}

// Plane -> view: the per-port slices of the packed master-output planes. A
// port's index is its bit position in the narrow planes and its element
// position in the wide ones, because the RTL declares them
// [NUM_SMS-1:0][NUM_CHANNELS-1:0] and the last index varies fastest.
template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::pull_port_outputs() {
    for (uint32_t p = 0; p < kNumPorts; p++) {
        AvlPortView& v = view_[p];
        v.avl_read = static_cast<uint8_t>((dut_->avl_read >> p) & 1u);
        v.avl_write = static_cast<uint8_t>((dut_->avl_write >> p) & 1u);
        v.avl_address = dut_->avl_address[p];
        v.avl_burstcount = static_cast<uint32_t>(
            rtl_tb::plane_bits(dut_->avl_burstcount, kBurstW * p, kBurstW));
        v.avl_byteenable = dut_->avl_byteenable[p];
        for (int w = 0; w < rtl_tb::kAvlWords; w++) {
            v.avl_writedata[w] =
                dut_->avl_writedata[p * static_cast<uint32_t>(rtl_tb::kAvlWords) +
                                   static_cast<uint32_t>(w)];
        }
    }
}

// View -> plane: the slave-driven inputs the BFMs staged this cycle, plus the
// write-completion sideband this cycle's pulse set.
template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::push_port_inputs() {
    uint32_t waitreq = 0;
    uint32_t rdvalid = 0;
    uint32_t wrdone = 0;
    for (uint32_t p = 0; p < kNumPorts; p++) {
        const AvlPortView& v = view_[p];
        waitreq |= static_cast<uint32_t>(v.avl_waitrequest & 1u) << p;
        rdvalid |= static_cast<uint32_t>(v.avl_readdatavalid & 1u) << p;
        wrdone |= static_cast<uint32_t>(wr_complete_pulse_[p] ? 1u : 0u) << p;
        for (int w = 0; w < rtl_tb::kAvlWords; w++) {
            dut_->avl_readdata[p * static_cast<uint32_t>(rtl_tb::kAvlWords) +
                              static_cast<uint32_t>(w)] = v.avl_readdata[w];
        }
    }
    dut_->avl_waitrequest = waitreq;
    dut_->avl_readdatavalid = rdvalid;
    dut_->avl_wr_complete = wrdone;
}

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::bring_up() {
    idle_inputs();
    for (uint32_t p = 0; p < kNumPorts; p++) bfm(p).quiesce_inputs();
    push_port_inputs();
    dut_->clk = 0;
    // The seam pipes' reset rides with the machine's here: the harness has
    // no separate always-on reset, and tying them makes the SMs' pipelined
    // reset release LINK_STAGES + 1 cycles after this one.
    dut_->rst_n = 0;
    dut_->ctl_rst_n = 0;
    dut_->eval();
    for (int i = 0; i < 4; i++) step();
    dut_->rst_n = 1;
    dut_->ctl_rst_n = 1;
    dut_->eval();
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
template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::tmem_zero_sweep() {
    dut_->zero_start = 1;
    step();
    dut_->zero_start = 0;
    // The pulse reaches the SMs through their inbound control pipes and the
    // busy plane returns through the outbound ones, so the sweep is not
    // visible for several cycles: wait for the busy bits to RISE (bounded)
    // before waiting for them to fall, or the loop would return on its first
    // poll and the sweep would run unobserved.
    bool rose = false;
    for (uint64_t i = 0; i < 64; i++) {
        if (dut_->tmem_zero_busy_q != 0) { rose = true; break; }
        step();
    }
    if (!rose) throw std::runtime_error("the TMEM zero sweep never started");
    for (uint64_t i = 0; i < 4096; i++) {
        if (dut_->tmem_zero_busy_q == 0) return;
        step();
    }
    throw std::runtime_error("the TMEM zero sweep never completed");
}

// ===========================================================================
// Load faces (broadcast: one drive lands in every SM)
// ===========================================================================

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::write_image_word(uint32_t word_index, uint32_t value) {
    dut_->im_we = 1;
    dut_->im_waddr = word_index;
    dut_->im_wdata = value;
    step();
    dut_->im_we = 0;
    dut_->im_waddr = 0;
    dut_->im_wdata = 0;
}

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::load_program(const gpu_sim::ProgramImage& image) {
    if (launched_) throw std::runtime_error("load_program after launch");
    for (uint32_t w = 0; w < kImemWords; w++) write_image_word(w, soc_top_detail::kNopWord);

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

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::load_lookup_table(const std::string& path) {
    if (launched_) throw std::runtime_error("load_lookup_table after launch");
    const gpu_sim::LookupTable table = gpu_sim::load_lookup_table_image(path);
    for (uint32_t w = 0; w < kSfuImageWords; w++) {
        uint32_t value = 0;
        if (w >= gpu_sim::sfu::kTableWords) {
            value = table.descriptor(w - gpu_sim::sfu::kTableWords);
        } else if (w < table.num_entries()) {
            value = table.data()[w];
        }
        dut_->tl_wen = 1;
        dut_->tl_addr = w;
        dut_->tl_data = value;
        step();
    }
    dut_->tl_wen = 0;
    dut_->tl_addr = 0;
    dut_->tl_data = 0;
}

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::load_data(const std::string& path, uint32_t base_addr) {
    const std::vector<uint8_t> bytes = soc_top_detail::read_file(path);
    store_->write(base_addr, bytes.data(), bytes.size());
}

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::load_data(uint32_t base_addr, const uint8_t* data,
                              std::size_t len) {
    store_->write(base_addr, data, len);
}

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::preload_args(uint32_t warp_mask,
                                 const std::array<uint32_t, kNumArgs>& args) {
    if (launched_) throw std::runtime_error("preload_args after launch");
    for (uint32_t w = 0; w < kNumWarps; w++) {
        if (((warp_mask >> w) & 1u) == 0u) continue;
        for (uint32_t a = 0; a < kNumArgs; a++) {
            // §6.3: ARG0..ARG5 -> x1..x6. `pl_reg == 0` is an input-contract
            // violation, which the +1 makes structurally impossible.
            dut_->pl_we = 1;
            dut_->pl_warp = w;
            dut_->pl_reg = a + 1;
            dut_->pl_data = args[a];
            step();
        }
    }
    dut_->pl_we = 0;
    dut_->pl_warp = 0;
    dut_->pl_reg = 0;
    dut_->pl_data = 0;
}

// ===========================================================================
// Launch and run
// ===========================================================================

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::launch(uint32_t start_pc, uint32_t warp_mask) {
    if (launched_) {
        throw std::runtime_error(
            "one kernel launch per instance: block RAM survives rst_n, so a "
            "relaunch would inherit the previous kernel's registers and images");
    }
    if (!program_loaded_) throw std::runtime_error("launch before load_program");
    launched_ = true;
    // The settle window carries no credit across the launch: the machine has
    // been quiescent for the whole load sequence, and the pulse takes
    // LINK_STAGES + 1 cycles to reach the SMs and their activity the same to
    // come back, so the machine still reads quiet for ~2 * (LINK_STAGES + 1)
    // cycles after this edge. kSettleCycles (64) covers that with margin,
    // which is what keeps the quiet test from declaring DONE on a launch
    // that has not been seen yet.
    settled_cycles_ = 0;
    dut_->lch_valid = (1u << kNumSms) - 1u;  // every SM, one shared PC/mask
    dut_->lch_pc = start_pc;
    dut_->lch_warps = warp_mask;
    step();
    dut_->lch_valid = 0;
    dut_->lch_pc = 0;
    dut_->lch_warps = 0;
}

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::step() {
    // The completion sideband a beat accepted last cycle earned becomes this
    // cycle's one-cycle pulse, so the splitter sees it as a registered input.
    wr_complete_pulse_ = wr_complete_pending_;
    wr_complete_pending_.fill(false);

    // Pre-eval: each slave stages this cycle's drives into its view, then the
    // views land on the planes together.
    for (uint32_t p = 0; p < kNumPorts; p++) bfm(p).drive();
    push_port_inputs();
    dut_->eval();
    pull_port_outputs();

    observe_pre_edge();
    check_invariants();

    // Post-eval, pre-edge: each port's command monitor and acceptance record.
    for (uint32_t p = 0; p < kNumPorts; p++) {
        bfm(p).observe();
        if (!bfm(p).error.empty()) {
            fail("Avalon monitor (SM " + std::to_string(p / kNumChannels) +
                 " channel " + std::to_string(p % kNumChannels) + "): " +
                 bfm(p).error);
        }
        apply_accepted_beats(p);
    }

    dut_->clk = 1;
    dut_->eval();
    for (uint32_t p = 0; p < kNumPorts; p++) bfm(p).post_edge();
    dut_->clk = 0;
    dut_->eval();
    // Keep the views current at rest: on the sm_top path the BFM reads the
    // LIVE DUT, so a slave model that ever consults a master output in
    // drive() must not see last cycle's copy here.
    pull_port_outputs();
    cycle_++;
}

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::observe_pre_edge() {
    for (uint32_t p = 0; p < kNumPorts; p++) {
        if (view_[p].avl_read) avalon_reads_[p]++;
        if (view_[p].avl_write) avalon_writes_[p]++;
    }
    settled_cycles_ = machine_quiet() ? settled_cycles_ + 1 : 0;
    if (dut_->gbar_ready_q != 0) gbar_ready_cycles_++;

    if (!panic_.valid) {
        // §4.8.1's two report faces, per SM; the first fault on ANY SM
        // latches with its SM index (the multi-SM panic policy: one fault
        // halts the whole launch).
        for (uint32_t s = 0; s < kNumSms; s++) {
            if ((dut_->pf_valid_q >> s) & 1u) {
                panic_.valid = true;
                panic_.sm = s;
                panic_.face = SocPanicFace::Issue;
                panic_.warp = static_cast<uint32_t>(
                    rtl_tb::plane_bits(dut_->pf_warp_q, kWarpW * s, kWarpW));
                panic_.cause = static_cast<uint32_t>(
                    rtl_tb::plane_bits(dut_->pf_cause_q, 4u * s, 4u));
                panic_.has_pc = false;
                return;
            }
            if ((dut_->pn_valid >> s) & 1u) {
                panic_.valid = true;
                panic_.sm = s;
                panic_.face = SocPanicFace::Divergence;
                panic_.warp = static_cast<uint32_t>(
                    rtl_tb::plane_bits(dut_->pn_warp, kWarpW * s, kWarpW));
                panic_.cause = static_cast<uint32_t>(
                    rtl_tb::plane_bits(dut_->pn_cause, 4u * s, 4u));
                panic_.has_pc = true;
                panic_.pc = static_cast<uint32_t>(
                    rtl_tb::plane_bits(dut_->pn_pc, 32u * s, 32u));
                return;
            }
        }
    }
}

// The SmTopHarness standing composition invariants, per SM; every message
// names the SM (the backend prints one RTL_INVARIANT line and exits, so the
// SM index must ride in the text).
template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::check_invariants() {
    if (!invariant_error_.empty()) return;

    for (uint32_t s = 0; s < kNumSms; s++) {
        const std::string sm = "SM " + std::to_string(s) + ": ";
        const bool rdr_alu = ((dut_->rdr_alu_valid >> s) & 1u) != 0;
        const bool rdr_walk = ((dut_->rdr_walk_valid >> s) & 1u) != 0;
        const bool rdr = ((dut_->rdr_valid >> s) & 1u) != 0;
        if (rdr_alu && rdr_walk) {
            fail(sm + "both redirect claimants asserted on one cycle");
        }
        if (rdr != (rdr_alu || rdr_walk)) {
            fail(sm + "the merged redirect valid disagrees with its claimants");
        }

        const auto fx_take = static_cast<uint32_t>(
            rtl_tb::plane_bits(dut_->fx_take, kNumFixed * s, kNumFixed));
        const int grants = static_cast<int>((dut_->gwb_accept >> s) & 1u) +
                           static_cast<int>((dut_->swb_take >> s) & 1u) +
                           __builtin_popcount(fx_take) +
                           static_cast<int>((dut_->dv_take >> s) & 1u);
        if (grants > 1) {
            fail(sm + "the writeback port granted more than one client");
        }
        if (((dut_->gwb_valid_q >> s) & 1u) != 0 &&
            ((dut_->gwb_accept >> s) & 1u) == 0) {
            fail(sm + "the gather file presented and did not win tier 1");
        }

        const auto pop = static_cast<uint32_t>(
            rtl_tb::plane_bits(dut_->hd_pop, kNumWarps * s, kNumWarps));
        const auto active = static_cast<uint32_t>(
            rtl_tb::plane_bits(dut_->active_q, kNumWarps * s, kNumWarps));
        if ((pop & (pop - 1u)) != 0u) {
            fail(sm + "more than one warp popped its buffer in one cycle");
        }
        if ((pop & ~active) != 0u) fail(sm + "an INACTIVE warp issued");
        if (((dut_->wb_stall_q >> s) & 1u) != 0 && pop != 0u) {
            fail(sm + "a warp issued on a frozen cycle");
        }
    }
}

// Accepted write beats land in the ONE shared store, per port, under byte
// enables — the SmTopHarness beat model with a per-port burst-beat counter.
// The burst's FINAL beat is the local commit point: the whole line's bytes are
// in the store, so that is where the `avl_wr_complete` pulse is earned.
template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::apply_accepted_beats(uint32_t port) {
    for (const rtl_tb::AcceptedBeat& beat : bfm(port).accepted) {
        if (beat.is_read) continue;
        const uint32_t base = beat.addr + write_beat_[port] * rtl_tb::kBeatBytes;
        for (uint32_t b = 0; b < rtl_tb::kBeatBytes; b++) {
            if (((beat.byteenable >> b) & 1u) == 0u) continue;
            const uint32_t word = beat.wdata[b / 4];
            store_->write_byte(base + b,
                               static_cast<uint8_t>(word >> (8u * (b % 4u))));
        }
        const bool last_beat =
            write_beat_[port] == static_cast<uint32_t>(rtl_tb::kBeats) - 1u;
        write_beat_[port] =
            (write_beat_[port] + 1u) % static_cast<uint32_t>(rtl_tb::kBeats);
        if (last_beat) wr_complete_pending_[port] = true;
    }
    bfm(port).accepted.clear();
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
//
// THE PORT SEAM IS PART OF THE JOIN, AND HAS TO BE. An SM's DONE can rise
// while one of its writes is still inside its `mem_port_splitter`: the SM's
// own transport went idle when it handed the burst over, which now
// under-counts the machine. Two terms close that. `mem_transport_idle` is the
// SM's own term, LINK_STAGES + 1 cycles stale through its outbound control
// pipe, ANDed at the seam with the memory link's `far_idle` and its
// splitter's `idle` -- staged commands, queued return beats and posted writes
// the channels have not yet completed (return beats still in the link's near
// ranks are covered by the SM's own outstanding-read terms, which the same
// pipe carries); and `bus_quiet` below covers the slave
// models themselves — no command up on any of the N x C ports, no read job
// outstanding, and no write-completion pulse still owed to the splitter, which
// would otherwise let the settle window start one cycle before the splitter's
// counter can fall.
template <typename Vtop, uint32_t NumSms>
bool SocTopHarnessT<Vtop, NumSms>::machine_quiet() const {
    const uint32_t all_sms = (1u << kNumSms) - 1u;
    const bool sm_quiet =
        (dut_->all_inactive == all_sms) && (dut_->lsu_idle == all_sms) &&
        (dut_->mem_transport_idle == all_sms) && (dut_->lsu_busy_q == 0) &&
        (dut_->smem_store_quiescent_q == all_sms) && (dut_->copy_busy_q == 0) &&
        (dut_->tensor_empty == all_sms) && (dut_->tmem_zero_busy_q == 0) &&
        (dut_->any_outstanding_tensor == 0) && (dut_->any_outstanding_copy == 0) &&
        (dut_->any_outstanding_lsu == 0);
    const bool pipe_quiet =
        (dut_->dp_valid_q == 0) && (dut_->cmt_valid_q == 0) &&
        (dut_->gwb_valid_q == 0) && (dut_->swb_valid_q == 0) &&
        (dut_->fx_valid == 0) && (dut_->dv_valid_q == 0) &&
        (dut_->dv_busy_q == 0) && (dut_->hd_pop == 0);
    bool bus_quiet = (dut_->avl_read == 0) && (dut_->avl_write == 0);
    for (uint32_t p = 0; p < kNumPorts; p++) {
        bus_quiet = bus_quiet && bfm(p).rd_jobs.empty() &&
                    !wr_complete_pulse_[p] && !wr_complete_pending_[p];
    }
    return sm_quiet && pipe_quiet && bus_quiet;
}

template <typename Vtop, uint32_t NumSms>
bool SocTopHarnessT<Vtop, NumSms>::drained() const {
    return launched_ && settled_cycles_ >= kSettleCycles;
}

template <typename Vtop, uint32_t NumSms>
SocRunStatus SocTopHarnessT<Vtop, NumSms>::run(uint64_t max_cycles) {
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

template <typename Vtop, uint32_t NumSms>
std::vector<uint8_t> SocTopHarnessT<Vtop, NumSms>::read_mem(uint32_t addr,
                                                           uint32_t len) const {
    std::vector<uint8_t> out(len);
    if (len != 0) store_->read(addr, out.data(), len);
    return out;
}

template <typename Vtop, uint32_t NumSms>
uint32_t SocTopHarnessT<Vtop, NumSms>::read_mem_word(uint32_t addr) const {
    return store_->read_word(addr);
}

template <typename Vtop, uint32_t NumSms>
uint32_t SocTopHarnessT<Vtop, NumSms>::gbar_ready_plane() const {
    return static_cast<uint32_t>(dut_->gbar_ready_q);
}

template <typename Vtop, uint32_t NumSms>
void SocTopHarnessT<Vtop, NumSms>::fail(const std::string& why) {
    if (invariant_error_.empty()) {
        invariant_error_ = "cycle " + std::to_string(cycle_) + ": " + why;
    }
}

}  // namespace rtl_harness
