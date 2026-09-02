#include "sm_top_harness.h"

#include "gpu_sim/functional/memory.h"
#include "gpu_sim/sfu_descriptor.h"

#include <fstream>
#include <iterator>
#include <stdexcept>
#include <type_traits>

namespace rtl_harness {
namespace {

// ADDI x0, x0, 0 — the canonical no-operation. The image is filled with it
// rather than left at the power-up zero, which is an INVALID encoding (§2.1)
// and would panic a speculative fetch past the end of a program.
constexpr uint32_t kNopWord = 0x00000013u;

// One Avalon beat, in bytes (`lsu_pkg::AVL_DATA_W` / 8).
constexpr uint32_t kBeatBytes = rtl_tb::kAvlWords * 4;

// The instruction image the RTL elaborates must be the one the toolchain links
// against; a mismatch would silently route a text segment into external memory.
static_assert(SmTopHarness::kImemBytes == GPU_INSTR_MEM_BYTES,
              "sm_top's IMEM_WORDS default and GPU_INSTR_MEM_BYTES disagree");
static_assert(SmTopHarness::kSfuImageWords == gpu_sim::sfu::kImageWords,
              "the SFU load loop and the image decode disagree on the image size");

// The scheduler's pinned default geometry, as the ISSUE/WRITEBACK boundary
// stream's CONFIG line reports it. The RTL elaborates these as package
// localparams (issue_pkg / dispatch_pkg) rather than reading them from a
// config, so the harness restates them here; a comparator checks this line
// against the simulator's before comparing records.
constexpr uint32_t kMultiplyPipelineStages = 4;  // issue_pkg WB_OFF_MULTIPLY
constexpr uint32_t kNumMultiplyLanes = 4;        // issue_pkg SPACING_MULTIPLY
constexpr uint32_t kNumSfuLanes = 2;             // dispatch_pkg SFU_LANES
constexpr uint32_t kWritebackBitmapLen = 280;    // issue_pkg BITMAP_LEN

// Bit-field reads off a Verilated signal, in the two representations the
// probed signals take: a plain integer for anything up to 64 bits, and
// Verilator's word array for wider vectors (the 128-bit dispatch bundle, the
// three fixed clients' concatenated masks). `lsb`/`width` are the
// SystemVerilog bit positions; a field never spans more than 32 bits.
template <typename T>
uint32_t bits_of(const T& value, unsigned lsb, unsigned width) {
    static_assert(std::is_integral<T>::value, "integral signal expected");
    const uint64_t mask = (width >= 32) ? 0xFFFFFFFFull : ((1ull << width) - 1ull);
    return static_cast<uint32_t>((static_cast<uint64_t>(value) >> lsb) & mask);
}

template <std::size_t N>
uint32_t bits_of(const VlWide<N>& value, unsigned lsb, unsigned width) {
    const uint64_t mask = (width >= 32) ? 0xFFFFFFFFull : ((1ull << width) - 1ull);
    const unsigned word = lsb / 32u;
    const unsigned shift = lsb % 32u;
    uint64_t window = value[word];
    if (word + 1 < N) window |= static_cast<uint64_t>(value[word + 1]) << 32;
    return static_cast<uint32_t>((window >> shift) & mask);
}

// `dispatch_pkg::exec_unit_e` by value -> the simulator's ExecUnit token. The
// two enumerations are declared in the same order, but the mapping is written
// out so a re-numbering on either side is a compile-visible edit here rather
// than a silently mislabelled record.
gpu_sim::ExecUnit exec_unit_of(uint32_t code) {
    switch (code) {
        case 0: return gpu_sim::ExecUnit::ALU;
        case 1: return gpu_sim::ExecUnit::MULTIPLY;
        case 2: return gpu_sim::ExecUnit::DIVIDE;
        case 3: return gpu_sim::ExecUnit::LDST;
        case 4: return gpu_sim::ExecUnit::SFU;
        case 5: return gpu_sim::ExecUnit::SYSTEM;
        case 6: return gpu_sim::ExecUnit::TENSOR;
        case 7: return gpu_sim::ExecUnit::COPY;
        default: return gpu_sim::ExecUnit::NONE;
    }
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

}  // namespace

// ===========================================================================
// Construction: reset, then §6.6's TMEM zero sweep
// ===========================================================================

// The register file's bank arrays, one symbol per lane. `public_flat_rd` marks
// a MODULE's variable, so each of the 32 generate-loop instances gets its own
// flattened name and the lane index cannot be a subscript — the table below is
// the substitute. It is the one brittle thing in this file: an instance rename
// anywhere on the path sm_top -> u_outer -> u_issue -> u_gprf -> g_lane[n] ->
// u_bank_a breaks it at COMPILE time, which is the failure mode to want.
// The two-step paste is required, not stylistic: `a##n##b` leaves the order of
// the two concatenations unspecified, and pasting the lane digit onto the
// TRAILING half first would form `0__KET__...`, which is not a valid token.
// Forcing the leading half to bind first keeps every intermediate an
// identifier.
#define GPRF_CAT_(a, b) a##b
#define GPRF_CAT(a, b) GPRF_CAT_(a, b)
#define GPRF_LANE_BANK(n)                                                      \
    (&dut_.rootp->GPRF_CAT(                                                    \
         GPRF_CAT(sm_top__DOT__u_outer__DOT__u_issue__DOT__u_gprf__DOT__g_lane__BRA__, \
                  n),                                                          \
         __KET____DOT__u_bank_a__DOT__mem_q)[0])

SmTopHarness::SmTopHarness(int fixed_mem_delay_cycles,
                           BackingStore* external_store)
    : bfm_(dut_, rtl_tb::FixedLatencyMode{fixed_mem_delay_cycles}),
      store_(external_store != nullptr ? external_store : &own_store_) {
    finish_construction();
}

#if defined(GPU_SIM_USE_DRAMSIM3)
SmTopHarness::SmTopHarness(const rtl_tb::RuntimeMode& memory_model,
                           BackingStore* external_store)
    : bfm_(dut_, memory_model),
      store_(external_store != nullptr ? external_store : &own_store_) {
    finish_construction();
}
#endif

void SmTopHarness::finish_construction() {
    const uint32_t* banks[kLanes] = {
        GPRF_LANE_BANK(0),  GPRF_LANE_BANK(1),  GPRF_LANE_BANK(2),
        GPRF_LANE_BANK(3),  GPRF_LANE_BANK(4),  GPRF_LANE_BANK(5),
        GPRF_LANE_BANK(6),  GPRF_LANE_BANK(7),  GPRF_LANE_BANK(8),
        GPRF_LANE_BANK(9),  GPRF_LANE_BANK(10), GPRF_LANE_BANK(11),
        GPRF_LANE_BANK(12), GPRF_LANE_BANK(13), GPRF_LANE_BANK(14),
        GPRF_LANE_BANK(15), GPRF_LANE_BANK(16), GPRF_LANE_BANK(17),
        GPRF_LANE_BANK(18), GPRF_LANE_BANK(19), GPRF_LANE_BANK(20),
        GPRF_LANE_BANK(21), GPRF_LANE_BANK(22), GPRF_LANE_BANK(23),
        GPRF_LANE_BANK(24), GPRF_LANE_BANK(25), GPRF_LANE_BANK(26),
        GPRF_LANE_BANK(27), GPRF_LANE_BANK(28), GPRF_LANE_BANK(29),
        GPRF_LANE_BANK(30), GPRF_LANE_BANK(31)};
    for (uint32_t l = 0; l < kLanes; l++) gprf_bank_[l] = banks[l];

    if (!bfm_.error.empty()) throw std::runtime_error(bfm_.error);

    // Every returned read beat comes out of the harness's own memory image
    // rather than `avalon_slave.h`'s deterministic generator: this master
    // WRITES the memory it later reads (§5.3's write-through L1 must be
    // visible to a later fill), which is precisely the consumer the generator
    // hook exists for.
    bfm_.word_source = [this](uint32_t addr, int beat, int word) {
        return store_->read_word(addr + static_cast<uint32_t>(beat) * kBeatBytes +
                                static_cast<uint32_t>(word) * 4u);
    };

    bring_up();
}

#undef GPRF_LANE_BANK
#undef GPRF_CAT
#undef GPRF_CAT_

SmTopHarness::~SmTopHarness() { dut_.final(); }

void SmTopHarness::idle_inputs() {
    dut_.lch_valid = 0;
    dut_.lch_pc = 0;
    dut_.lch_warps = 0;
    dut_.sm_id = 0;
    dut_.num_sms = 1;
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
    // §4.8.1's controller (D5) does not exist; both its inputs are tied low,
    // which is the "no controller" posture the node's header names.
    dut_.panic_issue_inhibit = 0;
    dut_.fl_flush = 0;
    // §4.9.1's release grant is driven by `step()`; it is idle everywhere else.
    dut_.gbar_release = 0;
}

void SmTopHarness::bring_up() {
    idle_inputs();
    bfm_.quiesce_inputs();
    dut_.clk = 0;
    dut_.rst_n = 0;
    dut_.eval();
    for (int i = 0; i < 4; i++) step();
    dut_.rst_n = 1;
    dut_.eval();
    for (int i = 0; i < 2; i++) step();
    tmem_zero_sweep();
}

// §6.6's TMEM zero sweep.
//
// WHY IT RUNS HERE AND NOT AT LAUNCH. §6.6 attaches "Tensor Memory (TMEM) is
// zeroed" to `CTRL.RESET`, not to `CTRL.START` — the two per-warp registers
// that reset on BOTH events (the copy shape register and the TMEM base
// register) say so explicitly, and the TMEM bullet does not. Construction plus
// reset is this harness's stand-in for `CTRL.RESET`, so the sweep belongs in
// bring-up.
//
// It is also redundant for correctness here, and deliberately kept anyway.
// TMEM is block RAM, whose power-up state is all-zero with no reset port
// (`prim_ram_sdp` artifact 4), so a freshly constructed instance already has a
// zero TMEM. Running the sweep exercises the port, proves the sweep terminates,
// and means the harness does not silently depend on power-up state for a
// property the spec assigns to reset.
void SmTopHarness::tmem_zero_sweep() {
    dut_.zero_start = 1;
    step();
    dut_.zero_start = 0;
    for (uint64_t i = 0; i < 4096; i++) {
        if (!dut_.tmem_zero_busy_q) return;
        step();
    }
    throw std::runtime_error("the TMEM zero sweep never completed");
}

// ===========================================================================
// Load faces
// ===========================================================================

void SmTopHarness::write_image_word(uint32_t word_index, uint32_t value) {
    dut_.im_we = 1;
    dut_.im_waddr = word_index;
    dut_.im_wdata = value;
    step();
    dut_.im_we = 0;
    dut_.im_waddr = 0;
    dut_.im_wdata = 0;
}

void SmTopHarness::load_program(const gpu_sim::ProgramImage& image) {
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

void SmTopHarness::load_lookup_table(const std::string& path) {
    if (launched_) throw std::runtime_error("load_lookup_table after launch");
    // The simulator's own parser, so the harness and the perf_sim backend share
    // one statement of the §2.3.3 image decode and one size check.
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

void SmTopHarness::load_data(const std::string& path, uint32_t base_addr) {
    const std::vector<uint8_t> bytes = read_file(path);
    store_->write(base_addr, bytes.data(), bytes.size());
}

void SmTopHarness::load_data(uint32_t base_addr, const uint8_t* data,
                             std::size_t len) {
    store_->write(base_addr, data, len);
}

void SmTopHarness::preload_args(uint32_t warp_mask,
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

void SmTopHarness::set_issue_boundary_trace(const std::string& path) {
    if (launched_) throw std::runtime_error("set_issue_boundary_trace after launch");
    gpu_sim::IssueBoundaryTraceConfig config;
    config.num_warps = kNumWarps;
    config.warp_size = kLanes;
    config.multiply_pipeline_stages = kMultiplyPipelineStages;
    config.num_multiply_lanes = kNumMultiplyLanes;
    config.num_sfu_lanes = kNumSfuLanes;
    config.writeback_bitmap_len = kWritebackBitmapLen;
    issue_trace_ = std::make_unique<gpu_sim::IssueBoundaryTraceWriter>(path, config);
}

void SmTopHarness::launch(uint32_t start_pc, uint32_t warp_mask) {
    if (launched_) {
        throw std::runtime_error(
            "one kernel launch per instance: block RAM survives rst_n, so a "
            "relaunch would inherit the previous kernel's registers and images");
    }
    if (!program_loaded_) throw std::runtime_error("launch before load_program");
    launched_ = true;
    launch_cycle_ = cycle_;
    // The settle window carries no credit across the launch: the machine has
    // been quiescent for the whole load sequence, and the pulse's effect is not
    // visible until its own edge.
    settled_cycles_ = 0;
    dut_.lch_valid = 1;
    dut_.lch_pc = start_pc;
    dut_.lch_warps = warp_mask;
    step();
    dut_.lch_valid = 0;
    dut_.lch_pc = 0;
    dut_.lch_warps = 0;
}

void SmTopHarness::step() {
    // §4.9.1: the grant this harness decided to make last cycle (the node's
    // release register). Driving it BEFORE the eval is what makes the rank
    // real — the SM sees the release on the cycle after the fire.
    dut_.gbar_release = gbar_pending_ ? 1 : 0;
    if (gbar_pending_) gbar_releases_++;
    gbar_pending_ = false;

    // Pre-eval: this cycle's slave-driven inputs.
    bfm_.drive();
    dut_.eval();

    observe_pre_edge();
    check_invariants();
    if (launched_ && issue_trace_) trace_issue_boundary();

    // Post-eval, pre-edge: the command monitor and the acceptance record.
    bfm_.observe();
    if (!bfm_.error.empty()) fail("Avalon monitor: " + bfm_.error);
    apply_accepted_beats();

    dut_.clk = 1;
    dut_.eval();
    bfm_.post_edge();
    dut_.clk = 0;
    dut_.eval();
    cycle_++;
}

void SmTopHarness::observe_pre_edge() {
    if (dut_.avl_read) avalon_reads_++;
    if (dut_.avl_write) avalon_writes_++;
    settled_cycles_ = machine_quiet() ? settled_cycles_ + 1 : 0;

    // §4.9.1's join, played by the platform (see `step()`'s declaration):
    // `gbar_sync_node` reduced to one SM, on the node's own ranks. The fire
    // is decided on the input rank captured LAST cycle (`rdy_q`), and the
    // grant it stages is driven next cycle (`release_q`), so the pin sees the
    // release two cycles after `gbar_ready_q` first stands — the composed
    // node's count. The arm/re-arm is the node's: grant once when the rank
    // reads ready, and re-arm only once the rank has read ready low again —
    // which the SM guarantees for at least one cycle after every release, so
    // a back-to-back `GBARRIER` cannot swallow the re-arm.
    if (gbar_rdy_q_) {
        if (gbar_armed_) {
            gbar_pending_ = true;
            gbar_armed_ = false;
        }
    } else {
        gbar_armed_ = true;
    }
    gbar_rdy_q_ = dut_.gbar_ready_q != 0;

    if (!panic_.valid) {
        // §4.8.1's two report faces. The issue-side face is checked first
        // because it is the one an EBREAK raises.
        if (dut_.pf_valid_q) {
            panic_.valid = true;
            panic_.face = PanicFace::Issue;
            panic_.warp = dut_.pf_warp_q;
            panic_.cause = dut_.pf_cause_q;
            // NO PC PIN EXISTS on this face. §6.1's PANIC_PC is part of the
            // absent control plane's register map, and `sm_top` exports
            // pf_valid_q / pf_warp_q / pf_cause_q only — so an EBREAK's
            // faulting PC is not observable at this boundary.
            panic_.has_pc = false;
        } else if (dut_.pn_valid) {
            panic_.valid = true;
            panic_.face = PanicFace::Divergence;
            panic_.warp = dut_.pn_warp;
            panic_.cause = dut_.pn_cause;
            panic_.has_pc = true;
            panic_.pc = dut_.pn_pc;
        }
    }
}

// One record cycle of the ISSUE/WRITEBACK boundary stream, read pre-edge.
// Every signal here is either a register standing for the whole cycle
// (`is_valid_q`, `is_bundle_q`, `wb_stall_q`, the clients' `*_q` faces) or a
// grant combinationally derived from such registers (`fx_take` and its
// peers), so the pre-edge read is the cycle's settled value.
//
// The record cycle counts from the launch pulse's step (0), which is where the
// runner's "Total cycles" count starts too; the simulator counts from its own
// tick 1 with no launch handshake, so a comparator anchors the two streams on
// their first ISSUE rather than trusting either origin.
void SmTopHarness::trace_issue_boundary() {
    using gpu_sim::ExecUnit;
    using Writer = gpu_sim::IssueBoundaryTraceWriter;
    const auto& r = *dut_.rootp;
    const uint64_t cycle = cycle_ - launch_cycle_;

    issue_trace_->begin(cycle);
    issue_trace_->begin_cycle(cycle);

    const bool frozen = dut_.wb_stall_q != 0;

    // ISSUE. `dispatch_pkg::dispatch_bundle_t`, MSB first: warp[127:125]
    // pc[124:93] unit[92:90] op[89:80] has_rd[79] rd[78:74] rs1[73:69]
    // rs2[68:64] imm[63:32] active_mask[31:0].
    if (r.sm_top__DOT__u_outer__DOT__u_issue__DOT__is_valid_q && !frozen) {
        const auto& b = r.sm_top__DOT__u_outer__DOT__u_issue__DOT__is_bundle_q;
        issue_trace_->stage_issue(
            bits_of(b, 125, 3), bits_of(b, 93, 32), exec_unit_of(bits_of(b, 90, 3)),
            bits_of(b, 79, 1) != 0, bits_of(b, 74, 5), bits_of(b, 69, 5),
            bits_of(b, 64, 5), bits_of(b, 0, 32));
    }

    // WB. The arbiter's registration indices are the simulator's
    // (`TimingModel`'s add_source order): 0 ALU, 1 MULTIPLY, 2 DIVIDE, 3 SFU,
    // 4 gather file, 5 SMEM unit. `sm_top`'s grant vector `fx_take` is
    // indexed by dispatch_pkg's FIXED_ALU / FIXED_MUL / FIXED_SFU = 0 / 1 / 2.
    if (dut_.gwb_accept) {
        issue_trace_->stage_wb(
            4, ExecUnit::LDST, Writer::WbTier::LDST,
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__wbr_warp_q,
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__wbr_dest_q,
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__wbr_mask_q);
    } else if (dut_.swb_take) {
        issue_trace_->stage_wb(
            5, ExecUnit::LDST, Writer::WbTier::LDST,
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__swb_warp_q,
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__swb_dest_q,
            0xFFFFFFFFu);
    } else if (dut_.fx_take != 0) {
        static constexpr uint32_t kSrcIdx[3] = {0, 1, 3};
        static constexpr ExecUnit kUnit[3] = {ExecUnit::ALU, ExecUnit::MULTIPLY,
                                              ExecUnit::SFU};
        const auto& fx_warp =
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__fx_warp;
        const auto& fx_dest =
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__fx_dest;
        const auto& fx_mask =
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__fx_mask;
        for (unsigned i = 0; i < 3; i++) {
            if (((dut_.fx_take >> i) & 1u) == 0u) continue;
            issue_trace_->stage_wb(kSrcIdx[i], kUnit[i], Writer::WbTier::FIXED,
                                   bits_of(fx_warp, i * 3u, 3),
                                   bits_of(fx_dest, i * 5u, 5),
                                   bits_of(fx_mask, i * 32u, 32));
        }
    } else if (dut_.dv_take) {
        issue_trace_->stage_wb(
            2, ExecUnit::DIVIDE,
            dut_.dv_due_q ? Writer::WbTier::DIV_DUE : Writer::WbTier::DIV_OPP,
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__dv_warp_q,
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__dv_dest_q,
            r.sm_top__DOT__u_outer__DOT__u_issue__DOT__u_wb_arbiter__DOT__dv_mask_q);
    }

    if (frozen) issue_trace_->stage_wb_stall();
    issue_trace_->commit_cycle();
}

// The standing composition invariants, checked on every cycle of every run.
// Each is a spec statement whose violation is a MIS-WIRE rather than a wrong
// answer, so they are cheaper to catch here than in a result comparison.
void SmTopHarness::check_invariants() {
    if (!invariant_error_.empty()) return;

    // §4.2: one redirect channel, two disjoint claimants.
    if (dut_.rdr_alu_valid && dut_.rdr_walk_valid) {
        fail("both redirect claimants asserted on one cycle");
    }
    if ((dut_.rdr_valid != 0) != (dut_.rdr_alu_valid || dut_.rdr_walk_valid)) {
        fail("the merged redirect valid disagrees with its claimants");
    }

    // §4.7: one writeback grant per cycle, and the gather wins tier 1.
    const int grants = static_cast<int>(dut_.gwb_accept) +
                       static_cast<int>(dut_.swb_take) +
                       __builtin_popcount(static_cast<unsigned>(dut_.fx_take)) +
                       static_cast<int>(dut_.dv_take);
    if (grants > 1) fail("the writeback port granted more than one client");
    if (dut_.gwb_valid_q && !dut_.gwb_accept) {
        fail("the gather file presented and did not win tier 1");
    }

    // §4.3/§6.2/§6.5: at most one issue, never from an inactive warp, never on
    // a frozen cycle.
    const uint32_t pop = dut_.hd_pop;
    if ((pop & (pop - 1u)) != 0u) {
        fail("more than one warp popped its buffer in one cycle");
    }
    if ((pop & ~static_cast<uint32_t>(dut_.active_q)) != 0u) {
        fail("an INACTIVE warp issued");
    }
    // `wb_stall_q` is the arbiter's REGISTERED stall: high on the frozen
    // cycle itself, which is the cycle the scheduler holds its issue.
    if (dut_.wb_stall_q && pop != 0u) fail("a warp issued on a frozen cycle");
}

// Each accepted write beat lands in the backing store under its own byte
// enables (§5.6.1: a write burst is four masked whole-line beats, untouched
// beats fully masked). The census the model keeps is cleared every cycle —
// the backing store IS the record, and an unbounded census would grow without
// limit on a long run.
void SmTopHarness::apply_accepted_beats() {
    for (const rtl_tb::AcceptedBeat& beat : bfm_.accepted) {
        if (beat.is_read) continue;
        const uint32_t base = beat.addr + write_beat_ * kBeatBytes;
        for (uint32_t b = 0; b < kBeatBytes; b++) {
            if (((beat.byteenable >> b) & 1u) == 0u) continue;
            const uint32_t word = beat.wdata[b / 4];
            store_->write_byte(base + b,
                              static_cast<uint8_t>(word >> (8u * (b % 4u))));
        }
        write_beat_ = (write_beat_ + 1u) % static_cast<uint32_t>(rtl_tb::kBeats);
    }
    bfm_.accepted.clear();
}

// Every term of §6.5's drain predicate, at this instant.
//
// Three groups. The SM's own status folds say no warp is resident and no
// long-latency structure holds work. The pipeline faces say nothing is in
// flight between issue and the register file — needed because `all_inactive`
// is produced at the ECALL's DISPATCH, several cycles before the last
// arithmetic result commits. The bus terms say the port is quiet: no command
// this cycle and no read job outstanding in the slave. `mem_transport_idle`
// is the SM's own report on the structures behind that port — the write
// buffer above all, which `lsu_idle` excludes — and the slave's job list
// covers what a posted write leaves unobservable inside the SM.
bool SmTopHarness::machine_quiet() const {
    const bool sm_quiet =
        dut_.all_inactive && dut_.lsu_idle && dut_.mem_transport_idle &&
        !dut_.lsu_busy_q &&
        dut_.smem_store_quiescent_q && !dut_.copy_busy_q && dut_.tensor_empty &&
        !dut_.tmem_zero_busy_q && !dut_.any_outstanding_tensor &&
        !dut_.any_outstanding_copy && !dut_.any_outstanding_lsu;
    // `fx_valid` is the fixed units' SELECTED faces (§4.7) — each unit's skid
    // rank on a frozen cycle, its result rank otherwise. A live skid entry
    // exists only on frozen cycles, so on any cycle this machine could be
    // quiescent the selected face is a complete view of what the fixed units
    // still owe the port: an empty face there means both ranks are empty.
    const bool pipe_quiet = !dut_.dp_valid_q && !dut_.cmt_valid_q &&
                            !dut_.gwb_valid_q && !dut_.swb_valid_q &&
                            !dut_.fx_valid && !dut_.dv_valid_q &&
                            !dut_.dv_busy_q && dut_.hd_pop == 0;
    const bool bus_quiet =
        !dut_.avl_read && !dut_.avl_write && bfm_.rd_jobs.empty();
    return sm_quiet && pipe_quiet && bus_quiet;
}

bool SmTopHarness::drained() const {
    return launched_ && settled_cycles_ >= kSettleCycles;
}

RunStatus SmTopHarness::run(uint64_t max_cycles) {
    for (uint64_t i = 0; i < max_cycles; i++) {
        if (panic_.valid) return RunStatus::Panicked;
        if (drained()) return RunStatus::Completed;
        step();
    }
    if (panic_.valid) return RunStatus::Panicked;
    return drained() ? RunStatus::Completed : RunStatus::Timeout;
}

// ===========================================================================
// Observation
// ===========================================================================

std::vector<uint8_t> SmTopHarness::read_mem(uint32_t addr, uint32_t len) const {
    std::vector<uint8_t> out(len);
    if (len != 0) store_->read(addr, out.data(), len);
    return out;
}

uint32_t SmTopHarness::read_mem_word(uint32_t addr) const {
    return store_->read_word(addr);
}

uint32_t SmTopHarness::read_gpr(uint32_t warp, uint32_t reg,
                                uint32_t lane) const {
    if (warp >= kNumWarps || reg >= kNumRegs || lane >= kLanes) {
        throw std::runtime_error("read_gpr index out of range");
    }
    // §7's bank address is the {warp, register_index} concatenation, and x0's
    // row is never written — so reading it returns the block's power-up zero
    // with no special case here either.
    return gprf_bank_[lane][warp * kNumRegs + reg];
}

uint32_t SmTopHarness::read_next_fetch_pc(uint32_t warp) const {
    if (warp >= kNumWarps) throw std::runtime_error("read_next_fetch_pc index out of range");
    return dut_.rootp->sm_top__DOT__u_outer__DOT__u_frontend__DOT__u_fetch__DOT__nxt_q
        [warp];
}

void SmTopHarness::fail(const std::string& why) {
    if (invariant_error_.empty()) {
        invariant_error_ = "cycle " + std::to_string(cycle_) + ": " + why;
    }
}

}  // namespace rtl_harness
