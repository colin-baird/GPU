// tb_cl_core — SMOKE coverage for rtl/core/cl_core.sv, the F2 CL core: the
// soc_csr control plane + load_bridge image window + soc_top + one
// avl_axi3_bridge per (SM, channel), driven EXACTLY AS THE HOST WILL — CSR
// pokes over the ocl AXI4-Lite face, image loads as dma_pcis write bursts,
// results read back from the AXI3 slaves' one shared memory. No bare-port
// driving anywhere: this is the launch surface the fpga runner gets.
//
// Every expectation is hand-derived from §2.1's field layouts, §5.6.2's
// bridge contract, §6.1–§6.6 at soc scope (soc_csr's register map and
// FSMs), and §6.8's shared-address-space model — never the DUT, never the
// simulator. Two real clocks at the deployment 5:9 ratio, as in
// tb/avl_axi3_bridge/.
//
// THE HEADLINE ARM IS THE LIFECYCLE CHAIN: FIVE LAUNCHES ON ONE POWERED-UP
// INSTANCE — the capability no earlier composition has (every prior launch
// path constructs a fresh Verilated instance per launch, and the harnesses
// reject a second launch by contract). The chain is:
//
//   geometry discovery → identity-witness kernel (2 SMs × 2 warps × 32
//   lanes, strap-keyed stores through the splitters and bridges into the
//   one shared store) → the config gates while DONE (a load and a slice-map
//   write both refused with their sticky bits) → CTRL.RESET (quiesce → soc reset
//   → TMEM sweep) with the stickies cleared → the GPR-ZERO WITNESS kernel
//   (stores x17, which launch 1 dirtied to a nonzero witness word in every
//   lane — a zero readback is the §6.3 relaunch sweep working, a witness
//   word is it broken) → RESET → an EBREAK kernel (first-fault latch: SM,
//   PC readout; STATUS.PANIC with DONE) → RESET → the identity kernel
//   again at a fresh base (full recovery).
//
// THE RELAUNCH ARMS cover §6.1.1's START from DONE: a second launch of the
// same image with new arguments and no reset — its GPRs re-swept, its L1
// invalidated (it reads data the host rewrote through the data window after
// the first launch had cached it) — and the refusals around it: START while
// RUNNING and START from PANICKED both set CFG_ERR and change nothing, and a
// changed image still goes through RESET.
//
// THE PANIC-HALT ARM covers §6.8's "a panic on ANY SM halts the whole
// launch": SM 0 faults at once while SM 1 spins in an endless store loop, and
// SM 1's issue pops (read through a Verilator configuration probe, never an
// RTL edit) must stop within the control pipes' round trip of the inhibit
// leaving the CSR, and stay stopped.
//
// THE SECOND CAPABILITY IS THE HBM DATA WINDOW: the host stages a pattern
// into HBM through the dma_pcis data window before a launch, a copy kernel
// moves it, and the host reads the results back THROUGH THE SAME WINDOW —
// the whole point of the path, since on the deployment target there is no
// backdoor into memory. Its refusal arms (misaligned start, a burst spanning
// out of the 16 GB window) check that an illegal command is consumed and
// answered SLVERR rather than corrupting memory or hanging the interconnect.
//
// SMOKE TIER ONLY (rtl/CLAUDE.md's settle-first rule): cl_core opens its
// own exploration window on top of its members'; the directed suites are
// owed at settle. In particular the mux's hold-until-idle semantics (a START
// racing a host burst) get their directed test then — here the window is only
// exercised where the host is meant to use it, before a launch and at DONE.
#include "catch.hpp"

#include "Vcl_core.h"
#include "Vcl_core___024root.h"
#include "verilated.h"

#include "avalon_slave.h"
#include "axi3_planes.h"
#include "axi3_slave.h"
#include "rv32_witness_kernels.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace {

using rtl_tb::Axi3Config;
using rtl_tb::Axi3PortView;
using rtl_tb::Axi3Slave;
using rtl_tb::add;
using rtl_tb::csrrs;
using rtl_tb::ebreak;
using rtl_tb::ecall;
using rtl_tb::identity_body;
using rtl_tb::kTextBase;
using rtl_tb::lw;
using rtl_tb::mul;
using rtl_tb::slli;
using rtl_tb::sw;
using rtl_tb::zero_witness_body;

constexpr uint64_t kSlowPeriod = 18;  // 250 MHz
constexpr uint64_t kFastPeriod = 10;  // 450 MHz

// The elaborated geometry (cl_core defaults; CH_SEL_LSB overridden to 12 so
// ordinary kernels span channels, the soc-harness precedent).
constexpr uint32_t kNumSms = 2;
constexpr uint32_t kNumCh = 4;
constexpr uint32_t kPorts = kNumSms * kNumCh;
constexpr uint32_t kNumWarps = 8;
constexpr uint32_t kLanes = 32;
constexpr uint32_t kImemWords = 8192;
constexpr uint32_t kAxiAddrW = 34;

// soc_top's control-pipe depth (cl_core's LINK_STAGES default): every control
// face crosses LINK_STAGES + 1 ranks each way between the CSR and an SM.
constexpr uint32_t kLinkStages = 2;

// soc_csr's register map.
constexpr uint32_t kCtrl = 0x000;
constexpr uint32_t kStatus = 0x004;
constexpr uint32_t kNumWarpsReg = 0x008;
constexpr uint32_t kStartPc = 0x00C;
constexpr uint32_t kArg0 = 0x020;
constexpr uint32_t kArg1 = 0x024;
constexpr uint32_t kArg2 = 0x028;
constexpr uint32_t kPanicSm = 0x040;
constexpr uint32_t kPanicPc = 0x048;
constexpr uint32_t kPanicCause = 0x04C;
constexpr uint32_t kGbarCycles = 0x064;
constexpr uint32_t kCycleLo = 0x068;
constexpr uint32_t kIdReg = 0x070;
constexpr uint32_t kGeom0 = 0x074;
constexpr uint32_t kGeom1 = 0x078;
constexpr uint32_t kGeom2 = 0x07C;
constexpr uint32_t kSlice0 = 0x100;

constexpr uint32_t kStBusy = 1u << 0;
constexpr uint32_t kStDone = 1u << 1;
constexpr uint32_t kStPanic = 1u << 2;
constexpr uint32_t kStRstPend = 1u << 3;
constexpr uint32_t kStCfgErr = 1u << 5;
constexpr uint32_t kStLoadErr = 1u << 6;
// The readiness input is tied high for this bench, so a quiet STATUS word is
// this bit and nothing else — every "the machine is clean here" check reads
// it back, which is what makes the bit's live path witnessed rather than
// merely present.
constexpr uint32_t kStHbmReady = 1u << 8;

// The load window's split (load_bridge's TL_SEL_BIT).
constexpr uint32_t kSfuWindow = 1u << 20;

// The dma_pcis window split (cl_core's LD_WIN_BIT): above it lies the 16 GB
// HBM data window, whose addresses are RAW physical HBM bytes. This
// elaboration runs SLICE_REMAP=0, so an AXI address IS the SM's own byte
// address and the window and the kernels name the same bytes.
constexpr uint64_t kDataWindow = 1ull << 36;
constexpr uint32_t kWinBeatBytes = 64;
constexpr uint32_t kWinBeatWords = kWinBeatBytes / 4;
// The top of the 16 GB window, for the out-of-window arm.
constexpr uint64_t kWindowTop = 1ull << 34;

// A data-window read's answer.
struct WindowRead {
    uint32_t resp = 0;
    std::vector<uint32_t> words;
};

// The copy kernel the round trip runs: every lane loads its own word from
// ARG0 + gtid*4 and stores it to ARG1 + gtid*4. Assembled from §2.1's field
// layouts, like every other body here.
std::vector<uint32_t> copy_body() {
    return {csrrs(10, rtl_tb::kCsrWarpId), csrrs(11, rtl_tb::kCsrLaneId),
            csrrs(12, rtl_tb::kCsrNumWarps), csrrs(13, rtl_tb::kCsrSmId),
            mul(15, 13, 12), add(15, 15, 10),
            slli(16, 15, 5), add(16, 16, 11), slli(16, 16, 2),
            add(17, 1, 16),      // src = ARG0 + gtid*4
            add(18, 2, 16),      // dst = ARG1 + gtid*4
            lw(19, 17, 0),
            sw(19, 18, 0),
            ecall()};
}

// A conditional branch and a jump, from §2.1's B- and J-type layouts.
uint32_t b_type(int32_t off, uint32_t rs2, uint32_t rs1, uint32_t f3) {
    const uint32_t u = static_cast<uint32_t>(off) & 0x1FFFu;
    return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) | (rs2 << 20) |
           (rs1 << 15) | (f3 << 12) | (((u >> 1) & 0xFu) << 8) |
           (((u >> 11) & 1u) << 7) | 0x63u;
}
uint32_t bne(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, 1);
}
uint32_t jal0(int32_t off) {
    const uint32_t u = static_cast<uint32_t>(off) & 0x1FFFFFu;
    return (((u >> 20) & 1u) << 31) | (((u >> 1) & 0x3FFu) << 21) |
           (((u >> 11) & 1u) << 20) | (((u >> 12) & 0xFFu) << 12) | 0x6Fu;
}
uint32_t addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return rtl_tb::i_type(imm, rs1, 0, rd, 0x13);
}

// The relaunch kernel: the copy body plus a GPR-zero witness. Each lane first
// stores x20 — which this kernel writes only AFTER that store, to the nonzero
// source address — at ARG2 + gtid*4, then copies its word from ARG0 to ARG1.
// A zero witness on a relaunch is the PRELOAD sweep running on the START
// from DONE; the source address there is a relaunch inheriting the previous
// launch's registers.
std::vector<uint32_t> relaunch_body() {
    return {csrrs(10, rtl_tb::kCsrWarpId), csrrs(11, rtl_tb::kCsrLaneId),
            csrrs(12, rtl_tb::kCsrNumWarps), csrrs(13, rtl_tb::kCsrSmId),
            mul(15, 13, 12), add(15, 15, 10),
            slli(16, 15, 5), add(16, 16, 11), slli(16, 16, 2),
            add(17, 1, 16),      // src     = ARG0 + gtid*4
            add(18, 2, 16),      // dst     = ARG1 + gtid*4
            add(21, 3, 16),      // witness = ARG2 + gtid*4
            sw(20, 21, 0),
            lw(19, 17, 0),
            sw(19, 18, 0),
            add(20, 17, 0),      // dirty x20 for the next launch's witness
            ecall()};
}

// The panic-halt kernel, launched with ONE warp per SM: SM 0 counts down 200
// iterations and then executes EBREAK; every other SM spins forever, storing
// an incrementing counter to ARG0 + 4*sm_id — well under way by the time the
// fault lands. Nothing but the panic halt can stop the spinning SMs.
std::vector<uint32_t> spin_body() {
    return {csrrs(13, rtl_tb::kCsrSmId),
            slli(14, 13, 2), add(14, 1, 14),   // slot = ARG0 + 4*sm_id
            bne(13, 0, 20),                    // SM != 0: to the spin loop
            addi(15, 0, 200),                  // SM 0: countdown ...
            addi(15, 15, -1),
            bne(15, 0, -4),
            ebreak(),                          // ... then fault
            addi(20, 20, 1),                   // spin: counter++
            sw(20, 14, 0),
            jal0(-8)};
}

class Bench {
public:
    Vcl_core dut;
    std::map<uint64_t, uint8_t> mem;  // the ONE shared store (§6.8)
    std::array<Axi3PortView, kPorts> view;
    std::vector<std::unique_ptr<Axi3Slave<Axi3PortView>>> slave;

    // Slow-edge samples of the host-face outputs.
    bool ocl_awready_s = false, ocl_wready_s = false, ocl_bvalid_s = false;
    bool ocl_arready_s = false, ocl_rvalid_s = false;
    uint32_t ocl_rdata_s = 0;
    bool ld_awready_s = false, ld_wready_s = false, ld_bvalid_s = false;
    uint32_t ld_bresp_s = 0;
    bool ld_arready_s = false, ld_rvalid_s = false, ld_rlast_s = false;
    uint32_t ld_rresp_s = 0;
    std::array<uint32_t, kWinBeatWords> ld_rdata_s = {};

    Bench() {
        for (uint32_t p = 0; p < kPorts; p++) {
            Axi3Config cfg;
            cfg.seed = 0xF2C0DEu + p * 0x1D3u;
            cfg.ready_pct = 15;
            // Deterministic per-port latency skew — the splitter-reorder
            // gate condition (uniform latencies would leave the reorder
            // cores dead in every composed run).
            cfg.rd_latency = 2 + static_cast<int>(p) * 2;
            cfg.rd_gap_pct = 10;
            cfg.b_latency = 2 + static_cast<int>(p);
            // Port 0 is the one the host data window shares with SM 0
            // channel 0 through `hbm_port_mux`: its monitor takes the
            // two-master ID rule (one ID at a time, changing only at zero
            // outstanding) and the AXI3 burst shapes the window's chopper
            // emits. The other seven stay strict.
            cfg.muxed_port = (p == 0);
            slave.push_back(std::make_unique<Axi3Slave<Axi3PortView>>(
                view[p], cfg, mem));
            slave[p]->quiesce_inputs();
        }
        quiesce_host();
        push_planes();
        // The memory model behind the AXI3 planes needs no initialization, so
        // the readiness input stands high for the whole run. A Verilated input
        // defaults to 0, which would refuse every CTRL.START.
        dut.hbm_ready = 1;
        dut.rst_n = 0;
        dut.axi_rst_n = 0;
        dut.clk = 0;
        dut.axi_clk = 0;
        dut.eval();
        for (int i = 0; i < 8 * static_cast<int>(kSlowPeriod); i++) tick(false);
        dut.rst_n = 1;
        dut.axi_rst_n = 1;
        dut.eval();
    }

    void quiesce_host() {
        dut.ocl_awvalid = 0;
        dut.ocl_awaddr = 0;
        dut.ocl_wvalid = 0;
        dut.ocl_wdata = 0;
        dut.ocl_wstrb = 0xF;
        dut.ocl_bready = 0;
        dut.ocl_arvalid = 0;
        dut.ocl_araddr = 0;
        dut.ocl_rready = 0;
        dut.ld_awvalid = 0;
        dut.ld_awaddr = 0;
        dut.ld_awlen = 0;
        dut.ld_awsize = 6;   // 64-byte beats
        dut.ld_awburst = 1;  // INCR
        dut.ld_awid = 0x2A;
        dut.ld_wvalid = 0;
        for (int w = 0; w < 16; w++) dut.ld_wdata[w] = 0;
        dut.ld_wstrb = 0;
        dut.ld_wlast = 0;
        dut.ld_bready = 0;
        dut.ld_arvalid = 0;
        dut.ld_araddr = 0;
        dut.ld_arlen = 0;
        dut.ld_arsize = 6;
        dut.ld_arburst = 1;
        dut.ld_arid = 0;
        dut.ld_rready = 0;
    }

    // ---- the two-clock tick (the tb/avl_axi3_bridge/ discipline) ----------
    void tick(bool live = true) {
        t_++;
        const bool slow_new = (t_ % kSlowPeriod) < (kSlowPeriod / 2);
        const bool fast_new = (t_ % kFastPeriod) < (kFastPeriod / 2);
        const bool slow_rise = slow_new && !slow_q_;
        const bool fast_rise = fast_new && !fast_q_;

        if (live && fast_rise) {
            pull_planes();
            for (uint32_t p = 0; p < kPorts; p++) slave[p]->drive();
            push_planes();
        }
        dut.eval();

        if (live && slow_rise) sample_slow();
        if (live && fast_rise) {
            pull_planes();
            for (uint32_t p = 0; p < kPorts; p++) {
                slave[p]->observe();
                if (!slave[p]->error.empty()) {
                    FAIL("port " + std::to_string(p) + ": " + slave[p]->error);
                }
            }
        }

        dut.clk = slow_new ? 1 : 0;
        dut.axi_clk = fast_new ? 1 : 0;
        slow_q_ = slow_new;
        fast_q_ = fast_new;
        dut.eval();

        if (live && fast_rise) {
            for (uint32_t p = 0; p < kPorts; p++) slave[p]->post_edge();
        }
    }

    void slow_cycle() {
        const uint64_t start = t_;
        while (true) {
            const uint64_t before = t_ % kSlowPeriod;
            tick();
            if (before == kSlowPeriod - 1) break;
            REQUIRE(t_ - start < 4 * kSlowPeriod);
        }
    }

    // The panic-halt observables (cl_core_probe.vlt), sampled at every slow
    // edge: the CSR's issue inhibit and SM 1's issue pops, both at the CSR
    // end of the control pipes. `halt_cycle` is the first slow cycle the
    // inhibit stood; pops are counted before it and, separately, from
    // `kHaltWindow` cycles after it — the latest cycle by which a pop issued
    // before the inhibit reached SM 1 can have travelled back.
    static constexpr uint64_t kHaltWindow = 2 * (kLinkStages + 1);
    uint64_t slow_count = 0;
    bool halt_seen = false;
    uint64_t halt_cycle = 0;
    uint64_t sm1_pops_before = 0;
    uint64_t sm1_pops_late = 0;

    void sample_probes() {
        slow_count++;
        const bool inhibit =
            dut.rootp->cl_core__DOT__panic_issue_inhibit != 0;
        const uint32_t sm1_pop =
            (static_cast<uint32_t>(dut.rootp->cl_core__DOT__hd_pop) >>
             kNumWarps) & ((1u << kNumWarps) - 1u);
        if (inhibit && !halt_seen) {
            halt_seen = true;
            halt_cycle = slow_count;
        }
        const uint32_t n = static_cast<uint32_t>(__builtin_popcount(sm1_pop));
        if (!halt_seen) {
            sm1_pops_before += n;
        } else if (slow_count >= halt_cycle + kHaltWindow) {
            sm1_pops_late += n;
        }
    }

    void sample_slow() {
        sample_probes();
        ocl_awready_s = dut.ocl_awready != 0;
        ocl_wready_s = dut.ocl_wready != 0;
        ocl_bvalid_s = dut.ocl_bvalid != 0;
        ocl_arready_s = dut.ocl_arready != 0;
        ocl_rvalid_s = dut.ocl_rvalid != 0;
        ocl_rdata_s = dut.ocl_rdata;
        ld_awready_s = dut.ld_awready != 0;
        ld_wready_s = dut.ld_wready != 0;
        ld_bvalid_s = dut.ld_bvalid != 0;
        ld_bresp_s = dut.ld_bresp;
        ld_arready_s = dut.ld_arready != 0;
        ld_rvalid_s = dut.ld_rvalid != 0;
        ld_rlast_s = dut.ld_rlast != 0;
        ld_rresp_s = dut.ld_rresp;
        for (uint32_t w = 0; w < kWinBeatWords; w++) ld_rdata_s[w] = dut.ld_rdata[w];
    }

    // ---- the plane <-> view copies (`axi3_planes.h`, shared with the
    // CL-core harness — the packed-plane bit order is stated once) ----------
    void pull_planes() { rtl_tb::pull_axi3_planes(dut, view, kAxiAddrW); }

    void push_planes() { rtl_tb::push_axi3_planes(dut, view); }

    // ---- the host: blocking AXI-Lite / load-window operations -------------
    uint32_t csr_read(uint32_t addr) {
        dut.ocl_arvalid = 1;
        dut.ocl_araddr = addr & 0xFFFu;
        for (int g = 0; g < 200; g++) {
            slow_cycle();
            if (ocl_arready_s) break;
            REQUIRE(g < 199);
        }
        dut.ocl_arvalid = 0;
        dut.ocl_rready = 1;
        uint32_t val = 0;
        for (int g = 0; g < 200; g++) {
            slow_cycle();
            if (ocl_rvalid_s) {
                val = ocl_rdata_s;
                break;
            }
            REQUIRE(g < 199);
        }
        dut.ocl_rready = 0;
        return val;
    }

    void csr_write(uint32_t addr, uint32_t data) {
        dut.ocl_awvalid = 1;
        dut.ocl_awaddr = addr & 0xFFFu;
        dut.ocl_wvalid = 1;
        dut.ocl_wdata = data;
        bool aw_done = false;
        bool w_done = false;
        for (int g = 0; g < 400 && !(aw_done && w_done); g++) {
            slow_cycle();
            if (!aw_done && ocl_awready_s) {
                aw_done = true;
                dut.ocl_awvalid = 0;
            }
            if (!w_done && ocl_wready_s) {
                w_done = true;
                dut.ocl_wvalid = 0;
            }
            REQUIRE(g < 399);
        }
        dut.ocl_bready = 1;
        for (int g = 0; g < 200; g++) {
            slow_cycle();
            if (ocl_bvalid_s) break;
            REQUIRE(g < 199);
        }
        dut.ocl_bready = 0;
    }

    // One load-window write burst (<= 256 beats). Returns the BRESP code.
    uint32_t load_burst(uint32_t window_addr, const std::vector<uint32_t>& words) {
        const uint32_t beats =
            static_cast<uint32_t>((words.size() + 15) / 16);
        REQUIRE(beats >= 1);
        REQUIRE(beats <= 256);
        dut.ld_awvalid = 1;
        dut.ld_awaddr = window_addr;
        dut.ld_awlen = static_cast<uint8_t>(beats - 1);
        for (int g = 0; g < 400; g++) {
            slow_cycle();
            if (ld_awready_s) break;
            REQUIRE(g < 399);
        }
        dut.ld_awvalid = 0;

        for (uint32_t b = 0; b < beats; b++) {
            uint64_t strb = 0;
            for (uint32_t w = 0; w < 16; w++) {
                const std::size_t i = static_cast<std::size_t>(b) * 16 + w;
                const uint32_t word =
                    (i < words.size()) ? words[i] : 0;
                dut.ld_wdata[w] = word;
                if (i < words.size()) {
                    strb |= 0xFull << (w * 4);
                }
            }
            dut.ld_wstrb = strb;
            dut.ld_wlast = (b == beats - 1) ? 1 : 0;
            dut.ld_wvalid = 1;
            for (int g = 0; g < 800; g++) {
                slow_cycle();
                if (ld_wready_s) break;
                REQUIRE(g < 799);
            }
        }
        dut.ld_wvalid = 0;
        dut.ld_wlast = 0;
        dut.ld_wstrb = 0;

        dut.ld_bready = 1;
        uint32_t resp = 0;
        for (int g = 0; g < 800; g++) {
            slow_cycle();
            if (ld_bvalid_s) {
                resp = ld_bresp_s;
                break;
            }
            REQUIRE(g < 799);
        }
        dut.ld_bready = 0;
        return resp;
    }

    // ---- the host: blocking HBM data-window bursts ------------------------
    //
    // The path the deployment host uses to stage inputs and extract results:
    // dma_pcis bursts above the window bit, carrying raw physical HBM
    // addresses. `addr34` must be 64-byte aligned; a word count that does not
    // fill the last beat travels under partial WSTRB, exactly as a host's
    // would.
    uint32_t data_write_burst(uint64_t addr34, const std::vector<uint32_t>& words) {
        const uint32_t beats = static_cast<uint32_t>(
            (words.size() + kWinBeatWords - 1) / kWinBeatWords);
        REQUIRE(beats >= 1);
        REQUIRE(beats <= 256);
        dut.ld_awvalid = 1;
        dut.ld_awaddr = kDataWindow | addr34;
        dut.ld_awlen = static_cast<uint8_t>(beats - 1);
        for (int g = 0; g < 400; g++) {
            slow_cycle();
            if (ld_awready_s) break;
            REQUIRE(g < 399);
        }
        dut.ld_awvalid = 0;
        dut.ld_awaddr = 0;

        for (uint32_t b = 0; b < beats; b++) {
            uint64_t strb = 0;
            for (uint32_t w = 0; w < kWinBeatWords; w++) {
                const std::size_t i =
                    static_cast<std::size_t>(b) * kWinBeatWords + w;
                dut.ld_wdata[w] = (i < words.size()) ? words[i] : 0;
                if (i < words.size()) strb |= 0xFull << (w * 4);
            }
            dut.ld_wstrb = strb;
            dut.ld_wlast = (b == beats - 1) ? 1 : 0;
            dut.ld_wvalid = 1;
            for (int g = 0; g < 4000; g++) {
                slow_cycle();
                if (ld_wready_s) break;
                REQUIRE(g < 3999);
            }
        }
        dut.ld_wvalid = 0;
        dut.ld_wlast = 0;
        dut.ld_wstrb = 0;

        dut.ld_bready = 1;
        uint32_t resp = 0;
        for (int g = 0; g < 4000; g++) {
            slow_cycle();
            if (ld_bvalid_s) {
                resp = ld_bresp_s;
                break;
            }
            REQUIRE(g < 3999);
        }
        dut.ld_bready = 0;
        return resp;
    }

    WindowRead data_read_burst(uint64_t addr34, uint32_t nwords) {
        const uint32_t beats = (nwords + kWinBeatWords - 1) / kWinBeatWords;
        REQUIRE(beats >= 1);
        REQUIRE(beats <= 256);
        dut.ld_arvalid = 1;
        dut.ld_araddr = kDataWindow | addr34;
        dut.ld_arlen = static_cast<uint8_t>(beats - 1);
        for (int g = 0; g < 400; g++) {
            slow_cycle();
            if (ld_arready_s) break;
            REQUIRE(g < 399);
        }
        dut.ld_arvalid = 0;
        dut.ld_araddr = 0;

        WindowRead out;
        out.words.reserve(static_cast<std::size_t>(beats) * kWinBeatWords);
        dut.ld_rready = 1;
        uint32_t taken = 0;
        for (int g = 0; g < 8000 && taken < beats; g++) {
            slow_cycle();
            if (!ld_rvalid_s) {
                REQUIRE(g < 7999);
                continue;
            }
            for (uint32_t w = 0; w < kWinBeatWords; w++) {
                out.words.push_back(ld_rdata_s[w]);
            }
            if (ld_rresp_s > out.resp) out.resp = ld_rresp_s;
            taken++;
            REQUIRE(ld_rlast_s == (taken == beats));
        }
        dut.ld_rready = 0;
        REQUIRE(taken == beats);
        out.words.resize(nwords);
        return out;
    }

    // Poll STATUS until the wanted bits are set (and BUSY behaves).
    uint32_t poll_status_until(uint32_t bits, int max_polls = 4000) {
        uint32_t st = 0;
        for (int g = 0; g < max_polls; g++) {
            st = csr_read(kStatus);
            if ((st & bits) == bits) return st;
        }
        FAIL("STATUS never reached 0x" << std::hex << bits << ", last 0x" << st);
        return st;
    }

    uint32_t read_mem_word(uint64_t addr) const {
        uint32_t v = 0;
        for (uint32_t b = 0; b < 4; b++) {
            const auto it = mem.find(addr + b);
            const uint8_t x = (it != mem.end()) ? it->second : 0;
            v |= static_cast<uint32_t>(x) << (8 * b);
        }
        return v;
    }

    // A full host launch: configure, START, wait DONE.
    void run_kernel(uint32_t num_warps, uint32_t arg0, uint32_t arg1 = 0) {
        csr_write(kNumWarpsReg, num_warps);
        csr_write(kStartPc, kTextBase);
        csr_write(kArg0, arg0);
        csr_write(kArg1, arg1);
        csr_write(kCtrl, 1);   // START
        const uint32_t st = poll_status_until(kStDone);
        REQUIRE((st & kStPanic) == 0);
        REQUIRE((st & kStBusy) == 0);
    }

    // A relaunch-kernel launch from wherever the machine stands (IDLE or
    // DONE): configure, START, wait DONE. From DONE the START is taken only
    // after STATUS.DONE has been seen to fall, so a stale DONE cannot pass.
    void run_relaunch_kernel(uint32_t src, uint32_t dst, uint32_t wit) {
        csr_write(kNumWarpsReg, 2);
        csr_write(kStartPc, kTextBase);
        csr_write(kArg0, src);
        csr_write(kArg1, dst);
        csr_write(kArg2, wit);
        csr_write(kCtrl, 1);   // START
        const uint32_t st = csr_read(kStatus);
        REQUIRE((st & (kStDone | kStRstPend | kStCfgErr)) == 0u);
        REQUIRE((st & kStBusy) != 0u);
        const uint32_t done = poll_status_until(kStDone);
        REQUIRE((done & (kStPanic | kStBusy | kStCfgErr | kStRstPend)) == 0u);
    }

    // CTRL.RESET and wait for the sequence (quiesce → reset → sweep) to
    // finish.
    void host_reset() {
        csr_write(kCtrl, 2);
        for (int g = 0; g < 4000; g++) {
            const uint32_t st = csr_read(kStatus);
            if ((st & (kStRstPend | kStBusy | kStDone | kStPanic)) == 0) return;
        }
        FAIL("reset sequence never completed");
    }

    void check_identity_words(uint32_t base, uint32_t warps) const {
        for (uint32_t s = 0; s < kNumSms; s++) {
            for (uint32_t w = 0; w < warps; w++) {
                for (uint32_t lane = 0; lane < kLanes; lane++) {
                    const uint32_t gtid = ((s * warps + w) * kLanes) + lane;
                    const uint32_t expect =
                        (kNumSms << 24) | (s << 16) | (w << 8) | lane;
                    INFO("sm " << s << " warp " << w << " lane " << lane);
                    REQUIRE(read_mem_word(base + gtid * 4) == expect);
                }
            }
        }
    }

private:
    uint64_t t_ = 0;
    bool slow_q_ = false;
    bool fast_q_ = false;
};

}  // namespace

TEST_CASE("cl_core: the host lifecycle chain — five launches on one "
          "powered-up instance") {
    Bench b;

    // ---- geometry discovery (the host's refusal guard's data source) ------
    REQUIRE(b.csr_read(kIdReg) == 0x46324743u);   // "F2GC"
    const uint32_t geom0 = b.csr_read(kGeom0);
    REQUIRE((geom0 & 0xFFu) == kNumSms);
    REQUIRE(((geom0 >> 8) & 0xFFu) == kNumWarps);
    REQUIRE(((geom0 >> 16) & 0xFFu) == kNumCh);
    REQUIRE(((geom0 >> 24) & 0xFFu) == kLanes);
    REQUIRE(b.csr_read(kGeom1) == kImemWords);
    REQUIRE(b.csr_read(kGeom2) == 8192u);
    REQUIRE(b.csr_read(kStatus) == kStHbmReady);

    // ---- launch 1: the identity witness -----------------------------------
    // The SFU sub-window is driven too (no architectural readback exists
    // without an SFU kernel — the write path's decode and OKAY are what
    // this line checks).
    constexpr uint32_t kBase1 = 0x20000;
    constexpr uint32_t kWarps = 2;
    REQUIRE(b.load_burst(kSfuWindow, {1, 2, 3, 4}) == 0u);
    REQUIRE(b.load_burst(kTextBase, identity_body()) == 0u);
    b.run_kernel(kWarps, kBase1);
    b.check_identity_words(kBase1, kWarps);
    REQUIRE(b.csr_read(kCycleLo) > 0u);
    REQUIRE(b.csr_read(kGbarCycles) == 0u);   // no grid barrier in the kernel

    // ---- the config gates while DONE (not IDLE) ---------------------------
    // An image load is consumed but discarded with SLVERR + the sticky
    // LOAD_ERR; a slice-map write is refused with the sticky CFG_ERR (both
    // stay IDLE-only — a changed image or map rides a reset); neither
    // disturbs DONE.
    REQUIRE(b.load_burst(kTextBase, {ebreak()}) == 2u);   // SLVERR
    b.csr_write(kSlice0, 1);                               // slice write in DONE
    uint32_t st = b.csr_read(kStatus);
    REQUIRE((st & kStDone) != 0);
    REQUIRE((st & kStLoadErr) != 0);
    REQUIRE((st & kStCfgErr) != 0);

    // ---- RESET: quiesce → soc reset → TMEM sweep; stickies clear ----------
    b.host_reset();
    REQUIRE(b.csr_read(kStatus) == kStHbmReady);

    // The image survived the reset (§6.6: IMEM persists): launch 2 runs the
    // GPR-ZERO WITNESS without reloading anything but the program under
    // test. x17 held a nonzero witness word in every launched lane of
    // launch 1; the §6.3 relaunch sweep must have zeroed it.
    constexpr uint32_t kBase2 = 0x30000;
    REQUIRE(b.load_burst(kTextBase, zero_witness_body()) == 0u);
    b.run_kernel(kWarps, kBase2);
    for (uint32_t g = 0; g < kNumSms * kWarps * kLanes; g++) {
        INFO("gtid " << g);
        REQUIRE(b.read_mem_word(kBase2 + g * 4) == 0u);
    }

    // ---- launch 3: the panic path -----------------------------------------
    b.host_reset();
    REQUIRE(b.load_burst(kTextBase, {ebreak()}) == 0u);
    b.csr_write(kNumWarpsReg, kWarps);
    b.csr_write(kStartPc, kTextBase);
    b.csr_write(kCtrl, 1);
    st = b.poll_status_until(kStDone | kStPanic);
    REQUIRE((st & kStBusy) == 0);
    REQUIRE(b.csr_read(kPanicSm) == 0u);        // first fault, lowest SM
    // An EBREAK reports on the issue-side fault face (pf_*), which carries
    // warp + cause but NO PC — PANIC_PC is defined only for the walk-panic
    // face (pn_*) and reads 0 here (the export gap is logged in
    // UNTESTED.md). The cause is r31's software-defined value (§4.8.3),
    // which the relaunch sweep zeroed — a third zero-sweep witness.
    REQUIRE(b.csr_read(kPanicPc) == 0u);
    REQUIRE(b.csr_read(kPanicCause) == 0u);

    // ---- recovery: RESET, reload, run the identity kernel again -----------
    b.host_reset();
    REQUIRE(b.csr_read(kStatus) == kStHbmReady);
    constexpr uint32_t kBase3 = 0x40000;
    REQUIRE(b.load_burst(kTextBase, identity_body()) == 0u);
    b.run_kernel(kWarps, kBase3);
    b.check_identity_words(kBase3, kWarps);

    // The whole chain ends quiet: no AXI error latched anywhere, and every
    // port's monitor stayed clean throughout (checked per fast cycle).
    REQUIRE((b.csr_read(kStatus) & ~kStDone) == kStHbmReady);
}

TEST_CASE("cl_core: the HBM data window — host stages, kernel copies, host "
          "extracts") {
    Bench b;

    // 2 KB of pattern staged through the data window BEFORE the launch, from
    // a 64-byte-aligned but NOT 512-aligned base — the shape that makes the
    // burst chopper's every arm run: one 32-beat dma burst becomes FIVE AXI3
    // sub-bursts (448 B to the first 512-byte boundary = 14 beats, three
    // full 16-beat sub-bursts, and a 2-beat tail), so the retirement walk
    // (address advance, remaining-beat decrement, re-entering the command
    // state) and the short first/last sub-burst shapes are all exercised, on
    // this write and again on the read-backs below. A 512-aligned 512-byte
    // burst would cover none of that — it is exactly one sub-burst.
    constexpr uint64_t kSrc = 0x50040;
    constexpr uint64_t kDst = 0x51040;
    constexpr uint32_t kWarps = 8;
    constexpr uint32_t kWords = kNumSms * kWarps * kLanes;   // 512 = 2 KB
    std::vector<uint32_t> pattern(kWords);
    for (uint32_t i = 0; i < kWords; i++) {
        pattern[i] = 0xC0DE0000u | (i * 7u + 1u);
    }
    REQUIRE(b.data_write_burst(kSrc, pattern) == 0u);

    // The window and the model-shared view name the same bytes: with
    // SLICE_REMAP=0 the raw HBM address IS the SM byte address, which is what
    // makes the kernel below able to read what the host just wrote.
    for (uint32_t i = 0; i < kWords; i++) {
        INFO("word " << i);
        REQUIRE(b.read_mem_word(static_cast<uint32_t>(kSrc) + i * 4) == pattern[i]);
    }

    // The kernel copies src → dst, one word per lane. The launch is
    // hand-rolled rather than run_kernel() so the window can be poked WHILE
    // the machine is busy, between START and the DONE poll.
    REQUIRE(b.load_burst(kTextBase, copy_body()) == 0u);
    b.csr_write(kNumWarpsReg, kWarps);
    b.csr_write(kStartPc, kTextBase);
    b.csr_write(kArg0, static_cast<uint32_t>(kSrc));
    b.csr_write(kArg1, static_cast<uint32_t>(kDst));
    b.csr_write(kCtrl, 1);   // START

    // While the machine runs, the ADMISSION screen is the sole hardware
    // enforcement of §6.7's exclusive-access rule (the port mux's grant is
    // deliberately drain-driven and checks no policy): a data-window command
    // presented now is consumed, answered SLVERR, and reaches no memory.
    constexpr uint64_t kScratch = 0x70000;
    const uint32_t st_busy = b.csr_read(kStatus);
    REQUIRE((st_busy & kStBusy) != 0u);   // the 512-lane copy far outlives the poke
    REQUIRE(b.data_write_burst(kScratch, {0xDEADBEEFu}) == 2u);
    REQUIRE(b.read_mem_word(static_cast<uint32_t>(kScratch)) == 0u);

    const uint32_t st_done = b.poll_status_until(kStDone);
    REQUIRE((st_done & kStPanic) == 0u);
    REQUIRE((st_done & kStBusy) == 0u);

    // Extraction over the window, issued as soon as the launch reports DONE:
    // `host_allow` covers DONE precisely so results can be read back before
    // any reset, and the mux hands the port over now that the SM's bridge is
    // idle.
    const WindowRead got = b.data_read_burst(kDst, kWords);
    REQUIRE(got.resp == 0u);
    REQUIRE(got.words.size() == kWords);
    for (uint32_t i = 0; i < kWords; i++) {
        INFO("word " << i);
        REQUIRE(got.words[i] == pattern[i]);
    }

    // A window read agrees with the shared-map peek, byte for byte — the two
    // views of one memory, one through the hardware path and one around it.
    const WindowRead src_back = b.data_read_burst(kSrc, kWords);
    REQUIRE(src_back.resp == 0u);
    for (uint32_t i = 0; i < kWords; i++) {
        INFO("word " << i);
        REQUIRE(src_back.words[i] ==
                b.read_mem_word(static_cast<uint32_t>(kSrc) + i * 4));
    }

    REQUIRE((b.csr_read(kStatus) & ~kStDone) == kStHbmReady);
}

TEST_CASE("cl_core: the data window refuses what it cannot honour") {
    Bench b;

    // Misaligned: the window's only beat width is 64 bytes, so a start that
    // is not 64-byte aligned cannot be chopped into whole AXI beats. The
    // burst is consumed (AXI forbids refusing mid-protocol) and answered
    // SLVERR.
    REQUIRE(b.data_write_burst(0x50004, {1, 2, 3, 4}) == 2u);

    // Spanning out of the 16 GB window: the last 64 bytes of the map, with a
    // second beat that would carry past the top.
    REQUIRE(b.data_write_burst(kWindowTop - kWinBeatBytes,
                               std::vector<uint32_t>(2 * kWinBeatWords, 0xAAu))
            == 2u);

    // A refused read is answered with the right number of beats and SLVERR,
    // so the host interconnect never hangs on it.
    const WindowRead bad = b.data_read_burst(0x50020, kWinBeatWords);
    REQUIRE(bad.resp == 2u);

    // Nothing reached memory and nothing latched: the machine is still IDLE
    // and the sticky bits are clear (an illegal window op is not a LOAD_ERR —
    // that bit belongs to the image window).
    REQUIRE(b.read_mem_word(0x50000) == 0u);
    REQUIRE(b.csr_read(kStatus) == kStHbmReady);

    // The image window still behaves beside it, on the same widened face.
    REQUIRE(b.load_burst(kTextBase, identity_body()) == 0u);
    b.run_kernel(2, 0x60000);
    b.check_identity_words(0x60000, 2);
}

TEST_CASE("cl_core: START from DONE relaunches the same image — new "
          "arguments, re-swept GPRs, an invalidated L1, no reset") {
    Bench b;

    constexpr uint32_t kWarps = 2;
    constexpr uint32_t kWords = kNumSms * kWarps * kLanes;   // 128 lanes
    constexpr uint64_t kSrc = 0x50000;
    constexpr uint32_t kDst1 = 0x52000;
    constexpr uint32_t kDst2 = 0x54000;
    constexpr uint32_t kWit1 = 0x56000;
    constexpr uint32_t kWit2 = 0x58000;

    std::vector<uint32_t> first(kWords);
    std::vector<uint32_t> second(kWords);
    for (uint32_t i = 0; i < kWords; i++) {
        first[i] = 0xA1000000u | i;
        second[i] = 0xB2000000u | (i * 3u);
    }

    // ---- launch 1, from IDLE ----------------------------------------------
    REQUIRE(b.data_write_burst(kSrc, first) == 0u);
    REQUIRE(b.load_burst(kTextBase, relaunch_body()) == 0u);
    b.run_relaunch_kernel(static_cast<uint32_t>(kSrc), kDst1, kWit1);
    for (uint32_t i = 0; i < kWords; i++) {
        INFO("word " << i);
        REQUIRE(b.read_mem_word(kDst1 + i * 4) == first[i]);
        REQUIRE(b.read_mem_word(kWit1 + i * 4) == 0u);
    }

    // ---- the host rewrites the source while the machine sits in DONE ------
    // Launch 1 left every source line valid in its SM's L1 (loads allocate;
    // the stores went around the cache to other lines). The data window is
    // legal in DONE, and it writes HBM, not the L1.
    REQUIRE(b.data_write_burst(kSrc, second) == 0u);

    // ---- launch 2: START from DONE, no CTRL.RESET anywhere ----------------
    // The launch registers are writable in DONE; the START is taken (BUSY,
    // no CFG_ERR, no RESET_PENDING — the reset sequence never ran). The copy
    // must deliver the REWRITTEN words: a stale L1 would hand back launch 1's.
    // The witness must read zero: launch 1 left x20 holding its source
    // address in every lane, so only the relaunch's own PRELOAD sweep clears
    // it.
    b.run_relaunch_kernel(static_cast<uint32_t>(kSrc), kDst2, kWit2);
    for (uint32_t i = 0; i < kWords; i++) {
        INFO("word " << i);
        REQUIRE(b.read_mem_word(kDst2 + i * 4) == second[i]);
        REQUIRE(b.read_mem_word(kWit2 + i * 4) == 0u);
    }
    // Launch 1's results are untouched — launch 2 honoured its own ARG1.
    for (uint32_t i = 0; i < kWords; i++) {
        INFO("word " << i);
        REQUIRE(b.read_mem_word(kDst1 + i * 4) == first[i]);
    }
    REQUIRE(b.csr_read(kCycleLo) > 0u);
    REQUIRE((b.csr_read(kStatus) & ~kStDone) == kStHbmReady);

    // ---- a changed image still goes through RESET -------------------------
    // The image window stays IDLE-only: from DONE the load is refused, and
    // the host resets (the image persists, §6.6) before loading the new one.
    REQUIRE(b.load_burst(kTextBase, identity_body()) == 2u);   // SLVERR
    REQUIRE((b.csr_read(kStatus) & kStLoadErr) != 0u);
    b.host_reset();
    REQUIRE(b.csr_read(kStatus) == kStHbmReady);
    constexpr uint32_t kBase = 0x60000;
    REQUIRE(b.load_burst(kTextBase, identity_body()) == 0u);
    b.run_kernel(kWarps, kBase);
    b.check_identity_words(kBase, kWarps);
    REQUIRE((b.csr_read(kStatus) & ~kStDone) == kStHbmReady);
}

TEST_CASE("cl_core: START is refused while RUNNING and from PANICKED") {
    Bench b;

    // ---- START while RUNNING: CFG_ERR, and the running kernel is unharmed --
    constexpr uint32_t kWarps = 8;
    constexpr uint32_t kWords = kNumSms * kWarps * kLanes;
    constexpr uint64_t kSrc = 0x50040;
    constexpr uint32_t kDst = 0x52040;
    std::vector<uint32_t> pattern(kWords);
    for (uint32_t i = 0; i < kWords; i++) pattern[i] = 0x5EED0000u | i;
    REQUIRE(b.data_write_burst(kSrc, pattern) == 0u);
    REQUIRE(b.load_burst(kTextBase, copy_body()) == 0u);
    b.csr_write(kNumWarpsReg, kWarps);
    b.csr_write(kStartPc, kTextBase);
    b.csr_write(kArg0, static_cast<uint32_t>(kSrc));
    b.csr_write(kArg1, kDst);
    b.csr_write(kCtrl, 1);   // START
    REQUIRE((b.csr_read(kStatus) & kStBusy) != 0u);
    b.csr_write(kCtrl, 1);   // a second START while the first runs
    uint32_t st = b.csr_read(kStatus);
    REQUIRE((st & kStCfgErr) != 0u);
    st = b.poll_status_until(kStDone);
    REQUIRE((st & kStPanic) == 0u);
    for (uint32_t i = 0; i < kWords; i++) {
        INFO("word " << i);
        REQUIRE(b.read_mem_word(kDst + i * 4) == pattern[i]);
    }
    b.host_reset();   // clears the sticky CFG_ERR
    REQUIRE(b.csr_read(kStatus) == kStHbmReady);

    // ---- START from PANICKED: CFG_ERR, the machine stays PANICKED ----------
    REQUIRE(b.load_burst(kTextBase, {ebreak()}) == 0u);
    b.csr_write(kNumWarpsReg, 2);
    b.csr_write(kStartPc, kTextBase);
    b.csr_write(kCtrl, 1);
    st = b.poll_status_until(kStDone | kStPanic);
    REQUIRE((st & kStCfgErr) == 0u);
    b.csr_write(kCtrl, 1);   // relaunch attempt with the panic latched
    st = b.csr_read(kStatus);
    REQUIRE((st & kStCfgErr) != 0u);
    REQUIRE((st & (kStDone | kStPanic)) == (kStDone | kStPanic));
    REQUIRE((st & kStBusy) == 0u);
    // The launch registers are not writable from PANICKED either.
    const uint32_t arg0_before = b.csr_read(kArg0);
    b.csr_write(kArg0, arg0_before ^ 0x1234u);
    REQUIRE(b.csr_read(kArg0) == arg0_before);

    // ---- recovery goes through RESET --------------------------------------
    b.host_reset();
    REQUIRE(b.csr_read(kStatus) == kStHbmReady);
    REQUIRE(b.load_burst(kTextBase, identity_body()) == 0u);
    b.run_kernel(2, 0x60000);
    b.check_identity_words(0x60000, 2);
}

TEST_CASE("cl_core: a panic on one SM halts issue on the others") {
    Bench b;

    // One warp per SM: SM 0 faults after a short countdown, SM 1 spins in an
    // endless store loop that only the §6.8 halt can stop.
    constexpr uint32_t kSlots = 0x50000;
    REQUIRE(b.load_burst(kTextBase, spin_body()) == 0u);
    b.csr_write(kNumWarpsReg, 1);
    b.csr_write(kStartPc, kTextBase);
    b.csr_write(kArg0, kSlots);
    b.csr_write(kCtrl, 1);
    const uint32_t st = b.poll_status_until(kStDone | kStPanic);
    REQUIRE((st & kStBusy) == 0u);
    REQUIRE(b.csr_read(kPanicSm) == 0u);

    // The inhibit rose when the CSR entered PANICKED, and SM 1 had been
    // issuing until then — it was mid-kernel when the fault landed.
    REQUIRE(b.halt_seen);
    REQUIRE(b.sm1_pops_before > 0u);

    // Long after the halt: not one SM 1 pop at the CSR end past the control
    // pipes' round trip, and — once the stores SM 1 issued before the halt
    // have drained (the inhibit stops issue, not the memory pipeline) — its
    // counter in memory is frozen.
    for (int i = 0; i < 2000; i++) b.slow_cycle();
    const uint32_t frozen = b.read_mem_word(kSlots + 4);
    REQUIRE(frozen != 0u);
    for (int i = 0; i < 4000; i++) b.slow_cycle();
    REQUIRE(b.sm1_pops_late == 0u);
    REQUIRE(b.read_mem_word(kSlots + 4) == frozen);
    REQUIRE(b.read_mem_word(kSlots) == 0u);   // SM 0 never stored

    // A reset from PANICKED quiesces and recovers the machine.
    b.host_reset();
    REQUIRE(b.csr_read(kStatus) == kStHbmReady);
    REQUIRE(b.load_burst(kTextBase, identity_body()) == 0u);
    b.run_kernel(2, 0x60000);
    b.check_identity_words(0x60000, 2);
}
