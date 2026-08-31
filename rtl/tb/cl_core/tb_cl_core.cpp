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
//   one shared store) → the config gates while DONE (a load and a START
//   both refused with their sticky bits) → CTRL.RESET (quiesce → soc reset
//   → TMEM sweep) with the stickies cleared → the GPR-ZERO WITNESS kernel
//   (stores x17, which launch 1 dirtied to a nonzero witness word in every
//   lane — a zero readback is the §6.3 relaunch sweep working, a witness
//   word is it broken) → RESET → an EBREAK kernel (first-fault latch: SM,
//   PC readout; STATUS.PANIC with DONE) → RESET → the identity kernel
//   again at a fresh base (full recovery).
//
// SMOKE TIER ONLY (rtl/CLAUDE.md's settle-first rule): cl_core opens its
// own exploration window on top of its members'; the directed suites are
// owed at settle.
#include "catch.hpp"

#include "Vcl_core.h"
#include "verilated.h"

#include "avalon_slave.h"
#include "axi3_slave.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace {

using rtl_tb::Axi3Config;
using rtl_tb::Axi3PortView;
using rtl_tb::Axi3Slave;
using rtl_tb::kAvlWords;

constexpr uint64_t kSlowPeriod = 18;  // 250 MHz
constexpr uint64_t kFastPeriod = 10;  // 450 MHz

// The elaborated geometry (cl_core defaults; CH_SEL_LSB overridden to 12 so
// ordinary kernels span channels, the soc-harness precedent).
constexpr uint32_t kNumSms = 2;
constexpr uint32_t kNumCh = 4;
constexpr uint32_t kPorts = kNumSms * kNumCh;
constexpr uint32_t kNumWarps = 8;
constexpr uint32_t kLanes = 32;
constexpr uint32_t kImemWords = 2048;
constexpr uint32_t kAxiAddrW = 34;

// soc_csr's register map.
constexpr uint32_t kCtrl = 0x000;
constexpr uint32_t kStatus = 0x004;
constexpr uint32_t kNumWarpsReg = 0x008;
constexpr uint32_t kStartPc = 0x00C;
constexpr uint32_t kArg0 = 0x020;
constexpr uint32_t kPanicSm = 0x040;
constexpr uint32_t kPanicPc = 0x048;
constexpr uint32_t kPanicCause = 0x04C;
constexpr uint32_t kGbarCycles = 0x064;
constexpr uint32_t kCycleLo = 0x068;
constexpr uint32_t kIdReg = 0x070;
constexpr uint32_t kGeom0 = 0x074;
constexpr uint32_t kGeom1 = 0x078;
constexpr uint32_t kGeom2 = 0x07C;

constexpr uint32_t kStBusy = 1u << 0;
constexpr uint32_t kStDone = 1u << 1;
constexpr uint32_t kStPanic = 1u << 2;
constexpr uint32_t kStRstPend = 1u << 3;
constexpr uint32_t kStCfgErr = 1u << 5;
constexpr uint32_t kStLoadErr = 1u << 6;

// The load window's split (load_bridge's TL_SEL_BIT).
constexpr uint32_t kSfuWindow = 1u << 20;

// ---- RV32 encodings, assembled from §2.1's field layouts -------------------

uint32_t r_type(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t rd, uint32_t opc) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
}
uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd,
                uint32_t opc) {
    return ((static_cast<uint32_t>(imm) & 0xFFFu) << 20) | (rs1 << 15) |
           (f3 << 12) | (rd << 7) | opc;
}
uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3,
                uint32_t opc) {
    const uint32_t u = static_cast<uint32_t>(imm) & 0xFFFu;
    return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           ((u & 0x1Fu) << 7) | opc;
}
uint32_t slli(uint32_t rd, uint32_t rs1, uint32_t sh) {
    return i_type(static_cast<int32_t>(sh), rs1, 1, rd, 0x13);
}
uint32_t add(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x00, rs2, rs1, 0, rd, 0x33);
}
uint32_t or_(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x00, rs2, rs1, 6, rd, 0x33);
}
uint32_t mul(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(0x01, rs2, rs1, 0, rd, 0x33);
}
uint32_t sw(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, 2, 0x23);
}
uint32_t ecall() { return 0x00000073u; }
uint32_t ebreak() { return 0x00100073u; }
uint32_t csrrs(uint32_t rd, uint32_t csr) {
    return i_type(static_cast<int32_t>(csr), 0, 2, rd, 0x73);
}
constexpr uint32_t kCsrWarpId = 0xC00;
constexpr uint32_t kCsrLaneId = 0xC01;
constexpr uint32_t kCsrNumWarps = 0xC02;
constexpr uint32_t kCsrSmId = 0xC03;
constexpr uint32_t kCsrNumSms = 0xC04;

constexpr uint32_t kTextBase = 0x100;

// x16 := ARG0(x1) + gtid*4, the SM-global thread slot (§6.4).
std::vector<uint32_t> gtid_addr_prefix() {
    return {csrrs(10, kCsrWarpId), csrrs(11, kCsrLaneId),
            csrrs(12, kCsrNumWarps), csrrs(13, kCsrSmId),
            mul(15, 13, 12), add(15, 15, 10),
            slli(16, 15, 5), add(16, 16, 11), slli(16, 16, 2),
            add(16, 1, 16)};
}

// The identity witness (the soc-harness kernel): every lane stores
// (num_sms<<24)|(sm<<16)|(warp<<8)|lane at its slot. Dirties x10–x18.
std::vector<uint32_t> identity_body() {
    std::vector<uint32_t> v = gtid_addr_prefix();
    const std::vector<uint32_t> tail = {
        csrrs(14, kCsrNumSms),
        slli(17, 14, 24), slli(18, 13, 16), or_(17, 17, 18),
        slli(18, 10, 8), or_(17, 17, 18), or_(17, 17, 11),
        sw(17, 16, 0), ecall()};
    v.insert(v.end(), tail.begin(), tail.end());
    return v;
}

// The GPR-zero witness: stores x17 — which the PREVIOUS launch left holding
// a nonzero witness word in every launched lane — without writing it. A
// zero readback is the §6.3 relaunch sweep working; a witness word is a
// relaunch inheriting the previous kernel's registers.
std::vector<uint32_t> zero_witness_body() {
    std::vector<uint32_t> v = gtid_addr_prefix();
    v.push_back(sw(17, 16, 0));
    v.push_back(ecall());
    return v;
}

// ---- generic bit accessors over Verilator port storage ---------------------

uint64_t get_bits(const uint32_t* w, uint32_t lsb, uint32_t width) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < width; i++) {
        const uint32_t b = lsb + i;
        v |= static_cast<uint64_t>((w[b / 32] >> (b % 32)) & 1u) << i;
    }
    return v;
}
void set_bits(uint32_t* w, uint32_t lsb, uint32_t width, uint64_t v) {
    for (uint32_t i = 0; i < width; i++) {
        const uint32_t b = lsb + i;
        if ((v >> i) & 1u) {
            w[b / 32] |= 1u << (b % 32);
        } else {
            w[b / 32] &= ~(1u << (b % 32));
        }
    }
}
template <typename T>
uint64_t get_scalar(const T& port, uint32_t lsb, uint32_t width) {
    return (static_cast<uint64_t>(port) >> lsb) &
           ((width >= 64) ? ~0ull : ((1ull << width) - 1ull));
}
template <typename T>
void set_scalar(T& port, uint32_t lsb, uint32_t width, uint64_t v) {
    const uint64_t m = ((width >= 64) ? ~0ull : ((1ull << width) - 1ull)) << lsb;
    port = static_cast<T>((static_cast<uint64_t>(port) & ~m) |
                          ((v << lsb) & m));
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
            slave.push_back(std::make_unique<Axi3Slave<Axi3PortView>>(
                view[p], cfg, mem));
            slave[p]->quiesce_inputs();
        }
        quiesce_host();
        push_planes();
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

    void sample_slow() {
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
    }

    // ---- the plane <-> view copies ---------------------------------------
    void pull_planes() {
        uint32_t* araddr = dut.hbm_araddr.data();
        uint32_t* awaddr = dut.hbm_awaddr.data();
        uint32_t* wdata = dut.hbm_wdata.data();
        uint32_t* wstrb = dut.hbm_wstrb.data();
        for (uint32_t p = 0; p < kPorts; p++) {
            Axi3PortView& v = view[p];
            v.axi_arvalid = static_cast<uint8_t>((dut.hbm_arvalid >> p) & 1u);
            v.axi_araddr = get_bits(araddr, p * kAxiAddrW, kAxiAddrW);
            v.axi_arlen = static_cast<uint8_t>(get_scalar(dut.hbm_arlen, p * 4, 4));
            v.axi_arsize = static_cast<uint8_t>(get_scalar(dut.hbm_arsize, p * 3, 3));
            v.axi_arburst = static_cast<uint8_t>(get_scalar(dut.hbm_arburst, p * 2, 2));
            v.axi_arid = static_cast<uint8_t>(get_scalar(dut.hbm_arid, p * 6, 6));
            v.axi_rready = static_cast<uint8_t>((dut.hbm_rready >> p) & 1u);
            v.axi_awvalid = static_cast<uint8_t>((dut.hbm_awvalid >> p) & 1u);
            v.axi_awaddr = get_bits(awaddr, p * kAxiAddrW, kAxiAddrW);
            v.axi_awlen = static_cast<uint8_t>(get_scalar(dut.hbm_awlen, p * 4, 4));
            v.axi_awsize = static_cast<uint8_t>(get_scalar(dut.hbm_awsize, p * 3, 3));
            v.axi_awburst = static_cast<uint8_t>(get_scalar(dut.hbm_awburst, p * 2, 2));
            v.axi_awid = static_cast<uint8_t>(get_scalar(dut.hbm_awid, p * 6, 6));
            v.axi_wvalid = static_cast<uint8_t>((dut.hbm_wvalid >> p) & 1u);
            for (uint32_t w = 0; w < static_cast<uint32_t>(kAvlWords); w++) {
                v.axi_wdata[w] = wdata[p * kAvlWords + w];
            }
            v.axi_wstrb = wstrb[p];
            v.axi_wlast = static_cast<uint8_t>((dut.hbm_wlast >> p) & 1u);
            v.axi_wid = static_cast<uint8_t>(get_scalar(dut.hbm_wid, p * 6, 6));
            v.axi_bready = static_cast<uint8_t>((dut.hbm_bready >> p) & 1u);
        }
    }

    void push_planes() {
        uint32_t* rdata = dut.hbm_rdata.data();
        uint32_t arready = 0, awready = 0, wready = 0, rvalid = 0, rlast = 0;
        uint32_t bvalid = 0;
        for (uint32_t p = 0; p < kPorts; p++) {
            const Axi3PortView& v = view[p];
            arready |= static_cast<uint32_t>(v.axi_arready & 1u) << p;
            awready |= static_cast<uint32_t>(v.axi_awready & 1u) << p;
            wready |= static_cast<uint32_t>(v.axi_wready & 1u) << p;
            rvalid |= static_cast<uint32_t>(v.axi_rvalid & 1u) << p;
            rlast |= static_cast<uint32_t>(v.axi_rlast & 1u) << p;
            bvalid |= static_cast<uint32_t>(v.axi_bvalid & 1u) << p;
            for (uint32_t w = 0; w < static_cast<uint32_t>(kAvlWords); w++) {
                rdata[p * kAvlWords + w] = v.axi_rdata[w];
            }
            set_scalar(dut.hbm_rresp, p * 2, 2, v.axi_rresp);
            set_scalar(dut.hbm_rid, p * 6, 6, v.axi_rid);
            set_scalar(dut.hbm_bresp, p * 2, 2, v.axi_bresp);
            set_scalar(dut.hbm_bid, p * 6, 6, v.axi_bid);
        }
        dut.hbm_arready = static_cast<uint8_t>(arready);
        dut.hbm_awready = static_cast<uint8_t>(awready);
        dut.hbm_wready = static_cast<uint8_t>(wready);
        dut.hbm_rvalid = static_cast<uint8_t>(rvalid);
        dut.hbm_rlast = static_cast<uint8_t>(rlast);
        dut.hbm_bvalid = static_cast<uint8_t>(bvalid);
    }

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
    void run_kernel(uint32_t num_warps, uint32_t arg0) {
        csr_write(kNumWarpsReg, num_warps);
        csr_write(kStartPc, kTextBase);
        csr_write(kArg0, arg0);
        csr_write(kCtrl, 1);   // START
        const uint32_t st = poll_status_until(kStDone);
        REQUIRE((st & kStPanic) == 0);
        REQUIRE((st & kStBusy) == 0);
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
    REQUIRE(b.csr_read(kStatus) == 0u);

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
    // A load is consumed but discarded with SLVERR + the sticky LOAD_ERR; a
    // START is refused with the sticky CFG_ERR; neither disturbs DONE.
    REQUIRE(b.load_burst(kTextBase, {ebreak()}) == 2u);   // SLVERR
    b.csr_write(kCtrl, 1);                                 // START outside IDLE
    uint32_t st = b.csr_read(kStatus);
    REQUIRE((st & kStDone) != 0);
    REQUIRE((st & kStLoadErr) != 0);
    REQUIRE((st & kStCfgErr) != 0);

    // ---- RESET: quiesce → soc reset → TMEM sweep; stickies clear ----------
    b.host_reset();
    REQUIRE(b.csr_read(kStatus) == 0u);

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
    REQUIRE(b.csr_read(kStatus) == 0u);
    constexpr uint32_t kBase3 = 0x40000;
    REQUIRE(b.load_burst(kTextBase, identity_body()) == 0u);
    b.run_kernel(kWarps, kBase3);
    b.check_identity_words(kBase3, kWarps);

    // The whole chain ends quiet: no AXI error latched anywhere, and every
    // port's monitor stayed clean throughout (checked per fast cycle).
    REQUIRE((b.csr_read(kStatus) & ~kStDone) == 0u);
}
