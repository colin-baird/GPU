// axi3_planes.h — the plane <-> view copies for a DUT whose AXI3 ports are
// per-(SM, channel) PACKED PLANES (`cl_core`'s `hbm_*` faces), shared by every
// bench and harness that puts an `Axi3Slave<Axi3PortView>` on each port.
//
// The BFM binds the scalar `axi_*` names; the DUT carries them as planes whose
// bit and word order is `port * field_width` with PORT INDEX = `sm *
// num_channels + channel`. That bit order is the one fact these two functions
// own, and it lives HERE ONCE: a divergence between two hand-held copies of it
// would be a silent mis-wire (every field still reads plausible bytes), not a
// compile error. Verilator gives a plane a scalar or a word array depending on
// its total width — an accident of the elaborated geometry — so every field
// the master drives is read through `plane_bits`, which picks the form from
// the plane's C++ type and so serves every elaboration (the CL harness builds
// two), except the whole-word data and strobe planes, which are word arrays
// at every elaboration and are read word by word. The slave-driven write side
// still names its forms: a geometry that pushes one of those scalar planes
// past 64 bits fails to compile here rather than misreading.
//
// Consumers: `tb/cl_core/` (the composed lifecycle smoke) and
// `harness/cl_core/` (the CL-core harness library).
#pragma once

#include "axi3_slave.h"
#include "avalon_slave.h"
#include "plane_bits.h"

#include <array>
#include <cstdint>
#include <type_traits>

namespace rtl_tb {

// The per-port field widths of the packed planes (`cl_core`'s port
// declaration): AxLEN 4, AxSIZE 3, AxBURST 2, xRESP 2, the ID fields
// AXI_ID_W = 6.
constexpr uint32_t kAxi3LenW = 4;
constexpr uint32_t kAxi3SizeW = 3;
constexpr uint32_t kAxi3BurstW = 2;
constexpr uint32_t kAxi3RespW = 2;
constexpr uint32_t kAxi3IdW = 6;

// DUT planes -> views (the master's outputs, read before the BFMs observe).
// `axi_addr_w` is the per-port address field width (`cl_core`'s AXI_ADDR_W).
template <typename Dut, std::size_t N>
void pull_axi3_planes(Dut& dut, std::array<Axi3PortView, N>& view,
                      uint32_t axi_addr_w) {
    const uint32_t* wdata = dut.hbm_wdata.data();
    const uint32_t* wstrb = dut.hbm_wstrb.data();
    for (uint32_t p = 0; p < static_cast<uint32_t>(N); p++) {
        Axi3PortView& v = view[p];
        v.axi_arvalid = static_cast<uint8_t>(plane_bits(dut.hbm_arvalid, p, 1));
        v.axi_araddr = plane_bits(dut.hbm_araddr, p * axi_addr_w, axi_addr_w);
        v.axi_arlen = static_cast<uint8_t>(plane_bits(dut.hbm_arlen, p * kAxi3LenW, kAxi3LenW));
        v.axi_arsize =
            static_cast<uint8_t>(plane_bits(dut.hbm_arsize, p * kAxi3SizeW, kAxi3SizeW));
        v.axi_arburst =
            static_cast<uint8_t>(plane_bits(dut.hbm_arburst, p * kAxi3BurstW, kAxi3BurstW));
        v.axi_arid = static_cast<uint8_t>(plane_bits(dut.hbm_arid, p * kAxi3IdW, kAxi3IdW));
        v.axi_rready = static_cast<uint8_t>(plane_bits(dut.hbm_rready, p, 1));
        v.axi_awvalid = static_cast<uint8_t>(plane_bits(dut.hbm_awvalid, p, 1));
        v.axi_awaddr = plane_bits(dut.hbm_awaddr, p * axi_addr_w, axi_addr_w);
        v.axi_awlen = static_cast<uint8_t>(plane_bits(dut.hbm_awlen, p * kAxi3LenW, kAxi3LenW));
        v.axi_awsize =
            static_cast<uint8_t>(plane_bits(dut.hbm_awsize, p * kAxi3SizeW, kAxi3SizeW));
        v.axi_awburst =
            static_cast<uint8_t>(plane_bits(dut.hbm_awburst, p * kAxi3BurstW, kAxi3BurstW));
        v.axi_awid = static_cast<uint8_t>(plane_bits(dut.hbm_awid, p * kAxi3IdW, kAxi3IdW));
        v.axi_wvalid = static_cast<uint8_t>(plane_bits(dut.hbm_wvalid, p, 1));
        // Whole-word fields, word-indexed (the planes are wider than 64 bits
        // at every elaboration, and a bit-serial read here would run on every
        // fast edge of a flagship chain).
        for (uint32_t w = 0; w < static_cast<uint32_t>(kAvlWords); w++) {
            v.axi_wdata[w] = wdata[p * static_cast<uint32_t>(kAvlWords) + w];
        }
        v.axi_wstrb = wstrb[p];
        v.axi_wlast = static_cast<uint8_t>(plane_bits(dut.hbm_wlast, p, 1));
        v.axi_wid = static_cast<uint8_t>(plane_bits(dut.hbm_wid, p * kAxi3IdW, kAxi3IdW));
        v.axi_bready = static_cast<uint8_t>(plane_bits(dut.hbm_bready, p, 1));
    }
}

// Views -> DUT planes (the slaves' drives, applied before the DUT evaluates).
template <typename Dut, std::size_t N>
void push_axi3_planes(Dut& dut, const std::array<Axi3PortView, N>& view) {
    uint32_t* rdata = dut.hbm_rdata.data();
    uint32_t arready = 0;
    uint32_t awready = 0;
    uint32_t wready = 0;
    uint32_t rvalid = 0;
    uint32_t rlast = 0;
    uint32_t bvalid = 0;
    for (uint32_t p = 0; p < static_cast<uint32_t>(N); p++) {
        const Axi3PortView& v = view[p];
        arready |= static_cast<uint32_t>(v.axi_arready & 1u) << p;
        awready |= static_cast<uint32_t>(v.axi_awready & 1u) << p;
        wready |= static_cast<uint32_t>(v.axi_wready & 1u) << p;
        rvalid |= static_cast<uint32_t>(v.axi_rvalid & 1u) << p;
        rlast |= static_cast<uint32_t>(v.axi_rlast & 1u) << p;
        bvalid |= static_cast<uint32_t>(v.axi_bvalid & 1u) << p;
        for (uint32_t w = 0; w < static_cast<uint32_t>(kAvlWords); w++) {
            rdata[p * static_cast<uint32_t>(kAvlWords) + w] = v.axi_rdata[w];
        }
        set_scalar(dut.hbm_rresp, p * kAxi3RespW, kAxi3RespW, v.axi_rresp);
        set_scalar(dut.hbm_rid, p * kAxi3IdW, kAxi3IdW, v.axi_rid);
        set_scalar(dut.hbm_bresp, p * kAxi3RespW, kAxi3RespW, v.axi_bresp);
        set_scalar(dut.hbm_bid, p * kAxi3IdW, kAxi3IdW, v.axi_bid);
    }
    // Assigned through the member's own Verilator storage type so the plane's
    // width (a geometry accident) never truncates through a hand-picked cast.
    dut.hbm_arready =
        static_cast<std::decay_t<decltype(dut.hbm_arready)>>(arready);
    dut.hbm_awready =
        static_cast<std::decay_t<decltype(dut.hbm_awready)>>(awready);
    dut.hbm_wready =
        static_cast<std::decay_t<decltype(dut.hbm_wready)>>(wready);
    dut.hbm_rvalid =
        static_cast<std::decay_t<decltype(dut.hbm_rvalid)>>(rvalid);
    dut.hbm_rlast = static_cast<std::decay_t<decltype(dut.hbm_rlast)>>(rlast);
    dut.hbm_bvalid =
        static_cast<std::decay_t<decltype(dut.hbm_bvalid)>>(bvalid);
}

}  // namespace rtl_tb
