// copy_ref.h — the CPASYNC descriptor expanded from the SPEC, once, for the
// copy-engine TB family (`tb/copy_engine/`, `tb/copy_mem_smem_cluster/`). The
// peer of `tb/smem_common/smem_tb_common.h` and `tb/mem_common/avalon_slave.h`:
// a golden statement two suites must share or drift apart on.
//
// Everything here is a restatement of spec §2.7.1 / §2.7.2 / §4.6.2 / §5.7. None
// of it is read off a DUT and none of it calls into the simulator:
//
//   1. COVERING LINE READS (spec §4.6.2). Row r reads the aligned lines
//      covering [G + r*S, G + r*S + L): line0 = (G + r*S) / 128 and
//      ceil(((G + r*S) mod 128 + L) / 128) of them, rows in order, lines within
//      a row in order, with NO reuse across rows — a descriptor whose
//      consecutive rows share a source line re-fetches it, which is a
//      spec-pinned property and therefore part of the expectation.
//   2. DESTINATION ADDRESSES (spec §2.7.2). LINEAR packs rows contiguously;
//      TILE is the grouped row-major address followed by the §2.2 self-keyed
//      intra-tile XOR row swizzle. A word whose destination leaves the
//      scratchpad is DROPPED (spec §5.7's clamp-tolerant drop).
//   3. WRITE GROUPS (spec §2.7.2 + §5.7). Row r is written as ceil(L/64)
//      conflict-free bank-row groups; group g carries the row's source words
//      [16g, 16g+16). The presented record for a kept word sits at SOURCE SLOT
//      = its destination bank and carries row = (d >> 6) & 0x1FF and the source
//      word — the client write form, with the butterfly at identity.
//
// The group builder REFUSES to overwrite on a bank collision, returning the
// clash rather than silently producing an expectation the DUT's own OR would
// agree with by coincidence: a group's destination banks are distinct by
// descriptor legality, and that is exactly the property the client write form
// rests on.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace copy_ref {

// Geometry, restated from the shipped defaults rather than read from a DUT:
// lsu_pkg (NUM_MSHRS 4, COPY_MAX_INFLIGHT 16, LINE_BYTES 128, LINE_BEATS 4,
// AVL_DATA_W 256) and smem_pkg (BANKS 16, WREC_W 42, OOB_BYTES 32768).
constexpr uint32_t kNumMshrs = 4;
constexpr uint32_t kSlots = 16;
constexpr uint32_t kLineBytes = 128;
constexpr uint32_t kLineWords = kLineBytes / 4;
constexpr uint32_t kBeats = 4;
constexpr uint32_t kBeatWords = 8;
constexpr uint32_t kBanks = 16;
// The write-network record, in the packing smem_pkg declares.
constexpr int kRecW = 42;          // {valid, row[8:0], data[31:0]}
constexpr int kRecRowLsb = 32;
constexpr int kRecRowW = 9;        // smem_pkg::BANK_ROW_W
constexpr int kRecValidBit = 41;
constexpr uint32_t kRecRowMask = (1u << kRecRowW) - 1u;
constexpr uint32_t kOobBytes = 32768;   // smem_pkg::OOB_BYTES

using GroupRec = std::array<uint64_t, kBanks>;
using WordSource = std::function<uint32_t(uint32_t word_addr)>;

// One CPASYNC descriptor, as the functional model resolves it at issue
// (spec §2.7.1).
struct Desc {
    uint32_t warp = 0;
    uint32_t g = 0;     // global source base
    uint32_t d = 0;     // scratchpad destination base
    uint32_t s = 0;     // global row stride
    uint32_t l = 0;     // row bytes
    uint32_t r = 0;     // rows
    uint32_t mode = 0;  // 0 LINEAR, 1 TILE
};

// Spec §2.7.2's TILE closed form: the plain row-major GROUPED address followed
// by the §2.2 self-keyed intra-tile XOR row swizzle.
inline uint32_t tile_dest(uint32_t base, uint32_t row_bytes, uint32_t row,
                          uint32_t col) {
    const uint32_t d = base + (row >> 4) * (row_bytes / 16u) * 256u +
                       (col >> 4) * 256u + ((row & 15u) << 4) + (col & 15u);
    return d ^ ((d >> 4) & 0x70u);
}

// The destination BYTE address of the word at column `col` of row `row`.
inline uint32_t dest_byte(const Desc& dd, uint32_t row, uint32_t col) {
    if (dd.mode == 0) {
        return dd.d + row * dd.l + col;
    }
    return tile_dest(dd.d, dd.l, row, col);
}

// Spec §4.6.2's covering aligned line reads, rows in order, no reuse.
inline std::vector<uint32_t> expected_lines(const Desc& dd) {
    std::vector<uint32_t> lines;
    for (uint32_t row = 0; row < dd.r; row++) {
        const uint32_t row_src = dd.g + row * dd.s;
        const uint32_t off = row_src % kLineBytes;
        const uint32_t n = (off + dd.l + kLineBytes - 1u) / kLineBytes;
        for (uint32_t i = 0; i < n; i++) {
            lines.push_back((row_src / kLineBytes) + i);
        }
    }
    return lines;
}

// The descriptor's whole effect on the scratchpad, as a destination WORD index
// -> value map. A later descriptor overwriting an earlier one's word is the
// caller's business (apply them in order); a word dropped for being out of
// range simply never appears.
inline void apply_to_scratchpad(const Desc& dd, const WordSource& src,
                                std::map<uint32_t, uint32_t>& smem) {
    const uint32_t words = dd.l / 4u;
    for (uint32_t row = 0; row < dd.r; row++) {
        const uint32_t row_src_word = (dd.g + row * dd.s) / 4u;
        for (uint32_t j = 0; j < words; j++) {
            const uint32_t db = dest_byte(dd, row, j * 4u);
            if (db >= kOobBytes) continue;   // §5.7's clamp-tolerant drop
            smem[db >> 2] = src(row_src_word + j);
        }
    }
}

// Spec §5.7 + §2.7.2: the presented client records, group by group, row by row.
// `err` receives the first bank collision found in the REFERENCE — see the
// header for why that is reported rather than absorbed.
inline std::vector<GroupRec> expected_groups(const Desc& dd,
                                             const WordSource& src,
                                             std::string* err) {
    std::vector<GroupRec> out;
    const uint32_t words = dd.l / 4u;
    const uint32_t ngroups = (words + kBanks - 1u) / kBanks;
    for (uint32_t row = 0; row < dd.r; row++) {
        const uint32_t row_src_word = (dd.g + row * dd.s) / 4u;
        for (uint32_t g = 0; g < ngroups; g++) {
            GroupRec rec{};
            rec.fill(0);
            for (uint32_t k = 0; k < kBanks; k++) {
                const uint32_t j = g * kBanks + k;
                if (j >= words) continue;
                const uint32_t db = dest_byte(dd, row, j * 4u);
                if (db >= kOobBytes) continue;
                const uint32_t pos = (db >> 2) & (kBanks - 1u);
                const uint64_t bank_row = (db >> 6) & kRecRowMask;
                const uint64_t data = src(row_src_word + j);
                if (rec[pos] != 0 && err != nullptr && err->empty()) {
                    *err = "reference: row " + std::to_string(row) + " group " +
                           std::to_string(g) + " puts two words on bank " +
                           std::to_string(pos);
                }
                rec[pos] = (1ull << kRecValidBit) |
                           (bank_row << kRecRowLsb) | data;
            }
            out.push_back(rec);
        }
    }
    return out;
}

}  // namespace copy_ref
