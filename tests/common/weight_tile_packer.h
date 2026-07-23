#pragma once

// weight_tile_packer.h -- host-side weight^T tile packer shared by every
// bench that stages TMMA weight operands from a plain row-major INT8 matrix.
// Factored out of tests/fused_linear_activation{,_cc}: both benches carried a
// bit-identical load_weight_tiles for out_features=num_warps*32, in_features
// =128 (fused_linear_activation_bench.cpp / fused_linear_activation_cc_bench.cpp
// used to define it locally); mlp_forward_cc needed a third, differently-
// shaped copy, so this generalizes to arbitrary (in_features, out_features)
// and is the one place all three benches call.
//
// pack_int8x4 below is likewise the single shared copy of the INT8x4 ->
// little-endian-word pack: fused_linear_activation_bench.cpp,
// fused_linear_activation_cc_bench.cpp, and mlp_forward_cc_bench.cpp each used
// to carry a byte-identical local definition (for packing their own input
// vectors/embedding tables); this header is now the one place all three call.
//
// Tile scheme (matches gemv_kernel.c / fused_linear_activation_kernel.c's
// B_lo/B_hi addressing, and tests/mlp_forward_cc/mlp_forward_params.h's
// per-layer weight-blob layout): for band b (32 outputs each: b*32..b*32+31),
// k-tile kt (0..in_features/16-1), half h (0=LO cols b*32+0..+15, 1=HI cols
// b*32+16..+31), a contiguous 256 B row-major 16x16 INT8 tile at
//   base_addr + ((b*k_tiles + kt)*2 + h) * 256
// holds tile[k_local][j_local] = weights[b*32 + h*16 + j_local][kt*16 + k_local]
// -- i.e. weights^T, pre-tiled so a kernel can stage each tile as a flat
// 64-word copy (copy_tile256/COPY_TILE256) with no runtime transposition.

#include "gpu_sim/functional/memory.h"
#include <cstdint>
#include <vector>

namespace gpu_sim {

inline uint32_t pack_int8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3) {
    return static_cast<uint32_t>(static_cast<uint8_t>(v0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(v3)) << 24);
}

// weights is row-major [out_features][in_features]. out_features must be a
// multiple of 32 (LO/HI super-tile halves), in_features a multiple of 16
// (tensor-core reduction tile width).
inline void pack_weight_tiles(const std::vector<int8_t>& weights, uint32_t out_features,
                              uint32_t in_features, uint32_t base_addr, FlatMemory& memory) {
    constexpr uint32_t kTileOutputs = 32;
    constexpr uint32_t kTileK = 16;
    const uint32_t k_tiles = in_features / kTileK;
    const uint32_t bands = out_features / kTileOutputs;

    for (uint32_t band = 0; band < bands; ++band) {
        for (uint32_t kt = 0; kt < k_tiles; ++kt) {
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t tile_index = (band * k_tiles + kt) * 2 + half;
                const uint32_t tile_base = base_addr + tile_index * 256u;
                for (uint32_t k_local = 0; k_local < kTileK; ++k_local) {
                    for (uint32_t j4 = 0; j4 < 16; j4 += 4) {
                        const uint32_t out_row0 = band * kTileOutputs + half * 16 + j4;
                        const uint32_t col = kt * kTileK + k_local;
                        const uint32_t packed = pack_int8x4(
                            weights[(out_row0 + 0) * in_features + col],
                            weights[(out_row0 + 1) * in_features + col],
                            weights[(out_row0 + 2) * in_features + col],
                            weights[(out_row0 + 3) * in_features + col]);
                        memory.write32(tile_base + k_local * 16u + j4, packed);
                    }
                }
            }
        }
    }
}

} // namespace gpu_sim
