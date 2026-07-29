// ============================================================================
// elementwise_row_args.h — packed-arg helpers for the RUNTIME row counts of the
// GPT-2 elementwise block kernels (project-plans/firmly-braiding-finch.md
// Phase 1).
//
// layernorm_full, requant_epilog and resid_add16 take their row/token COUNT at
// launch instead of baking it in with a DEFINES rebuild, so ONE ELF per width
// serves prefill (T rows), single-token decode (1 row) and batched decode
// (B rows). Two of the three have no spare kernel argument, so their count
// rides the high half of an existing shift word:
//
//   layernorm_full  arg4 = s   | (rows << LN_ROWS_LSB)
//   resid_add16     arg5 = s16 | (rows << RA_ROWS_LSB)
//   requant_epilog  arg5 = rows            (spare sixth arg; no helper needed)
//
// Both packed fields stay warp-uniform (a0-a5 are seeded uniform), so the
// kernels' `row < rows` guards remain prunable by the divergence pass. The
// packing constants themselves live in the kernels' own params headers, which
// the kernel and the host both include — this header is only the host-side
// pack + range check, stated once so every launch site agrees.
//
// Header-only, C++17. Names live in namespace gpt2_rows.
// ============================================================================
#ifndef GPT2_ELEMENTWISE_ROW_ARGS_H
#define GPT2_ELEMENTWISE_ROW_ARGS_H

#include "../layernorm_full_cc/layernorm_full_params.h"
#include "../resid_add16_cc/resid_add16_params.h"

#include <cstdint>
#include <stdexcept>

namespace gpt2_rows {

inline uint32_t ln_arg4(uint32_t shift_s, uint32_t rows) {
    if (shift_s > LN_SHIFT_MASK || rows == 0u || rows > LN_MAX_ROWS) {
        throw std::invalid_argument("layernorm_full: shift/rows out of packed-arg range");
    }
    return shift_s | (rows << LN_ROWS_LSB);
}

inline uint32_t ra_arg5(uint32_t s16, uint32_t rows) {
    if (s16 > RA_SHIFT_MASK || rows == 0u || rows > RA_MAX_ROWS) {
        throw std::invalid_argument("resid_add16: shift/rows out of packed-arg range");
    }
    return s16 | (rows << RA_ROWS_LSB);
}

}  // namespace gpt2_rows

#endif  // GPT2_ELEMENTWISE_ROW_ARGS_H
