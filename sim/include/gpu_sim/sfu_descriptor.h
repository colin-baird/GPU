#pragma once

#include <cstdint>

// SFU image and descriptor format (spec §2.3.3): the C++ mirror of the layout documented
// above pack_desc in tools/sfu_tablegen.py, the golden model and table generator, which a
// change here must track.
//
// Image: 1040 little-endian uint32 words. Words [0, 1024) are the segment table, one
// (base, slope) entry each; words [1024, 1040) are the 16 function descriptors. A table-only
// image leaves the descriptors zero, and a zero descriptor decodes as RAW (a raw TLOOKUP).

namespace gpu_sim {
namespace sfu {

// ---- Image layout constants ------------------------------------------------
constexpr uint32_t kTableWords     = 1024;  // segment-table BRAM words [0..1023]
constexpr uint32_t kNumDescriptors = 16;    // function descriptors (fn IDs 0..15)
constexpr uint32_t kImageWords     = kTableWords + kNumDescriptors;  // 1040

// ---- Pipeline depth --------------------------------------------------------
// Lane pipeline depth (spec §2.3.4, §4.6): S0 prep, S1 normalize, S2 table address, S3 table
// data, S4 interpolation setup, S5 DSP multiply-accumulate, S6 POST shift, S7 POST fixup and
// collect. The descriptor-select face cycle falls inside the drain-group window (each group
// steers during its predecessor's S0), so it adds nothing here; see compute_sfu_occupancy().
constexpr uint32_t SFU_PIPE_DEPTH = 8;

// ---- Descriptor mode enums (values match tools/sfu_tablegen.py) ------------

// PRE — range reduction (descriptor bits [3:0]).
enum class PreMode : uint8_t {
    RAW           = 0,  // bypass: entry returned verbatim (TLOOKUP)
    CLAMP         = 1,  // saturate |x| to [0, 2^AUX); sigmoid family
    EXP_SPLIT     = 2,  // integer/fraction split of an unsigned magnitude
    CLZ_NORM      = 3,  // CLZ normalize mantissa into [1, 2)
    CLZ_NORM_EVEN = 4,  // even-forced CLZ normalize mantissa into [1, 4)
    WRAP          = 5,  // phase wrap + quarter-wave fold (sin/cos)
};

// SYM — symmetry fold (descriptor bits [5:4]).
enum class SymMode : uint8_t {
    NONE  = 0,
    ODD   = 1,  // f(-x) = -f(x)          (tanh; also the sin half-wave sign)
    GLU   = 2,  // f(-x) = f(x) - x       (SiLU, GELU)
    COMPL = 3,  // f(-x) = 1 - f(x)       (sigmoid)
};

// POST — denormalize / exponent handling (descriptor bits [8:6]).
enum class PostMode : uint8_t {
    NONE       = 0,  // no shift (CLAMP family; symmetry fixup only)
    SHR_I      = 1,  // >> integer part i, round-to-nearest   (EXP2NEG)
    SHR_E      = 2,  // shift by exponent e into Q0.31         (RECIP)
    SHR_E_HALF = 3,  // shift by e/2 into Q0.31                (RSQRT)
    ADD_E      = 4,  // (e << 16) + interp                     (LOG2)
    NORM_PACK  = 5,  // (e << 16) | mantissa, bypass shifter   (RECIP_NORM)
};

// ---- Descriptor bit-field layout --------------------------------------------
// Field positions and meanings: the table above pack_desc in tools/sfu_tablegen.py.
constexpr uint32_t kPreShift  = 0;   constexpr uint32_t kPreMask  = 0xF;
constexpr uint32_t kSymShift  = 4;   constexpr uint32_t kSymMask  = 0x3;
constexpr uint32_t kPostShift = 6;   constexpr uint32_t kPostMask = 0x7;
constexpr uint32_t kOvfShift  = 9;   constexpr uint32_t kOvfMask  = 0x1;
constexpr uint32_t kFinShift  = 10;  constexpr uint32_t kFinMask  = 0xF;
constexpr uint32_t kLog2SegsShift = 14; constexpr uint32_t kLog2SegsMask = 0xF;
constexpr uint32_t kTableBaseShift = 18; constexpr uint32_t kTableBaseMask = 0x3FF;
constexpr uint32_t kBaseUnsignedShift = 28; constexpr uint32_t kBaseUnsignedMask = 0x1;
constexpr uint32_t kAuxShift  = 29;  constexpr uint32_t kAuxMask  = 0x3;

// Q0.15 1.0, the COMPL complement constant (1 - y). Sigmoid is the only COMPL function, so
// the constant is fixed rather than a descriptor field (SigmoidFamily in tools/sfu_tablegen.py).
constexpr uint32_t kComplOneQ15 = 1u << 15;

// Intra-segment fraction width of the CLZ-normalized families (RECIP, RSQRT, LOG2,
// RECIP_NORM): the mantissa below the leading bit splits into LOG2SEGS index bits and this many
// fraction bits. Not a descriptor field (F_IN is 0 for these); must equal the golden model's
// fw = 12 for bit-exactness.
constexpr uint32_t kClzFracWidth = 12;

// Decoded view of a function descriptor word.
struct SfuDescriptor {
    PreMode  pre  = PreMode::RAW;
    SymMode  sym  = SymMode::NONE;
    PostMode post = PostMode::NONE;
    bool     overflow_linear = false;  // OVF bit (only meaningful for CLAMP+GLU)
    uint32_t f_in = 0;
    uint32_t log2segs = 0;
    uint32_t table_base = 0;           // word index into the segment table
    bool     base_unsigned = false;    // false => base is int16 (sign-extended)
    uint32_t aux = 0;                  // CLAMP: log2 domain bound; WRAP: q-turns

    uint32_t segs() const { return 1u << log2segs; }
};

inline SfuDescriptor decode_descriptor(uint32_t word) {
    SfuDescriptor d;
    d.pre  = static_cast<PreMode>((word >> kPreShift) & kPreMask);
    d.sym  = static_cast<SymMode>((word >> kSymShift) & kSymMask);
    d.post = static_cast<PostMode>((word >> kPostShift) & kPostMask);
    d.overflow_linear = ((word >> kOvfShift) & kOvfMask) != 0;
    d.f_in     = (word >> kFinShift) & kFinMask;
    d.log2segs = (word >> kLog2SegsShift) & kLog2SegsMask;
    d.table_base = (word >> kTableBaseShift) & kTableBaseMask;
    d.base_unsigned = ((word >> kBaseUnsignedShift) & kBaseUnsignedMask) != 0;
    d.aux = (word >> kAuxShift) & kAuxMask;
    return d;
}

// ---- Segment-table entry decode --------------------------------------------
// entry = base[15:0] | slope[31:16]. slope is always a two's-complement int16;
// base is int16 or uint16 per base_unsigned.
inline int32_t decode_slope(uint32_t entry) {
    return static_cast<int32_t>(static_cast<int16_t>((entry >> 16) & 0xFFFF));
}
inline int32_t decode_base(uint32_t entry, bool base_unsigned) {
    uint16_t raw = static_cast<uint16_t>(entry & 0xFFFF);
    return base_unsigned ? static_cast<int32_t>(raw)
                         : static_cast<int32_t>(static_cast<int16_t>(raw));
}

}  // namespace sfu
}  // namespace gpu_sim
