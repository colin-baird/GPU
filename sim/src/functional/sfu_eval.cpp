#include "gpu_sim/functional/sfu_eval.h"
#include "gpu_sim/sfu_descriptor.h"

#include <cstdint>

// Bit-exact transliteration of tools/sfu_tablegen.py. Every arithmetic step is
// integer-exact and mirrors the corresponding Python datapath class line for
// line; float never appears. All intermediates are int64_t (the model's I64).
//
// The RTL alignment convention (accuracy doc, "Implementation contract notes")
// is used throughout: the intra-segment fraction f (fw bits) is left-aligned to
// Q0.16 and the interpolation is (base << 16) + slope*f16 + 2^15) >> 16, which
// is provably bit-identical to the model's variable-FW form.

namespace gpu_sim {
namespace {

using I64 = int64_t;

// Round-to-nearest right shift by s >= 0 (mirrors sfu_tablegen.rshift_round for
// a single element). s == 0 is a pass-through.
I64 rshift_round(I64 v, I64 s) {
    if (s <= 0) return v;
    I64 half = I64(1) << (s - 1);
    return (v + half) >> s;
}

// MSB position e (so u = m * 2^e, m in [1, 2)) for u >= 1 — i.e. floor(log2 u).
// Contract requires u >= 1; u == 0 returns 0 defensively.
I64 clz32_msb(uint64_t u) {
    if (u == 0) return 0;
    I64 e = 0;
    while (u > 1u) { u >>= 1; ++e; }
    return e;
}

// Fixed-shift PWL interpolation. base is the (signed) segment base, slope the
// signed int16 slope, f the fw-bit intra-segment fraction. Bit-identical to
// pwl_eval(base, slope, k, f, fw) with round-to-nearest.
I64 pwl_interp(I64 base, I64 slope, I64 f, uint32_t fw) {
    I64 f16 = f << (16 - fw);
    I64 acc = (base << 16) + slope * f16 + (I64(1) << 15);
    return acc >> 16;
}

// Read segment (base, slope) at table_base + k, decoding base per base_unsigned.
struct Segment { I64 base; I64 slope; };
Segment read_segment(const LookupTable& table, const sfu::SfuDescriptor& d, I64 k) {
    uint32_t entry = table.read(d.table_base + static_cast<uint32_t>(k));
    return { sfu::decode_base(entry, d.base_unsigned),
             sfu::decode_slope(entry) };
}

// --- EXP_SPLIT (EXP2NEG): Exp2Neg.eval_int ---------------------------------
I64 eval_exp_split(const LookupTable& table, const sfu::SfuDescriptor& d,
                   uint32_t rs1_val) {
    const uint32_t f_in = d.f_in;
    const uint32_t log2s = d.log2segs;
    const uint32_t fw = f_in - log2s;
    I64 u = static_cast<I64>(rs1_val);
    if (u > 65535) u = 65535;           // clip to u16 magnitude
    if (u < 0) u = 0;
    I64 i = u >> f_in;                  // integer part -> POST shift
    I64 frac = u & ((I64(1) << f_in) - 1);
    I64 k = frac >> fw;
    I64 f = frac & ((I64(1) << fw) - 1);
    Segment seg = read_segment(table, d, k);
    I64 mant = pwl_interp(seg.base, seg.slope, f, fw);  // Q0.16 of 2^-f
    return rshift_round(mant, i);       // Q0.16 (underflows to true 0)
}

// --- CLZ_NORM (RECIP / LOG2 / RECIP_NORM): RecipU32.eval_norm + POST --------
I64 eval_clz_norm(const LookupTable& table, const sfu::SfuDescriptor& d,
                  uint32_t rs1_val) {
    const uint32_t log2s = d.log2segs;
    const uint32_t fw = sfu::kClzFracWidth;   // 12
    uint64_t u = static_cast<uint64_t>(rs1_val);
    I64 e = clz32_msb(u);
    I64 mbits = static_cast<I64>(u << (31 - e));      // Q1.31, MSB at bit 31
    I64 below = mbits & ((I64(1) << 31) - 1);
    I64 k = below >> (31 - static_cast<I64>(log2s));
    I64 f = (below >> (31 - static_cast<I64>(log2s) - static_cast<I64>(fw)))
            & ((I64(1) << fw) - 1);
    Segment seg = read_segment(table, d, k);
    I64 interp = pwl_interp(seg.base, seg.slope, f, fw);   // Q0.16
    switch (d.post) {
        case sfu::PostMode::SHR_E: {                        // RECIP -> Q0.31
            I64 sh = e - 15;
            return sh >= 0 ? rshift_round(interp, sh) : (interp << (-sh));
        }
        case sfu::PostMode::ADD_E:                          // LOG2 -> Q5.16
            return (e << 16) + interp;
        case sfu::PostMode::NORM_PACK:                      // RECIP_NORM
            return (e << 16) | interp;
        default:
            return interp;
    }
}

// --- CLZ_NORM_EVEN (RSQRT): RsqrtU32.eval_int ------------------------------
I64 eval_clz_norm_even(const LookupTable& table, const sfu::SfuDescriptor& d,
                       uint32_t rs1_val) {
    const uint32_t segs = d.segs();
    const uint32_t log2h = d.log2segs - 1;   // log2(segs/2)
    const uint32_t fw = sfu::kClzFracWidth;  // 12
    uint64_t u = static_cast<uint64_t>(rs1_val);
    I64 e = clz32_msb(u);
    I64 s = (31 - e) & ~I64(1);              // even left-shift
    I64 m4 = static_cast<I64>(u << s);       // Q2.30, value in [1, 4)
    I64 t = (30 - s) >> 1;                    // u = m4 * 4^t
    I64 hi = (m4 >> 31) & 1;                   // 1 iff m4 in [2, 4)
    I64 off = hi ? (m4 - (I64(1) << 31)) : (m4 - (I64(1) << 30));
    I64 span = hi ? 31 : 30;
    I64 k = (off >> (span - static_cast<I64>(log2h)))
            + hi * static_cast<I64>(segs / 2);
    I64 f = (off >> (span - static_cast<I64>(log2h) - static_cast<I64>(fw)))
            & ((I64(1) << fw) - 1);
    Segment seg = read_segment(table, d, k);
    I64 interp = pwl_interp(seg.base, seg.slope, f, fw);   // Q0.16
    return interp << (15 - t);                              // Q0.31
}

// --- CLAMP (sigmoid family): SigmoidFamily.eval_int ------------------------
I64 eval_clamp(const LookupTable& table, const sfu::SfuDescriptor& d,
               uint32_t rs1_val) {
    const uint32_t f_in = d.f_in;
    const uint32_t log2s = d.log2segs;
    const uint32_t aux = d.aux;              // log2 of domain bound (== 3 -> 8)
    const uint32_t fw = f_in + aux - log2s;
    I64 x = static_cast<I64>(static_cast<int32_t>(rs1_val));  // signed input
    bool neg = x < 0;
    I64 xa = x < 0 ? -x : x;
    I64 bound_lsb = (I64(1) << aux) << f_in;  // (2^aux) << f_in  (= 8 << f_in)
    bool over = xa >= bound_lsb;
    I64 xc = xa < (bound_lsb - 1) ? xa : (bound_lsb - 1);
    I64 k = xc >> fw;
    I64 f = xc & ((I64(1) << fw) - 1);
    Segment seg = read_segment(table, d, k);
    I64 y = pwl_interp(seg.base, seg.slope, f, fw);
    switch (d.sym) {
        case sfu::SymMode::GLU:
            // out fmt == in fmt (Q(.)f_in): the -|x| fixup needs no shift.
            // Linear overflow substitutes the UNCLAMPED |x| for the interpolant
            // (bypassing the table), so the fold yields y = x for x > +bound and
            // y = 0 for x < -bound.
            if (d.overflow_linear && over) y = xa;
            if (neg) y = y - xa;
            break;
        case sfu::SymMode::ODD:
            if (neg) y = -y;
            break;
        case sfu::SymMode::COMPL:
            if (neg) y = static_cast<I64>(sfu::kComplOneQ15) - y;
            break;
        default:
            break;
    }
    return y;
}

// --- WRAP (SIN / COS): SinTurns.eval_int, with AUX quarter-turn phase offset -
I64 eval_wrap(const LookupTable& table, const sfu::SfuDescriptor& d,
              uint32_t rs1_val) {
    const uint32_t log2s = d.log2segs;
    const uint32_t fw = 14 - log2s;          // quarter phase is Q0.14
    // AUX quarter-turns of phase offset (0 = sin, 1 = cos) folded in PRE.
    I64 p = (static_cast<I64>(rs1_val) + (static_cast<I64>(d.aux) << 14)) & 0xFFFF;
    I64 quad = p >> 14;
    I64 r = p & 0x3FFF;
    I64 t = (quad & 1) ? ((I64(1) << 14) - r) : r;
    I64 sat = t >> 14;                        // t == 2^14 -> exactly 1.0
    if (t > (I64(1) << 14) - 1) t = (I64(1) << 14) - 1;
    I64 k = t >> fw;
    I64 f = t & ((I64(1) << fw) - 1);
    Segment seg = read_segment(table, d, k);
    I64 y = pwl_interp(seg.base, seg.slope, f, fw);
    if (sat == 1) y = (I64(1) << 14);         // quarter-point saturation
    return (quad >= 2) ? -y : y;              // S Q1.14
}

}  // namespace

uint32_t sfu_evaluate(const LookupTable& table, uint8_t func_id,
                      uint32_t rs1_val) {
    sfu::SfuDescriptor d = sfu::decode_descriptor(table.descriptor(func_id));
    I64 result;
    switch (d.pre) {
        case sfu::PreMode::RAW:
            // Bypass: entry returned verbatim (legacy TLOOKUP over the region).
            return table.read(d.table_base + rs1_val);
        case sfu::PreMode::EXP_SPLIT:
            result = eval_exp_split(table, d, rs1_val);
            break;
        case sfu::PreMode::CLZ_NORM:
            result = eval_clz_norm(table, d, rs1_val);
            break;
        case sfu::PreMode::CLZ_NORM_EVEN:
            result = eval_clz_norm_even(table, d, rs1_val);
            break;
        case sfu::PreMode::CLAMP:
            result = eval_clamp(table, d, rs1_val);
            break;
        case sfu::PreMode::WRAP:
            result = eval_wrap(table, d, rs1_val);
            break;
        default:
            result = 0;
            break;
    }
    return static_cast<uint32_t>(result);
}

}  // namespace gpu_sim
