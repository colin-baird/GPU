#!/usr/bin/env python3
"""SFU accuracy model and table generator (plan: warmly-saturating-otter).

Bit-exact Python model of the proposed piecewise-linear (PWL) SFU datapath:

    PRE (clamp / CLZ-normalize / int-frac split / phase wrap, symmetry fold)
      -> segment table lookup: 32b entry = base(16) | slope(16, signed)
      -> DSP interpolate: acc = (base << FW) + slope * f;
                          y = (acc + (1 << (FW-1))) >> FW
      -> POST (barrel shift by sideband, negate / GLU fixup, saturate)

Every arithmetic step below is integer-exact; float is used only to build
tables (host-side job anyway) and to compute reference values for error
measurement.  This file doubles as the production table-image generator, so
the model and the shipped tables cannot drift.

Run `python3 tools/sfu_tablegen.py report` to reproduce the accuracy study
(per-function sweeps + end-to-end softmax / RMSNorm / SwiGLU / RoPE models).
"""

import math
import os
import sys

import numpy as np

I64 = np.int64

# ---------------------------------------------------------------------------
# PWL core (the bit-exact evaluator contract shared with the C++ model)
# ---------------------------------------------------------------------------


def build_table(g, x0, x1, segs, scale, *, sat=65535, signed=False, midfit=True):
    """Build (base, slope) int arrays for g over [x0, x1] with `segs` segments.

    base[k] = round(g(x_k) * scale); slope[k] = base[k+1] - base[k]
    (endpoint interpolant, so the PWL is continuous and hits the sampled
    endpoints).  With midfit=True the base is shifted by half the chord error
    at the segment midpoint, splitting the one-sided chord error symmetrically
    (~2x lower max error, still one 16b base).  Slopes must fit int16.
    """
    xs = x0 + (x1 - x0) * np.arange(segs + 1) / segs
    endpoints = np.round(g(xs) * scale).astype(I64)
    base = endpoints[:-1].copy()
    slope = endpoints[1:] - endpoints[:-1]
    if midfit:
        mids = x0 + (x1 - x0) * (np.arange(segs) + 0.5) / segs
        chord_mid = (endpoints[:-1] + endpoints[1:]) / 2.0
        corr = np.round((g(mids) * scale - chord_mid) / 2.0).astype(I64)
        base = base + corr
    lo = -sat - 1 if signed else 0
    base = np.clip(base, lo, sat)
    assert slope.max() < 32768 and slope.min() >= -32768, "slope overflows int16"
    return base, slope


def pwl_eval(base, slope, k, f, fw, rnd=True):
    """acc = (base << FW) + slope*f; y = (acc + half) >> FW.  All int64.

    Alignment convention (load-bearing for model/RTL parity): slope is stored
    in base-LSBs-per-segment and f is the intra-segment fraction in Q0.FW, so
    the product is *always* aligned to base << FW — no per-descriptor
    alignment shift exists.  RTL implements the equivalent fixed-shift form:
    f left-aligned to Q0.16 (zero-padded LSBs), acc = (base << 16) +
    slope*f16, y = (acc + 2^15) >> 16 — bit-identical to this function since
    floor(a/b) == floor(2^k a / 2^k b), with the rounding half OR'd into the
    zero low bits of base << 16 (a free operand fold)."""
    acc = (base[k] << fw) + slope[k] * f
    if fw == 0:
        return acc
    if rnd:
        acc = acc + (1 << (fw - 1))
    return acc >> fw


def rshift_round(v, s):
    """Round-to-nearest right shift by per-element amounts s >= 0."""
    v = v.astype(I64)
    s = s.astype(I64)
    half = np.where(s > 0, I64(1) << np.maximum(s - 1, 0), 0)
    return (v + half) >> s


def clz32_msb(u):
    """MSB position e (so u = m * 2^e, m in [1,2)) for u >= 1, vectorized."""
    m, e = np.frexp(u.astype(np.float64))  # exact for u < 2^53
    return (e - 1).astype(I64)


# ---------------------------------------------------------------------------
# Function datapaths (bit-exact)
# ---------------------------------------------------------------------------


class Exp2Neg:
    """EXP2NEG: y = 2^(-u) for the softmax path (x - max <= 0 always, so the
    input is the unsigned magnitude u = -x, a u16 in U(16-F_IN).F_IN).  With
    F_IN = 11 the domain is [0, 32): beyond u ~ 17 the Q0.15 output rounds to
    a true 0, so tails underflow naturally instead of piling up phantom mass
    at a clamp boundary (the failure mode of a [-16, 0] signed clamp).
    Split u = i + f (i integer, f in [0,1)), table 2^(1-f)... stored directly
    as 2^-f in (0.5, 1] Q0.16, POST: >> i with rounding.  Output Q0.16."""

    def __init__(self, f_in=11, segs=128, midfit=True):
        assert f_in >= int(math.log2(segs))
        self.f_in, self.segs = f_in, segs
        self.log2s = int(math.log2(segs))
        self.fw = f_in - self.log2s
        self.base, self.slope = build_table(
            lambda f: np.exp2(-f), 0.0, 1.0, segs, 1 << 16, sat=65535,
            midfit=midfit)

    def eval_int(self, u_int):
        """u_int: unsigned ints in units of 2^-F_IN (u16 range)."""
        u = np.clip(u_int.astype(I64), 0, 65535)
        i = u >> self.f_in                       # integer part
        frac = u & ((1 << self.f_in) - 1)        # Q0.F_IN in [0,1)
        k = frac >> self.fw
        f = frac & ((1 << self.fw) - 1)
        mant = pwl_eval(self.base, self.slope, k, f, self.fw)  # Q0.16 of 2^-f
        return rshift_round(mant, i)             # Q0.16

    def quantize(self, u):
        return np.round(u * (1 << self.f_in)).astype(I64)


class RecipU32:
    """1/u for u32 >= 1.  CLZ normalize m in [1,2), table 1/m as Q0.16
    (1.0 saturates to 65535), POST shift into Q0.31: y = interp << (15-e)
    or >> (e-15)."""

    def __init__(self, segs=128, fw=12, midfit=True):
        self.segs, self.fw = segs, fw
        self.log2s = int(math.log2(segs))
        self.base, self.slope = build_table(
            lambda m: 1.0 / m, 1.0, 2.0, segs, 1 << 16, sat=65535, midfit=midfit)

    def eval_norm(self, u):
        """NORM_PACK POST mode: (mantissa Q0.16 of 1/m, exponent e), which
        hardware packs as rd = (e << 16) | mant.  Preserves the full ~16-bit
        relative precision at ANY input magnitude; the consumer applies the
        shift after its multiply.  This exists because the fixed Q0.31 output
        collapses to 31-e significant bits — ~4 bits for a flat 4K softmax
        row's sum — and that error is a *row-scale* error on attention."""
        u = u.astype(I64)
        e = clz32_msb(u)
        mbits = u << (31 - e)                    # Q1.31 mantissa, MSB at 31
        below = mbits & ((I64(1) << 31) - 1)     # fraction below leading 1
        k = below >> (31 - self.log2s)
        f = (below >> (31 - self.log2s - self.fw)) & ((1 << self.fw) - 1)
        return pwl_eval(self.base, self.slope, k, f, self.fw), e

    def eval_int(self, u):
        interp, e = self.eval_norm(u)            # Q0.16 of 1/m
        sh = e - 15
        return np.where(sh >= 0, rshift_round(interp, np.maximum(sh, 0)),
                        interp << np.maximum(-sh, 0))            # Q0.31


class RsqrtU32:
    """rsqrt(u) for u32 >= 1.  Even-forced CLZ normalize m4 in [1,4) split as
    two piecewise-uniform halves ([1,2): segs/2 fine, [2,4): segs/2 coarse —
    finer where curvature is larger), table m4^-1/2 as Q0.16, POST left shift
    into Q0.31."""

    def __init__(self, segs=128, fw=12, midfit=True):
        self.segs, self.fw = segs, fw
        half = segs // 2
        self.log2h = int(math.log2(half))
        b_lo, s_lo = build_table(lambda m: m ** -0.5, 1.0, 2.0, half,
                                 1 << 16, sat=65535, midfit=midfit)
        b_hi, s_hi = build_table(lambda m: m ** -0.5, 2.0, 4.0, half,
                                 1 << 16, sat=65535, midfit=midfit)
        self.base = np.concatenate([b_lo, b_hi])
        self.slope = np.concatenate([s_lo, s_hi])

    def eval_int(self, u):
        u = u.astype(I64)
        e = clz32_msb(u)
        s = (31 - e) & ~I64(1)                   # even left-shift
        m4 = u << s                              # Q2.30, value in [1,4)
        t = (30 - s) >> 1                        # u = m4 * 4^t
        hi = (m4 >> 31) & 1                      # 1 iff m4 in [2,4)
        off = np.where(hi == 1, m4 - (I64(1) << 31), m4 - (I64(1) << 30))
        span = np.where(hi == 1, 31, 30)         # log2 of half-range width
        k = (off >> (span - self.log2h)) + hi * (self.segs // 2)
        f = (off >> (span - self.log2h - self.fw)) & ((1 << self.fw) - 1)
        interp = pwl_eval(self.base, self.slope, k, f, self.fw)  # Q0.16
        return interp << (15 - t)                # Q0.31


class SigmoidFamily:
    """CLAMP-mode functions on |x| in [0, 8) with a symmetry fold.
    Input signed Q(.)F_IN (int16-grade), output int in `out_scale` units.
    sym: 'glu'  -> f(-x) = f(x) - x   (SiLU, GELU; needs out fmt == in fmt)
         'odd'  -> f(-x) = -f(x)      (tanh)
         'compl'-> f(-x) = 1 - f(x)   (sigmoid)
    Overflow above the clamp: 'linear' (y = x; GLU family) or 'flat'."""

    def __init__(self, g, f_in=11, segs=128, out_frac=None, sym='glu',
                 signed_base=True, midfit=True, overflow='linear'):
        self.f_in, self.segs, self.sym, self.overflow = f_in, segs, sym, overflow
        self.out_frac = f_in if out_frac is None else out_frac
        self.log2s = int(math.log2(segs))
        self.fw = f_in + 3 - self.log2s          # domain [0,8) = 2^(F_IN+3) LSBs
        self.base, self.slope = build_table(
            g, 0.0, 8.0, segs, 1 << self.out_frac,
            sat=32767 if signed_base else 65535, signed=signed_base,
            midfit=midfit)

    def eval_int(self, x_int):
        x = x_int.astype(I64)
        neg = x < 0
        xa = np.abs(x)
        over = xa >= (8 << self.f_in)
        xc = np.minimum(xa, (8 << self.f_in) - 1)
        k = xc >> self.fw
        f = xc & ((1 << self.fw) - 1)
        y = pwl_eval(self.base, self.slope, k, f, self.fw)
        if self.sym == 'glu':
            # out fmt == in fmt required so the -|x| fixup needs no shift
            assert self.out_frac == self.f_in
            if self.overflow == 'linear':
                # Overflow substitutes the *unclamped* |x| for the interpolant
                # (bypassing the table read); the GLU fixup below then yields
                # y=x for x > +8 and y=0 for x < -8 — both correct limits.
                # The trap this rule forecloses: clamp-into-table followed by
                # subtracting the unclamped |x| gives f(8)-|x| ~ -(|x|-8) on
                # the folded negative branch, which is catastrophically wrong.
                y = np.where(over, xa, y)
            y = np.where(neg, y - xa, y)
        elif self.sym == 'odd':
            y = np.where(neg, -y, y)
        elif self.sym == 'compl':
            y = np.where(neg, (1 << self.out_frac) - y, y)
        return y


class SinTurns:
    """sin(2*pi*p) for phase p in Q0.16 'turns' (uint16).  Wrap = bit mask,
    quarter-wave fold, table sin over [0, 1/4) turn, output S Q1.14."""

    def __init__(self, segs=64, midfit=True):
        self.segs = segs
        self.log2s = int(math.log2(segs))
        self.fw = 14 - self.log2s                # quarter phase is Q0.14
        self.base, self.slope = build_table(
            lambda t: np.sin(2 * np.pi * t / 4.0), 0.0, 1.0, segs,
            1 << 14, sat=32767, signed=True, midfit=midfit)

    def eval_int(self, p):
        p = p.astype(I64) & 0xFFFF
        quad = p >> 14
        r = p & 0x3FFF
        t = np.where(quad & 1 == 1, (1 << 14) - r, r)
        sat = t >> 14                            # t == 2^14 -> exactly 1.0
        t = np.minimum(t, (1 << 14) - 1)
        k = t >> self.fw
        f = t & ((1 << self.fw) - 1)
        y = pwl_eval(self.base, self.slope, k, f, self.fw)
        y = np.where(sat == 1, 1 << 14, y)
        return np.where(quad >= 2, -y, y)        # S Q1.14


class Log2U32:
    """log2(u) for u32 >= 1: CLZ normalize, table log2(m) on [1,2) as Q0.16,
    POST adds exponent: output U Q5.16."""

    def __init__(self, segs=64, fw=12, midfit=True):
        self.segs, self.fw = segs, fw
        self.log2s = int(math.log2(segs))
        self.base, self.slope = build_table(
            np.log2, 1.0, 2.0, segs, 1 << 16, sat=65535, midfit=midfit)

    def eval_int(self, u):
        u = u.astype(I64)
        e = clz32_msb(u)
        below = (u << (31 - e)) & ((I64(1) << 31) - 1)
        k = below >> (31 - self.log2s)
        f = (below >> (31 - self.log2s - self.fw)) & ((1 << self.fw) - 1)
        interp = pwl_eval(self.base, self.slope, k, f, self.fw)
        return (e << 16) + interp


# ---------------------------------------------------------------------------
# Reference functions
# ---------------------------------------------------------------------------

def silu(x):
    return x / (1.0 + np.exp(-x))


def gelu(x):
    return x * 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def fmt(v):
    return f"{v:9.3e}"


def per_function_sweeps():
    print("=" * 78)
    print("PER-FUNCTION ERROR SWEEPS (exhaustive over representable inputs "
          "where the input space is 16-bit; sampled for u32 inputs)")
    print("=" * 78)

    # --- EXP2NEG: exhaustive over all u16 inputs ---------------------------
    print("\nEXP2NEG y=2^-u (u16 input U(16-F).F, output Q0.16; exhaustive; "
          "error vs exact 2^-u of the representable input — table error only; "
          "rel where y > 2^-4)")
    print(f"{'F_IN':>5} {'range':>6} {'segs':>5} {'midfit':>7} {'max_abs':>10} "
          f"{'rms_abs':>10} {'max_rel@y>1/16':>15}")
    for f_in in (10, 11, 12):
        for segs in (64, 128, 256):
            for midfit in (False, True):
                dp = Exp2Neg(f_in=f_in, segs=segs, midfit=midfit)
                u_int = np.arange(0, 65536, dtype=I64)
                y = dp.eval_int(u_int).astype(np.float64) / (1 << 16)
                ref = np.exp2(-u_int / (1 << f_in))
                err = np.abs(y - ref)
                big = ref > 2 ** -4
                rel = (err[big] / ref[big]).max()
                mono = bool(np.all(np.diff(dp.eval_int(u_int)) <= 0))
                print(f"{f_in:>5} {1 << (16 - f_in):>6} {segs:>5} "
                      f"{str(midfit):>7} {fmt(err.max())} "
                      f"{fmt(np.sqrt((err**2).mean()))} {fmt(rel)}"
                      f"{'' if mono else '  NOT MONOTONE'}")

    # --- RECIP / RSQRT / LOG2: log-uniform u32 sample + boundaries ---------
    rng = np.random.default_rng(7)
    u = np.unique(np.concatenate([
        np.round(np.exp2(rng.uniform(0, 31, 400_000))).astype(I64),
        np.arange(1, 4096, dtype=I64),
        (I64(1) << np.arange(1, 31)) - 1, (I64(1) << np.arange(1, 31)),
        (I64(1) << np.arange(1, 31)) + 1,
    ]))
    u = u[(u >= 1) & (u < (I64(1) << 31))]

    print("\nRECIP (Q0.31 out; 'mant_rel' = table-quality error of the Q0.16 "
          "mantissa vs 1/m;\n  'rel@u<2^20' = full-path relative error where "
          "the Q0.31 output has headroom.\n  For larger u the error floor is "
          "the Q0.31 output LSB itself — at most 0.5 ULP after\n  the POST "
          "rounding shift — which is what the consumer (softmax p=e*r) "
          "actually sees.)")
    print(f"{'segs':>5} {'FW':>3} {'midfit':>7} {'mant_rel':>10} "
          f"{'rel@u<2^20':>11} {'max_ulp_err':>12}")
    for segs in (64, 128, 256):
        for midfit in (False, True):
            dp = RecipU32(segs=segs, midfit=midfit)
            yq = dp.eval_int(u).astype(np.float64)
            ref_q = 2.0 ** 31 / u.astype(np.float64)
            ulp = np.abs(yq - ref_q)
            # mantissa-level: strip the exponent shift back off
            e = clz32_msb(u)
            mant = u.astype(np.float64) / np.exp2(e.astype(np.float64))
            mrel = np.abs(yq * np.exp2(e.astype(np.float64) - 31.0) * mant - 1.0)
            mrel = mrel[e <= 15]         # left-shift region: no POST rounding
            small = u < (1 << 20)
            rel = (ulp[small] / ref_q[small]).max()
            print(f"{segs:>5} {dp.fw:>3} {str(midfit):>7} "
                  f"{fmt(mrel.max())} {fmt(rel)} {ulp.max():>12.2f}")

    print("\nRSQRT (output Q0.31, relative error vs u^-1/2; split-domain "
          "[1,2)+[2,4) table)")
    print(f"{'segs':>5} {'FW':>3} {'midfit':>7} {'max_rel':>10} {'rms_rel':>10}")
    for segs in (64, 128, 256):
        for midfit in (False, True):
            dp = RsqrtU32(segs=segs, midfit=midfit)
            y = dp.eval_int(u).astype(np.float64) / 2 ** 31
            ref = u.astype(np.float64) ** -0.5
            rel = np.abs(y / ref - 1.0)
            print(f"{segs:>5} {dp.fw:>3} {str(midfit):>7} "
                  f"{fmt(rel.max())} {fmt(np.sqrt((rel**2).mean()))}")

    print("\nLOG2 (output Q5.16, abs error vs log2 u)")
    for segs in (64, 128):
        dp = Log2U32(segs=segs)
        y = dp.eval_int(u).astype(np.float64) / 2 ** 16
        err = np.abs(y - np.log2(u.astype(np.float64)))
        print(f"  segs={segs:>4}  max_abs={fmt(err.max())}  "
              f"rms={fmt(np.sqrt((err**2).mean()))}")

    # --- Sigmoid family: exhaustive over int16 Q4.11 -----------------------
    print("\nSIGMOID FAMILY (exhaustive over all int16 inputs, Q4.11; error "
          "vs exact f(x_repr))")
    print(f"{'fn':>8} {'segs':>5} {'out fmt':>8} {'max_abs':>10} "
          f"{'rms_abs':>10} {'note'}")
    x_int = np.arange(-32768, 32768, dtype=I64)
    xf = x_int / (1 << 11)
    cases = [
        ("silu", silu, dict(sym='glu'), 'Q4.11'),
        ("gelu", gelu, dict(sym='glu'), 'Q4.11'),
        ("tanh", np.tanh, dict(sym='odd', out_frac=14, overflow='flat'),
         'Q1.14'),
        ("sigmoid", sigmoid, dict(sym='compl', out_frac=15,
                                  signed_base=False, overflow='flat'),
         'Q0.15'),
    ]
    for name, g, kw, ofmt in cases:
        for segs in (64, 128, 256):
            dp = SigmoidFamily(g, f_in=11, segs=segs, **kw)
            y = dp.eval_int(x_int).astype(np.float64) / (1 << dp.out_frac)
            ref = g(xf)
            err = np.abs(y - ref)
            note = ""
            if name in ("silu", "gelu"):
                inside = np.abs(xf) < 8
                note = (f"in-range max {fmt(err[inside].max())}, "
                        f"overflow max {fmt(err[~inside].max())}")
            print(f"{name:>8} {segs:>5} {ofmt:>8} {fmt(err.max())} "
                  f"{fmt(np.sqrt((err**2).mean()))}  {note}")

    # --- SIN over all 2^16 phases ------------------------------------------
    print("\nSIN (exhaustive over all Q0.16 turn phases, output Q1.14)")
    p = np.arange(0, 1 << 16, dtype=I64)
    for segs in (32, 64, 128):
        dp = SinTurns(segs=segs)
        y = dp.eval_int(p).astype(np.float64) / (1 << 14)
        ref = np.sin(2 * np.pi * p / 65536.0)
        err = np.abs(y - ref)
        print(f"  segs={segs:>4}  max_abs={fmt(err.max())}  "
              f"rms={fmt(np.sqrt((err**2).mean()))}")


# ---------------------------------------------------------------------------
# End-to-end kernels
# ---------------------------------------------------------------------------

def softmax_run(f_in, segs_exp, segs_recip, dist, sigma, n, trials, rng):
    """One softmax config; returns worst-case metrics over `trials`."""
    exp2 = Exp2Neg(f_in=f_in, segs=segs_exp)
    recip = RecipU32(segs=segs_recip)
    log2e = math.log2(math.e)
    kl_hw = kl_inq = dmax = dmax8 = psum = att_a = att_b = 0.0
    att_bn = sc_b = sc_bn = 0.0
    for _ in range(trials):
        if sigma == 'uniform':
            x = np.zeros(n)                      # exact flat attention row
        elif sigma is not None:
            x = rng.normal(0, sigma, n)
        else:
            x = rng.normal(0, 1, n)
            x[rng.integers(n)] += 10.0
        p_ref = np.exp(x - x.max())
        p_ref /= p_ref.sum()
        # input quantization only (exact math after the u16 requant)
        u_int = np.clip(np.round((x.max() - x) * log2e * (1 << f_in)),
                        0, 65535).astype(I64)
        p_inq = np.exp2(-u_int / (1 << f_in))
        p_inq /= p_inq.sum()
        # full bit-exact pipeline
        e = exp2.eval_int(u_int)                      # Q0.16
        s = e.sum()                                   # u32
        r = recip.eval_int(np.array([s], dtype=I64))[0]  # Q0.31 of 1/s
        # p = e/s (unit-free int ratio) -> p_q15 = e*r*2^15/2^31 = (e*r)>>16.
        # e*r <= e * 2^31/s <= 2^31 since s >= max(e): fits u32 — one 32x32
        # multiply, take bits [30:16].  u8 probs for tensor-core P: >> 23.
        assert int((e * r).max()) < 2 ** 32
        p_q15 = rshift_round(e * r, np.full(n, 16, dtype=I64))
        p_u8 = np.clip(rshift_round(e * r, np.full(n, 23, dtype=I64)), 0, 255)
        p_hw = p_q15 / (1 << 15)
        # KL floored at the Q0.15 half-ULP: below that the *format* cannot
        # represent the prob, so flooring at 1e-12 would charge the SFU for
        # format-inherent tail truncation.
        eps = 2.0 ** -17
        kl_hw = max(kl_hw, float(np.sum(
            p_ref * np.log((p_ref + eps) / (p_hw + eps)))))
        kl_inq = max(kl_inq, float(np.sum(
            p_ref * np.log((p_ref + eps) / (p_inq + eps)))))
        dmax = max(dmax, float(np.abs(p_hw - p_ref).max()))
        dmax8 = max(dmax8, float(np.abs(p_u8 / 256.0 - p_ref).max()))
        psum = max(psum, abs(float(p_hw.sum()) - 1.0))
        # Attention-output error, v ~ int8.  Scheme A: normalized u8 probs
        # (flat/long rows fall below the u8 LSB and zero out).  Scheme B:
        # max-scaled P = e >> 8 (e is already relative to the row max), with
        # 1/sum folded into the epilog rescale via one RECIP — the
        # FlashAttention-style INT8 layout; preserves relative precision.
        v = rng.integers(-127, 128, n).astype(I64)
        out_ref = float(p_ref @ v)
        out_a = float(p_u8 @ v) / 256.0
        p_b = rshift_round(e, np.full(n, 8, dtype=I64))
        out_b = float(p_b @ v) * (256.0 * r / 2 ** 31)
        # Scheme B with RECIP's NORM_PACK output: epilog is (num*mant) >>
        # (8+es) — integer multiply plus one data-dependent shift per row.
        mant_a, es_a = recip.eval_norm(np.array([s], dtype=I64))
        mant, es = int(mant_a[0]), int(es_a[0])
        num = int(p_b @ v)
        # Shift by es only (not 8+es): the epilog keeps 8 guard bits ahead of
        # the final int8 requant, as a real kernel would.
        out_bn = float(rshift_round(np.array([num * mant], dtype=I64),
                                    np.array([es], dtype=I64))[0]) / 256.0
        vs = float(np.sqrt((v.astype(np.float64) ** 2).mean()))
        att_a = max(att_a, abs(out_a - out_ref) / vs)
        att_b = max(att_b, abs(out_b - out_ref) / vs)
        att_bn = max(att_bn, abs(out_bn - out_ref) / vs)
        # Row-scale error: the uniform gain the reciprocal applies to the
        # whole row.  KL and per-element dp are blind to it (scaling
        # preserves the distribution shape) — this is finding-1's metric.
        sc_b = max(sc_b, abs(r * s / 2.0 ** 31 - 1.0))
        sc_bn = max(sc_bn, abs(mant * s / 2.0 ** (16 + es) - 1.0))
    return kl_hw, kl_inq, dmax, dmax8, psum, att_a, att_b, att_bn, sc_b, sc_bn


def softmax_e2e(f_in=11, segs_exp=128, segs_recip=128, trials=200):
    rng = np.random.default_rng(3)
    print(f"\nSOFTMAX end-to-end (EXP2NEG in U{16 - f_in}.{f_in}/"
          f"{segs_exp}seg, RECIP {segs_recip}seg, probs Q0.15 and u8 Q0.8; "
          f"worst over {trials} trials each)")
    print("  attn(A/B/Bn) = worst attention-output error / rms(v): A = "
          "normalized u8 P; B = max-scaled\n  P (e>>8) with fixed-Q0.31 "
          "RECIP in the epilog; Bn = same with NORM_PACK RECIP.\n"
          "  rscl(B/Bn) = row-scale error of the reciprocal (uniform gain on "
          "the row; invisible to KL).\n  'uniform' rows are exact flat "
          "attention rows; n=3072 puts the sum mid-octave (worst\n  case for "
          "fixed Q0.31), n=4096 lands near an octave boundary (accidentally "
          "benign).")
    print(f"{'dist':>12} {'n':>5} | {'KL(hw)':>9} {'max|dp|':>9} "
          f"{'max|dp|u8':>9} {'|sum-1|':>8} {'attn(A)':>9} {'attn(B)':>9} "
          f"{'attn(Bn)':>9} {'rscl(B)':>8} {'rscl(Bn)':>9}")
    for dist, sigma, ns in (("N(0,1)", 1.0, (128, 1024, 4096)),
                            ("N(0,3)", 3.0, (128, 1024, 4096)),
                            ("N(0,6)", 6.0, (128, 1024, 4096)),
                            ("peaked", None, (128, 1024, 4096)),
                            ("uniform", 'uniform', (128, 1536, 3072, 4096))):
        for n in ns:
            (kl_hw, kl_inq, dmax, dmax8, psum, att_a, att_b, att_bn,
             sc_b, sc_bn) = softmax_run(
                f_in, segs_exp, segs_recip, dist, sigma, n, trials, rng)
            print(f"{dist:>12} {n:>5} | {fmt(kl_hw)} {fmt(dmax)} "
                  f"{fmt(dmax8)} {psum:8.1e} {fmt(att_a)} {fmt(att_b)} "
                  f"{fmt(att_bn)} {sc_b:8.1e} {sc_bn:9.1e}")
    # Clamp-range ablation: U4.12 (domain [0,16)) forces every tail element
    # to u ~ 16 where the output still rounds to 1 LSB -> phantom tail mass.
    print("  clamp-range ablation, worst case N(0,3) n=4096:")
    for fi in (11, 12):
        kl_hw, _, dmax, _, psum, *_ = softmax_run(
            fi, segs_exp, segs_recip, "N(0,3)", 3.0, 4096, 50, rng)
        print(f"    U{16 - fi}.{fi} (domain [0,{1 << (16 - fi)})): "
              f"KL(hw)={fmt(kl_hw)}  max|dp|={fmt(dmax)}  |sum-1|={psum:.1e}")


def rmsnorm_e2e(segs=128, trials=200):
    """INT8-in RMSNorm: xq int8 -> ssq (u32) -> RSQRT (Q0.31) -> y = xq * r,
    requant to int8 with the exact combined scale (absorbs sqrt(d)).
    Compared against float64 RMSNorm quantized to the same int8 grid."""
    dp = RsqrtU32(segs=segs)
    rng = np.random.default_rng(11)
    print(f"\nRMSNORM end-to-end (int8 activations, RSQRT {segs}seg; "
          f"worst over {trials} trials; err in int8 LSBs)")
    print(f"{'dist':>18} {'d':>5} | {'max|err|LSB':>12} {'rms LSB':>9} "
          f"{'vs int-ideal max':>17}")
    for d in (1024, 4096):
        for outliers in (False, True):
            emax = erms = eiso = 0.0
            for _ in range(trials):
                x = rng.normal(0, 1.0, d)
                if outliers:
                    idx = rng.integers(0, d, 4)
                    x[idx] *= 25.0
                sx = np.abs(x).max() / 127.0
                xq = np.clip(np.round(x / sx), -127, 127).astype(I64)
                ssq = (xq * xq).sum()
                assert ssq < 2 ** 31
                r = dp.eval_int(np.array([ssq], dtype=I64))[0]  # Q0.31
                # y = x / rms(x); combined scale folds sx, sqrt(d), 2^-31
                y_ref = x / np.sqrt((x * x).mean())
                sy = np.abs(y_ref).max() / 127.0
                # xq*r ~= x * 2^31 / (sqrt(d)*rms(x)); scale maps that to /sy
                scale = math.sqrt(d) / (2 ** 31) / sy
                yq_hw = np.clip(np.round(xq * r * scale), -127, 127)
                yq_ref = np.clip(np.round(y_ref / sy), -127, 127)
                r_ideal = 2 ** 31 / math.sqrt(ssq)
                yq_ideal = np.clip(np.round(xq * r_ideal * scale), -127, 127)
                err = np.abs(yq_hw - yq_ref)
                emax = max(emax, float(err.max()))
                erms = max(erms, float(np.sqrt((err ** 2).mean())))
                eiso = max(eiso, float(np.abs(yq_hw - yq_ideal).max()))
            name = ("N(0,1)+outliers" if outliers else "N(0,1)")
            print(f"{name:>18} {d:>5} | {emax:>12.2f} {erms:>9.3f} "
                  f"{eiso:>17.2f}")


def swiglu_e2e(segs=128, trials=100):
    """SwiGLU gate: silu_hw(x) * y requantized to int8 vs float.  The input
    Q-format is the interesting axis: Q(15-F).F clips |x| at 2^(15-F), and
    SiLU is not scale-invariant, so activations must land on the descriptor's
    fixed grid — outlier tails trade against resolution."""
    rng = np.random.default_rng(23)
    print(f"\nSWIGLU end-to-end (SiLU {segs}seg, gate*up requant to int8; "
          f"worst over {trials} trials of d=4096)")
    print(f"{'dist':>14} {'in fmt':>7} {'clip@':>6} | "
          f"{'max|err|LSB':>12} {'rms LSB':>9}")
    for f_in in (10, 11, 12):
        dp = SigmoidFamily(silu, f_in=f_in, segs=segs, sym='glu')
        for name, sig, tail in (("N(0,2)", 2.0, False),
                                ("N(0,2)+tails", 2.0, True)):
            emax = erms = 0.0
            for _ in range(trials):
                x = rng.normal(0, sig, 4096)
                y = rng.normal(0, sig, 4096)
                if tail:
                    x[rng.integers(0, 4096, 8)] *= 6.0
                xq = np.round(x * (1 << f_in)).astype(I64)
                xq = np.clip(xq, -32768, 32767)
                g_hw = dp.eval_int(xq) / (1 << f_in)
                ref = silu(x) * y
                so = max(np.abs(ref).max(), 1e-9) / 127.0
                oq_hw = np.clip(np.round(g_hw * y / so), -127, 127)
                oq_ref = np.clip(np.round(ref / so), -127, 127)
                err = np.abs(oq_hw - oq_ref)
                emax = max(emax, float(err.max()))
                erms = max(erms, float(np.sqrt((err ** 2).mean())))
            print(f"{name:>14} {f'Q{15-f_in}.{f_in}':>7} "
                  f"{f'±{1 << (15 - f_in)}':>6} | {emax:>12.2f} {erms:>9.3f}")


def rope_e2e(segs=64, d_head=64, trials=200):
    """RoPE via SFU SIN/COS: phase = (m * w_i mod 2^32) >> 16 (w_i = per-dim
    Q0.32 turn rate), rotate int8 q/k with Q1.14 sin/cos, requant to int8,
    compare attention scores (q.k) against float rotation."""
    dp = SinTurns(segs=segs)
    rng = np.random.default_rng(31)
    half = d_head // 2
    inv_freq = 10000.0 ** (-np.arange(half) / half)
    w = np.round(inv_freq / (2 * np.pi) * 2 ** 32).astype(np.uint64)
    print(f"\nROPE end-to-end (SIN/COS {segs}seg Q1.14, phase Q0.16 turns, "
          f"d_head={d_head}; worst over {trials} trials).\n  Scores "
          f"normalized by |q||k|; 'fp-sincos' baseline rotates with float "
          f"sin/cos then rounds\n  to the same integer grid — the irreducible "
          f"rounding floor of storing rotated q/k.")
    print(f"{'positions':>12} | {'score err hw':>13} {'score err fp':>13} "
          f"{'q\' max LSB err':>15}")
    for mmax in (2048, 32768):
        srel = srel_fp = qerr = 0.0
        for _ in range(trials):
            m1, m2 = rng.integers(0, mmax, 2)
            q = rng.integers(-127, 128, d_head).astype(I64)
            k = rng.integers(-127, 128, d_head).astype(I64)

            def rotate_hw(v, m):
                phase = ((np.uint64(m) * w) >> np.uint64(16)).astype(I64) & 0xFFFF
                s = dp.eval_int(phase)
                c = dp.eval_int((phase + 0x4000) & 0xFFFF)
                lo, hi = v[:half], v[half:]
                ro_lo = rshift_round(lo * c - hi * s, np.full(half, 14, I64))
                ro_hi = rshift_round(lo * s + hi * c, np.full(half, 14, I64))
                return np.concatenate([ro_lo, ro_hi])

            def rotate_ref(v, m):
                ang = m * inv_freq
                c, s = np.cos(ang), np.sin(ang)
                lo, hi = v[:half], v[half:]
                return np.concatenate([lo * c - hi * s, lo * s + hi * c])

            qh, kh = rotate_hw(q, m1), rotate_hw(k, m2)
            qr = rotate_ref(q.astype(float), m1)
            kr = rotate_ref(k.astype(float), m2)
            qfp, kfp = np.round(qr), np.round(kr)
            denom = np.linalg.norm(qr) * np.linalg.norm(kr)
            score_ref = float((qr * kr).sum())
            srel = max(srel, abs(float((qh * kh).sum()) - score_ref) / denom)
            srel_fp = max(srel_fp,
                          abs(float((qfp * kfp).sum()) - score_ref) / denom)
            qerr = max(qerr, float(np.abs(qh - qr).max()))
        print(f"{'m <':>10} {mmax:>5} | {srel:>13.3e} {srel_fp:>13.3e} "
              f"{qerr:>15.2f}")


def budget_summary():
    """Table images are PER-WORKLOAD: descriptors bind function IDs to
    whatever regions the loaded image defines, so no real workload needs all
    nine functions resident, and RAW/user tables get the leftover space."""
    images = {
        "llama (SwiGLU+RMSNorm+RoPE)":
            [("EXP2NEG", 128), ("RECIP", 128), ("RECIP_NORM", 0),
             ("RSQRT", 128), ("SILU", 128), ("SIN", 64), ("LOG2", 64)],
        "gpt2 (GELU+LayerNorm)":
            [("EXP2NEG", 128), ("RECIP", 128), ("RECIP_NORM", 0),
             ("RSQRT", 128), ("GELU", 128), ("TANH", 128), ("LOG2", 64)],
        "bringup (all functions)":
            [("EXP2NEG", 128), ("RECIP", 128), ("RSQRT", 128), ("SILU", 128),
             ("GELU", 128), ("SIGMOID", 128), ("TANH", 128), ("SIN", 64),
             ("LOG2", 64)],
    }
    print("\nTABLE BUDGET — per-workload images (1024-entry BRAM; RECIP_NORM "
          "is a descriptor\nsharing RECIP's table region — 0 extra entries):")
    for name, rows in images.items():
        total = sum(s for _, s in rows)
        fns = ", ".join(f"{n}:{s}" for n, s in rows if s or "NORM" in n)
        print(f"  {name:<28} {total:>4} used, {1024 - total:>3} spare for "
              f"RAW/user tables")
        print(f"      {fns}")


# ---------------------------------------------------------------------------
# Real-workload replay (captures from tools/sfu_capture.py)
# ---------------------------------------------------------------------------

def gelu_tanh(x):
    """GPT-2's NewGELU (tanh approximation) — what that model actually
    computes, and therefore what its workload image's table encodes."""
    return 0.5 * x * (1.0 + np.tanh(
        math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _ragged(z, key):
    vals, lens = z[key + "_vals"], z[key + "_lens"]
    rows, o = [], 0
    for L in lens:
        rows.append(vals[o:o + L].astype(np.float64))
        o += L
    return rows


def _real_softmax(z, exp2, recip):
    log2e = math.log2(math.e)
    octpos = []
    print("  softmax rows (replayed through requant->EXP2NEG->sum->RECIP):")
    print(f"    {'cat':>7} {'rows':>5} | {'max|dp|q15':>10} {'max|dp|u8':>10} "
          f"{'rscl(B)':>9} {'rscl(Bn)':>9} {'oob mass':>9}")
    for cat in ("flat", "peaked", "random"):
        rows = _ragged(z, "softmax__" + cat)
        dq = du = sb = sbn = oob = 0.0
        for dx in rows:
            dx = np.maximum(dx, 0.0)
            if dx.size < 2:
                continue
            p_ref = np.exp(-np.minimum(dx, 700))
            p_ref /= p_ref.sum()
            oob = max(oob, float(p_ref[dx * log2e >= 32.0].sum()))
            u = np.clip(np.round(dx * log2e * (1 << 11)), 0,
                        65535).astype(I64)
            e = exp2.eval_int(u)
            s = int(e.sum())
            r = int(recip.eval_int(np.array([s], dtype=I64))[0])
            mant_a, es_a = recip.eval_norm(np.array([s], dtype=I64))
            mant, es = int(mant_a[0]), int(es_a[0])
            pq15 = rshift_round(e * r, np.full(e.size, 16, I64)) / (1 << 15)
            pu8 = np.clip(rshift_round(e * r, np.full(e.size, 23, I64)),
                          0, 255) / 256.0
            dq = max(dq, float(np.abs(pq15 - p_ref).max()))
            du = max(du, float(np.abs(pu8 - p_ref).max()))
            sb = max(sb, abs(r * s / 2.0 ** 31 - 1.0))
            sbn = max(sbn, abs(mant * s / 2.0 ** (16 + es) - 1.0))
            octpos.append(s / 2.0 ** int(math.floor(math.log2(s))))
        print(f"    {cat:>7} {len(rows):>5} | {fmt(dq)} {fmt(du)} "
              f"{fmt(sb)} {fmt(sbn)} {fmt(oob)}")
    op = np.array(octpos)
    mid = float(((op > 1.25) & (op < 1.75)).mean()) if op.size else 0.0
    print(f"    denominator octave position: {mid:.0%} of rows mid-octave "
          f"(fixed-Q0.31 hazard zone), min |pos-1| = "
          f"{float(np.minimum(op - 1, 2 - op).min()) if op.size else 0:.3f}")


def _real_norm(z, kind, rsqrt):
    d = int(z[f"norm__{kind}__d"])
    print(f"  {kind} rows (int8 quant -> ssq -> RSQRT -> requant int8; "
          f"d={d}):")
    for cat in ("ext", "random"):
        rows = _ragged(z, f"norm__{kind}__" + cat)
        emax = eiso = 0.0
        ssq_max, viol = 0, 0
        for x in rows:
            if kind == "layernorm":
                x = x - x.mean()
            sx = np.abs(x).max() / 127.0
            if sx == 0:
                continue
            xq = np.clip(np.round(x / sx), -127, 127).astype(I64)
            ssq = int((xq * xq).sum())
            ssq_max = max(ssq_max, ssq)
            if ssq >= 2 ** 31:
                viol += 1
                continue
            r = int(rsqrt.eval_int(np.array([max(ssq, 1)], dtype=I64))[0])
            y_ref = x / (np.sqrt((x * x).mean()) + 1e-30)
            sy = np.abs(y_ref).max() / 127.0
            scale = math.sqrt(len(x)) / (2 ** 31) / sy
            yq_hw = np.clip(np.round(xq * r * scale), -127, 127)
            yq_ref = np.clip(np.round(y_ref / sy), -127, 127)
            r_id = 2 ** 31 / math.sqrt(max(ssq, 1))
            yq_id = np.clip(np.round(xq * r_id * scale), -127, 127)
            emax = max(emax, float(np.abs(yq_hw - yq_ref).max()))
            eiso = max(eiso, float(np.abs(yq_hw - yq_id).max()))
        print(f"    {cat:>7} {len(rows):>4} rows | worst |err| "
              f"{emax:.2f} LSB, vs int-ideal {eiso:.2f} LSB, "
              f"ssq_max 2^{math.log2(max(ssq_max, 1)):.1f}"
              f"{', INT32 OVERFLOWS: %d' % viol if viol else ''}")


def _real_act(z, kind):
    pre = f"act__{kind}__"
    edges, hist = z[pre + "hist_edges"], z[pre + "hist"].astype(np.float64)
    out_lo, out_hi = z[pre + "outside"]
    n = float(hist.sum() + out_lo + out_hi)
    centers = (edges[:-1] + edges[1:]) / 2

    def frac(pred):
        return (hist[pred(centers)].sum() +
                (out_hi if pred(np.array([100.0]))[0] else 0) +
                (out_lo if pred(np.array([-100.0]))[0] else 0)) / n

    print(f"  {kind} pre-activations ({int(n):.2e} values observed):")
    print(f"    clip rates: |x|>16 {frac(lambda c: np.abs(c) > 16):.2e} "
          f"(x>16 {frac(lambda c: c > 16):.2e}) | "
          f"|x|>32 {frac(lambda c: np.abs(c) > 32):.2e} "
          f"(x>32 {frac(lambda c: c > 32):.2e}) | "
          f"max|x| {np.abs(z[pre + 'minmax']).max():.1f}")
    g = silu if kind == "silu" else gelu_tanh
    sample = np.concatenate([z[pre + "sample"].astype(np.float64),
                             z[pre + "topmag"].astype(np.float64)])
    for f_in in (11, 10):
        dp = SigmoidFamily(g, f_in=f_in, segs=128, sym='glu')
        lim = 32767 / (1 << f_in)
        xq = np.clip(np.round(sample * (1 << f_in)), -32768, 32767)
        y = dp.eval_int(xq.astype(I64)) / (1 << f_in)
        err = np.abs(y - g(sample))
        inr = np.abs(sample) < lim
        print(f"    Q{15 - f_in}.{f_in}: in-range max err {err[inr].max():.2e}"
              f" (p99.9 {np.percentile(err[inr], 99.9):.1e}), "
              f"beyond-format max err {err[~inr].max() if (~inr).any() else 0:.1f}"
              f" on {int((~inr).sum())} of {sample.size} sampled")


def real_report(capture_dir):
    import glob as g_
    import json
    files = sorted(g_.glob(os.path.join(capture_dir, "*.npz")))
    if not files:
        print(f"no captures in {capture_dir}", file=sys.stderr)
        sys.exit(1)
    exp2, recip, rsqrt = Exp2Neg(), RecipU32(), RsqrtU32()
    for f in files:
        z = np.load(f)
        meta = json.loads(bytes(z["meta"]).decode())
        print("=" * 78)
        print(f"REAL-WORKLOAD REPLAY: {meta['model']} "
              f"({meta['tokens']} tokens, ctx {meta['max_ctx']}, "
              f"{meta['dtype'].split('.')[-1]})")
        print("=" * 78)
        if "softmax__rows_seen" in z.files:
            _real_softmax(z, exp2, recip)
        for kind in ("rmsnorm", "layernorm"):
            if f"norm__{kind}__d" in z.files:
                _real_norm(z, kind, rsqrt)
        for kind in ("silu", "gelu"):
            if f"act__{kind}__n_seen" in z.files:
                _real_act(z, kind)


# ---------------------------------------------------------------------------
# Host image emission (the production artifact — same tables as the model)
# ---------------------------------------------------------------------------
#
# Image layout (AUTHORITATIVE — sim/include/gpu_sim/sfu_descriptor.h mirrors
# this): 1040 little-endian uint32 words.  Words [0..1023] are the table BRAM:
# entry = base[15:0] | slope[31:16] (slope int16, two's complement).  Words
# [1024..1039] are the 16 function descriptors:
#
#   bits [3:0]   PRE   0=RAW 1=CLAMP 2=EXP_SPLIT 3=CLZ_NORM 4=CLZ_NORM_EVEN
#                      5=WRAP
#   bits [5:4]   SYM   0=NONE 1=ODD 2=GLU 3=COMPL
#   bits [8:6]   POST  0=NONE 1=SHR_I 2=SHR_E 3=SHR_E_HALF 4=ADD_E 5=NORM_PACK
#   bit  [9]     OVF   0=flat 1=linear (substitute unclamped |x|, bypass table)
#   bits [13:10] F_IN  input fraction bits (CLAMP / EXP_SPLIT families)
#   bits [17:14] LOG2SEGS
#   bits [27:18] TABLE_BASE (word index)
#   bit  [28]    BASE_UNSIGNED
#   bits [30:29] AUX   CLAMP: log2 of domain bound (CLAMP domain [0, 2^c));
#                      WRAP: phase offset in quarter-turns (0 = sin, 1 = cos)
#   bit  [31]    reserved (0)
#
# An all-zero descriptor decodes as RAW — unconfigured slots behave like
# legacy TLOOKUP over the table region.

PRE = {"RAW": 0, "CLAMP": 1, "EXP_SPLIT": 2, "CLZ_NORM": 3,
       "CLZ_NORM_EVEN": 4, "WRAP": 5}
SYM = {"NONE": 0, "ODD": 1, "GLU": 2, "COMPL": 3}
POST = {"NONE": 0, "SHR_I": 1, "SHR_E": 2, "SHR_E_HALF": 3, "ADD_E": 4,
        "NORM_PACK": 5}


def pack_desc(pre, sym, post, ovf, f_in, log2segs, base, unsigned, aux):
    assert 0 <= base < 1024 and 0 <= f_in < 16 and 0 <= log2segs < 16
    return (PRE[pre] | (SYM[sym] << 4) | (POST[post] << 6) |
            (int(ovf) << 9) | (f_in << 10) | (log2segs << 14) |
            (base << 18) | (int(unsigned) << 28) | (aux << 29))


def emit_image(image_name):
    """Build (words[1040], summary) for a named workload image.  Tables come
    from the SAME datapath objects the accuracy model evaluates, so the
    shipped image is bit-identical to what the study measured."""
    exp2, recip, rsqrt = Exp2Neg(), RecipU32(), RsqrtU32()
    sil = SigmoidFamily(silu, sym='glu')
    gel = SigmoidFamily(gelu_tanh if image_name == "gpt2" else gelu, sym='glu')
    sig = SigmoidFamily(sigmoid, out_frac=15, sym='compl',
                        signed_base=False, overflow='flat')
    tan = SigmoidFamily(np.tanh, out_frac=14, sym='odd', overflow='flat')
    sn, lg = SinTurns(), Log2U32()

    # (fn_id, name, dp, pre, sym, post, ovf, f_in, aux, unsigned)
    all_fns = [
        (1, "EXP2NEG", exp2, "EXP_SPLIT", "NONE", "SHR_I", 0, 11, 0, True),
        (2, "RECIP", recip, "CLZ_NORM", "NONE", "SHR_E", 0, 0, 0, True),
        (3, "RSQRT", rsqrt, "CLZ_NORM_EVEN", "NONE", "SHR_E_HALF", 0, 0, 0,
         True),
        (4, "SILU", sil, "CLAMP", "GLU", "NONE", 1, 11, 3, False),
        (5, "GELU", gel, "CLAMP", "GLU", "NONE", 1, 11, 3, False),
        (6, "SIGMOID", sig, "CLAMP", "COMPL", "NONE", 0, 11, 3, True),
        (7, "TANH", tan, "CLAMP", "ODD", "NONE", 0, 11, 3, False),
        (8, "LOG2", lg, "CLZ_NORM", "NONE", "ADD_E", 0, 0, 0, True),
        (9, "SIN", sn, "WRAP", "ODD", "NONE", 0, 0, 0, False),
        (10, "COS", sn, "WRAP", "ODD", "NONE", 0, 0, 1, False),
        (11, "RECIP_NORM", recip, "CLZ_NORM", "NONE", "NORM_PACK", 0, 0, 0,
         True),
    ]
    keep = {
        "bringup": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
        "llama": {1, 2, 3, 4, 8, 9, 10, 11},
        "gpt2": {1, 2, 3, 5, 7, 8, 11},
    }[image_name]

    table = np.zeros(1024, np.uint32)
    descs = np.zeros(16, np.uint32)
    cursor, placed, summary = 0, {}, []
    for fid, name, dp, pre, sym, post, ovf, f_in, aux, uns in all_fns:
        if fid not in keep:
            continue
        key = id(dp.base)  # share regions for aliased tables (RECIP_NORM/COS)
        if key not in placed:
            segs = len(dp.base)
            entry = ((dp.slope.astype(np.int64) & 0xFFFF) << 16) | \
                (dp.base.astype(np.int64) & 0xFFFF)
            assert cursor + segs <= 1024, "image overflow"
            table[cursor:cursor + segs] = entry.astype(np.uint32)
            placed[key] = (cursor, segs)
            cursor += segs
        base, segs = placed[key]
        descs[fid] = pack_desc(pre, sym, post, ovf, f_in,
                               int(math.log2(segs)), base, uns, aux)
        summary.append(f"  fn {fid:>2} {name:<10} base {base:>4} "
                       f"segs {segs:>3} desc 0x{descs[fid]:08x}")
    words = np.concatenate([table, descs])
    return words, summary, cursor


def emit_main(argv):
    image = argv[0] if argv else "bringup"
    out = argv[1] if len(argv) > 1 else f"tests/common/sfu_{image}_image.bin"
    words, summary, used = emit_image(image)
    with open(out, "wb") as f:
        f.write(words.astype("<u4").tobytes())
    print(f"wrote {out}: image '{image}', {used}/1024 table entries used, "
          f"{len(words)} words")
    print("\n".join(summary))


def emit_vectors(argv):
    """Golden parity vectors for the C++ evaluator: binary little-endian
    (func_id u32, rs1 u32, expected_rd u32) triples over the BRINGUP image.
    Expected values come from the same datapath objects that built the image.
    u = 0 is EXCLUDED for the CLZ-family functions (contract requires u >= 1;
    the golden model and the C++ defensive path legitimately differ there)."""
    out = argv[0] if argv else "tests/common/sfu_golden_vectors.bin"
    exp2, recip, rsqrt = Exp2Neg(), RecipU32(), RsqrtU32()
    sil = SigmoidFamily(silu, sym='glu')
    gel = SigmoidFamily(gelu, sym='glu')
    sig = SigmoidFamily(sigmoid, out_frac=15, sym='compl',
                        signed_base=False, overflow='flat')
    tan = SigmoidFamily(np.tanh, out_frac=14, sym='odd', overflow='flat')
    sn, lg = SinTurns(), Log2U32()
    rng = np.random.default_rng(41)

    u16_sweep = np.unique(np.concatenate(
        [np.arange(0, 65536, 7), [0, 1, 2047, 2048, 2049, 65534, 65535]]))
    u32_sweep = np.unique(np.concatenate([
        np.round(np.exp2(rng.uniform(0, 32, 2000))).astype(np.uint64),
        (np.uint64(1) << np.arange(1, 32, dtype=np.uint64)),
        (np.uint64(1) << np.arange(1, 32, dtype=np.uint64)) - 1,
        (np.uint64(1) << np.arange(1, 32, dtype=np.uint64)) + 1,
        [1, 2, 3, 0xFFFFFFFF]])).astype(np.uint64)
    u32_sweep = u32_sweep[(u32_sweep >= 1) & (u32_sweep <= 0xFFFFFFFF)]
    i16_sweep = np.unique(np.concatenate(
        [np.arange(-32768, 32768, 13),
         [-32768, -16385, -16384, -16383, -1, 0, 1, 16383, 16384, 32767]]))
    ph_sweep = np.unique(np.concatenate(
        [np.arange(0, 65536, 5),
         [0, 0x3FFF, 0x4000, 0x4001, 0x7FFF, 0x8000, 0xBFFF, 0xC000,
          0xFFFF]]))

    def cos_eval(p):
        return sn.eval_int((p.astype(I64) + 0x4000) & 0xFFFF)

    rows = []
    for fid, dp_eval, inputs in (
            (1, exp2.eval_int, u16_sweep),
            (2, recip.eval_int, u32_sweep),
            (3, rsqrt.eval_int, u32_sweep),
            (4, sil.eval_int, i16_sweep),
            (5, gel.eval_int, i16_sweep),
            (6, sig.eval_int, i16_sweep),
            (7, tan.eval_int, i16_sweep),
            (8, lg.eval_int, u32_sweep),
            (9, sn.eval_int, ph_sweep),
            (10, cos_eval, ph_sweep),
            (11, lambda u: (lambda m_e: (m_e[1] << 16) | m_e[0])(
                recip.eval_norm(u)), u32_sweep)):
        x = inputs.astype(I64)
        y = dp_eval(x)
        # rs1 as the register would hold it: int16 inputs sign-extend to 32b
        rs1 = (x & 0xFFFFFFFF).astype(np.uint64)
        exp_u32 = (y.astype(I64) & 0xFFFFFFFF).astype(np.uint64)
        rows.append(np.stack([np.full(x.size, fid, np.uint64), rs1, exp_u32],
                             axis=1))
    tri = np.concatenate(rows).astype("<u4")
    with open(out, "wb") as f:
        f.write(tri.tobytes())
    print(f"wrote {out}: {tri.shape[0]} vectors "
          f"({os.path.getsize(out) / 1e3:.0f} kB)")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "report":
        per_function_sweeps()
        softmax_e2e()
        rmsnorm_e2e()
        swiglu_e2e()
        rope_e2e()
        budget_summary()
    elif cmd == "real":
        real_report(sys.argv[2] if len(sys.argv) > 2 else "captures/")
    elif cmd == "emit":
        emit_main(sys.argv[2:])
    elif cmd == "vectors":
        emit_vectors(sys.argv[2:])
    else:
        print(f"unknown command: {cmd}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
