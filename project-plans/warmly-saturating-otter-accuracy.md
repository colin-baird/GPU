# SFU Accuracy Study — Phase A results (warmly-saturating-otter)

Bit-exact model: `tools/sfu_tablegen.py` (reproduce with
`python3 tools/sfu_tablegen.py report`). Every datapath step — clamps, CLZ
normalization, segment indexing, the 16b base / 16b slope entry, the
`(base << FW) + slope*f` DSP interpolation with round-to-nearest shift, POST
barrel shifts, symmetry fixups, saturation — is modeled in exact integer
arithmetic; float appears only in table *construction* (a host-side job) and
in reference values. Per-function sweeps are **exhaustive** over all 2^16
inputs where the input is 16-bit (EXP2NEG, SiLU/GELU/tanh/sigmoid, SIN);
u32-input functions (RECIP/RSQRT/LOG2) use 400k log-uniform samples plus all
power-of-two neighborhoods. This file records the numbers and the format
decisions they lock; the architecture is in `warmly-saturating-otter.md`.

## Verdict

The proposed unit — 32-bit (base,slope) entries, 128 segments/function, one
DSP48 per lane — clears INT8 LLM inference requirements everywhere, with the
error floor set by the **output fixed-point formats**, not by the table. Two
design corrections came out of the modeling (EXP2 input semantics; a
linear-overflow mode for SiLU/GELU), both now folded into the plan. No case
needs 36-bit entries or piecewise-quadratic.

## Locked formats (supersede plan §2.5 initial proposals)

| Fn | Input | Domain | Segs | Output | Notes |
|----|-------|--------|------|--------|-------|
| `EXP2NEG` | **u16 unsigned magnitude** `u = −x`, U5.11 | `[0, 32)` | 128 | Q0.16 (`2^-f` table, `>> i` POST) | changed from signed-input EXP2 — see finding 1 |
| `RECIP` | u32 ≥ 1 | mantissa `[1,2)` | 128 | Q0.31 | 1/1.0 saturates to 65535 (−1.5e-5); only `31−e` significant bits — use `RECIP_NORM` for large inputs (finding 2) |
| `RECIP_NORM` | u32 ≥ 1 | shares `RECIP`'s region | 0 | `(e<<16)\|mant` Q0.16 | NORM_PACK POST: full relative precision at any magnitude |
| `RSQRT` | u32 ≥ 1 | mantissa `[1,4)` as two **per-octave** 64-seg halves, MSB-selected (`h=1/64` then `h=1/32`) | 128 | Q0.31 | even-forced CLZ; per-octave halves solve the non-power-of-2 [1,4) indexing |
| `SILU`/`GELU` | S Q4.11 | fold to `[0, 8)` | 128 each | S Q4.11 | GLU fold `f(−x)=f(x)−x`; **linear overflow substitutes unclamped `|x|` for the interpolant** (finding 3) |
| `SIGMOID` | S Q4.11 | `[0, 8)` | 128 | Q0.15 | COMPL fold `1−y`; flat clamp (tail err = 1−σ(8) = 3.4e-4) |
| `TANH` | S Q4.11 | `[0, 8)` | 128 | S Q1.14 | ODD fold; flat clamp |
| `SIN`/`COS` | Q0.16 turns | quarter-wave `[0, ¼)` | 64 | S Q1.14 | wrap = bit mask; COS = +¼-turn phase |
| `LOG2` | u32 ≥ 1 | mantissa `[1,2)` | 64 | U Q5.16 | POST adds exponent |

Budget: table images are **per-workload** — descriptors bind function IDs to
whatever the loaded image defines. The LLaMA image (EXP2NEG/RECIP/RSQRT/SILU
×128 + SIN/LOG2 ×64) uses 640 entries with 384 spare for RAW/user tables; the
GPT image (GELU+TANH for SILU+SIN) uses 704. Only the all-nine bringup image
fills 1024 exactly. `RECIP_NORM` is a descriptor over `RECIP`'s region — zero
extra entries.

## Per-function results (worst case over exhaustive/sampled input)

| Fn (128 segs) | Max abs err | RMS | Context |
|---------------|------------|-----|---------|
| EXP2NEG | 2.0e-5 | 3.7e-6 | 1.3 ULP of Q0.16; monotone (softmax preserves logit ranking — checked exhaustively) |
| RECIP (mantissa) | 3.2e-5 rel | — | full-path error at large u is the Q0.31 output ULP, which consumers see as ≤0.5 LSB absolute |
| RSQRT | 3.5e-5 rel | 1.2e-5 | full path incl. POST shift |
| LOG2 (64) | 4.3e-5 | 1.2e-5 | |
| SILU | 6.0e-4 in-range | — | ≈1.2 LSB of Q4.11; neg-tail clamp error ≤2.7e-3 (=|silu(−8)|, decays) |
| GELU | 6.7e-4 | 1.0e-4 | |
| TANH | 2.3e-4 | 3.4e-5 | |
| SIGMOID | 3.4e-4 | 2.1e-4 | dominated by the [0,8] clamp tail, not the table |
| SIN (64) | 1.2e-4 | 3.3e-5 | ≈2 ULP of Q1.14 |

## End-to-end results

**Softmax** (requant ×log2e → EXP2NEG → u32 sum → reciprocal → probs; worst
over 200 trials; logits N(0,σ), a peaked case, and **exact-uniform rows** —
the adversarial flat-attention case, n = 128…4096): max prob error ≤ 7.5e-3
(peaked n=4096), typically ≤ 2e-3; input-requant KL ≤ 9e-7 (negligible);
Q0.15 prob-sum bias ≤ 2.7% worst case from sub-half-ULP tail rounding.
Attention output error (÷ rms(V), int8 V) and the reciprocal's row-scale
error:

| P scheme | N(0,1) n=4096 | peaked n=4096 | uniform n=1536 | row-scale err (worst) |
|----------|--------------|---------------|----------------|----------------------|
| A: normalize then quantize u8 | 6.5e-2 | 3.7e-2 | 1.1e-1 | — |
| B: max-scaled `P = e>>8`, fixed-Q0.31 RECIP epilog | 1.5e-3 | 3.5e-2 | 1.7e-3 | **3.1e-2** (uniform n=3072) |
| Bn: same, `RECIP_NORM` epilog | 1.5e-3 | 3.5e-2 | **2.7e-5** | **3.0e-5** |

The peaked column is the u8 granularity of the dominant element — the int8
floor of P·V itself, identical across schemes.

**RMSNorm** (int8 activations, INT32 sum-of-squares → RSQRT → requant):
bit-exact vs an ideal-rsqrt integer pipeline in every trial (table
contribution literally 0 output LSBs); ≤1 LSB vs float, and that LSB comes
from int8 input quantization under outliers, not the SFU.

**SwiGLU** (SiLU gate × up, requant int8, d=4096): ≤1 LSB max / 0.06 LSB rms
for Gaussian activations at Q4.11. Heavy outlier tails (|x| up to ~50)
saturate the Q4.11 input at ±16: worst 70 LSB on the clipped element; Q5.10
input cuts that to 16 LSB at 2× coarser resolution (0.07 vs 0.06 rms —
negligible cost). Q3.12 is strictly worse (clips at ±8).

**RoPE** (SFU SIN/COS Q1.14, phase = `m·w_i >> 16` in turns, int8 q/k,
d_head=64, positions to 32k): attention-score error 2.6e-3 of |q||k| vs a
2.3e-3 floor for *float* sin/cos rotation rounded to the same int8 grid — the
table adds ~10% over the irreducible cost of storing rotated vectors in int8.

## Real-workload validation (captured from open LLMs)

Captured with `tools/sfu_capture.py` (MPS, ~100k tokens each + adversarial
prompts) from **SmolLM-135M** and **Qwen2.5-1.5B** (SiLU/RMSNorm family) and
**GPT-2** (GELU/LayerNorm family): ~330k attention softmax rows, ~355M
pre-activation values, ~700k norm rows, with curated worst cases replayed
bit-exactly by `python3 tools/sfu_tablegen.py real captures/`.

| Check | Real-workload result | Verdict |
|-------|---------------------|---------|
| EXP2NEG [0,32) domain | probability mass beyond domain ≤ 2.5e-8 per row, despite real logit spreads > 64 nats | domain locked |
| Softmax prob error | max\|dp\| q15 ≤ 2.0e-3 (worst real row), u8 at its LSB floor | matches synthetic |
| **RECIP fixed Q0.31** | row-scale error **5.0%** on real Qwen flat rows, **3.3% on ordinary random rows**; 32–34% of all real rows have mid-octave sums | hazard is *routine*, not adversarial — `RECIP_NORM` (≤ 2.7e-5 on the same rows) is the **default** softmax path, not an option |
| RSQRT / norms | bit-exact vs int-ideal on every captured row incl. worst outlier rows (absmax/rms up to 28×); ssq ≤ 2^18.8 — huge INT32 headroom | signed off; synthetic 25× outlier injection was well calibrated |
| SiLU/GELU formats | real pre-activations reach \|x\| = 85 (SmolLM); clip rates: \|x\|>16 at 2–6e-5, \|x\|>32 at 2e-7–2e-5 | in-range errors match synthetic; the residual outlier loss is a property of INT8 activation quantization itself (the quant-scale clip subsumes the SFU format clip), not an SFU deficiency. Outlier-heavy models (SmolLM-class) should ship Q5.10 images |
| Attention-sink rows | extremely peaked real rows (Qwen) reproduce to ~1e-12 | exact |

Net: no new hardware changes; the one behavioral consequence is promoting
`RECIP_NORM` from "use when the input is large" to **the standard softmax
epilog**, since real denominators sit in the hazard zone a third of the time.

## Findings that changed the design

1. **EXP2 input must be an unsigned magnitude with a [0, 32) domain
   (U5.11), not a signed clamp at −16.** A clamp at the domain edge forces
   every tail logit onto u=16, where the output still rounds to 1 LSB — with
   n=4096 that fabricates phantom probability mass (measured ablation,
   N(0,3) n=4096: |Σp−1| = 2.4e-2, max prob error 9.0e-3, KL 2.2e-2 for
   U4.12 vs 8.2e-3 / 2.0e-3 / 6.5e-3 for U5.11). With a [0,32) domain the
   output *underflows to a true zero* past u≈17 and the effect vanishes.
   Softmax always has x−max ≤ 0, so unsigned-u semantics (`EXP2NEG: y =
   2^-u`) is the natural primitive; it also fixes a latent format bug —
   signed Q4.12 cannot even represent −16 in 16 bits.
2. **Fixed Q0.31 RECIP output collapses to `31−e` significant bits, and the
   loss is a row-wide scale error** (found in external review — my original
   per-function metric documented the ULP floor but misframed it as a benign
   absolute error). For a softmax denominator `s ≈ 2^e`, the deep POST shift
   discards the table's 16 good bits: a mid-octave flat 4K row leaves ~4
   bits. Because every element shares the reciprocal, this is a uniform gain
   error on the attention row — invisible to KL and per-element metrics
   (scaling preserves distribution shape), and my original distribution set
   happened to land near an octave boundary where the error degenerates
   (exact-uniform n=4096: 1.5e-5; mid-octave n=3072: **3.1e-2**). Fix:
   `RECIP_NORM`, a NORM_PACK POST mode returning `(e<<16)|mantissa` — zero
   new datapath (the exponent is already on the sideband), zero table cost
   (shares RECIP's region), and the consumer's epilog applies the shift
   after its multiply. Measured: row-scale error ≤ 3.0e-5 at every
   magnitude; uniform-row attention output error drops 1.7e-3 → 2.7e-5.
   RSQRT does not have this problem (the square root halves the exponent, so
   its worst case keeps ~16 bits — confirmed by its 3.5e-5 full-path error).
3. **Linear overflow substitutes the *unclamped* `|x|` for the interpolant,
   bypassing the table read** (semantics sharpened by review). SiLU/GELU
   approach `x` above the clamp, so flat-clamping is catastrophically wrong
   positive-side; and the substitution must feed the GLU fixup the unclamped
   value so the folded negative branch yields `|x| − |x| = 0` (clamp-into-
   table with an unclamped subtract would give `−(|x|−8)`). Verified
   exhaustively over all int16 inputs including `|x| > 8` both signs:
   overflow error ≤ 2.7e-3 at the −8 boundary, decaying outward, exact
   positive limit. Bounded functions (tanh/sigmoid) keep the flat clamp.
   One descriptor bit.
4. **Kernel idiom: store attention P max-scaled, not normalized.** Because
   EXP2NEG output is already relative to the row max, `P_u8 = e >> 8` keeps
   full relative precision on flat rows (worst uniform-row attention error
   1.1e-1 normalized-u8 vs 2.7e-5 max-scaled with `RECIP_NORM`), and needs
   one reciprocal per row in the epilog rescale. Belongs in the softmax
   example kernel and the kernel_cc docs.
5. **Error floors are output formats, not segment counts.** From 64→256
   segments, EXP2NEG/RECIP/SIGMOID barely move (base/output rounding
   dominates); only tanh/GELU improve materially up to 128. 128 segments is
   past the knee everywhere; 16/16-bit entries are never the binding
   constraint at INT8 targets. Midpoint-corrected tables only help at ≤64
   segments; endpoint-interpolant tables (continuous, monotone) are fine at
   128 and keep the generator trivial.
6. **Outlier-heavy activation tensors are a table-image choice, not a
   hardware choice.** Descriptors make a Q5.10-input SiLU variant a second
   table slot with zero RTL cost — a model with documented pre-activation
   outliers ships a different image. Default stays Q4.11.
7. Softmax's Q0.15 prob-path sum bias (≤2.7% on pathological wide rows) is a
   software rounding artifact (round-half-up in the `(e·r) >> 16` prob step);
   the max-scaled idiom (finding 4) sidesteps it entirely, so no hardware
   change is warranted.

## Implementation contract notes (for the C++ evaluator)

- **Base/product alignment is a fixed convention, not a descriptor field**:
  slope is stored in base-LSBs-per-segment and `f` is the intra-segment
  fraction, left-aligned to Q0.16 in RTL (zero-padded LSBs);
  `y = ((base << 16) + slope·f16 + 2^15) >> 16`, with the rounding half
  OR'd into the zero low bits of `base << 16`. This is provably bit-identical
  to the model's variable-FW form (`⌊a/b⌋ = ⌊2^k a / 2^k b⌋`); tablegen owns
  the slope-scaling invariant.
- All POST shifts round to nearest (add `1 << (sh-1)` before shifting);
  this is load-bearing for the underflow-to-zero behavior in finding 1.
- NORM_PACK bypasses the POST shifter entirely: `rd = (e << 16) | mant` —
  pure wiring from the sideband.
- Saturation cases verified: `2^-0 → 65535` (Q0.16), `1/1.0 → 65535`,
  `rsqrt(1) → 65535`, `sin(¼ turn) → +16384` (exact, via the quarter-fold
  endpoint special case).
- RSQRT's [1,4) domain indexes as two uniform halves selected by the
  mantissa MSB ([1,2): fine, [2,4): 2× coarser) — this is what makes the
  non-power-of-2 range indexable with shifts only, and the halves' error
  contributions come out balanced (curvature is higher where segments are
  finer).
- `e·r` in the softmax prob step fits u32 because `s ≥ max(e)` — the whole
  per-element normalize is one 32×32 multiply taking bits [30:16].
