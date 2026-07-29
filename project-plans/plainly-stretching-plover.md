# Arbitrary-length prefill + decode, no flash attention (`plainly-stretching-plover`)

**Thesis.** Lift the fixed T=64 prompt / 96-position generation ceiling to the
model's real context limit (T=1024, the wpe extent) with **zero new hardware
and almost zero new device code**, by (a) decomposing prefill attention into
DRAM-staged launches of kernels that already exist — `matmul_shared` for
Q·Kᵀ and P·V, a runtime-T generalization of `softmax_causal` between them —
(b) evicting `attention_decode`'s per-head score/P rows from SMEM to DRAM
scratch, and (c) de-hardcoding T=64 from the host layout and the elementwise
row-count DEFINES. The [T][T] score matrix lives in DRAM (the user-accepted
eviction design); a fused two-pass flash-style kernel is explicitly a
FOLLOW-ON, gated on a traffic measurement this plan produces (§ Pause points).

**Why this shape (inputs from the 2026-07-27 scoping pass).**

- `matmul_shared` needs **no change**: M/N/K are runtime args with an (m,n)
  SM-tile walk; the host contract is only M % 64 == 0 / N % 128 == 0 (wspec)
  or the 32-granular data-parallel contract. Prefill at any T_pad is just
  bigger launches of the most-optimized kernel in the tree.
- `softmax_causal` is already the DRAM score pass: int32 [T][T] scores in
  DRAM → int8 P + int32 den in DRAM, SMEM holding only a 32-word per-warp
  reduction row (T-independent). It needs runtime T, not a rewrite.
- `attention_head` is unsalvageable at large T — the whole [T][T] int32
  score matrix is SMEM-resident (16 KB at 64; 4 MB at 1024) and its TMEM map
  consumes exactly the 256 physical rows at T=64. It is NOT deleted: it stays
  the production T=64 arm and the bit-exact oracle (§ Arm selection).
- `attention_decode`'s only T ceiling is SMEM: per-warp score+P rows are
  `AD_T_MAX×4` B each (6 KB total at 96; 64 KB at 1024 > the 32 KB
  scratchpad). Evicting those two rows to DRAM costs ~12 KB of traffic per
  head per step (~1.7 MB/step across 12×12) — negligible.
- **Bit-exactness forces this order** (the no-flash decision, recorded
  2026-07-27): classic online-rescale flash attention cannot reproduce
  `_attention_fixed` — P is formed from the FINAL row max and den is the sum
  of stored int8 P, so rescaling int32 partials mid-stream changes bits. The
  bit-exact-preserving fused form is a two-pass score-recompute kernel — the
  hardest kernel in the repo — and it needs everything this plan builds
  (runtime layout, runtime-row elementwise, arbitrary-T validation harness,
  and an any-T oracle to debug against).
- The integer recipe has no length dependence beyond the runtime softmax den,
  and `tools/gpt2_model.py gen-ref` already produces the fixed-point
  free-running trace for an arbitrary prompt from artifacts alone — the
  golden path for every new length exists today.
- The wpe artifact already holds all 1024 positions (`GPT2_wpe_q_LEN` =
  786,432 = 1024×768): no re-quantization, no accuracy-study rework.

## Proposed scope (defaults — confirm at kickoff)

1. **Ceiling T=1024** (prompt + generated ≤ 1024; prompt ≤ 1024 − steps).
   Prompt padding granularity stays 64 (T_padM = ceil64(T)); the score-matrix
   column dimension pads to 128 (T_padN = ceil128(T)) so the S matmul can use
   the wspec arm. Exactness under padding is the established causality
   argument: padded columns are ≥ T > row for every consumed row, so the
   causal mask zeroes them; padded rows are never read.
2. **Kᵀ staging is host-side** for v1 — the chain already host-repacks
   per-head Q/K/V slices out of the qkv buffer, so a host [T][64]→[64][T_padN]
   transpose into a per-head B-operand buffer is consistent practice. An
   on-device repack is a recorded follow-on, not v1.
3. **Batched decode stays capped at T_MAX=96** (harness cap; the kernel
   itself becomes runtime-strided so the cap is policy, not code). Lifting it
   is a map-growth decision: 16 streams × ~18 MB/stream at T=1024 = ~302 MB
   against the 128 MB above `GPT2_KV_BASE`. Growing `GPT2_MEM_BYTES` to 1 GiB
   is out of scope here.
4. **Rectangular S matmul in v1** (computes the dead upper triangle, ~2×
   waste at large T). Phase E adds the zero-kernel-change mitigation:
   per-64-row M-band S launches with N clipped to the diagonal.
5. **Greedy decode only**, as today.

## The structure

### Prefill attention, decomposed (T > 64), per head

```
host: slice + transpose K  ->  Kt [64][T_padN] int8   (zero-padded cols)
1. S = Q·Kt        matmul_shared   M=T_padM  N=T_padN  K=64   C: int32 DRAM
2. P,den = softmax softmax_causal  runtime T (+ row stride T_padN)
3. C2 = P·V        matmul_shared   M=T_padM  N=64      K=T_padN (data-parallel
                                   arm: N=64 < the wspec 128-column contract)
4. ctx = epilog    NEW attn_ctx_epilog: per row RECIP_NORM(den[row]) ->
                   (mant,eexp); cq = sat8(sra_round(rshift_round(
                   c2*mant,eexp)*cx_m[col], cx_s)) -> int8 [T][64]
```

Step 4 is `attention_head` phase 7b reading C from DRAM instead of SMEM — the
ONE new kernel in the plan, ~a requant_epilog-sized elementwise kernel. Args
fit the six-slot budget: c_base, den_base, ctx_out, cx_m_base, cx_s, rows.
P's masked/padded entries are zero, so K-padding the P·V launch is exact by
construction; padded C rows are garbage and never consumed.

**Arm selection.** Shape-aware, like the wspec/MT16 precedents: `T == 64`
keeps the existing fused `attention_head` launch (fastest at that shape, and
the decomposed path would eat DRAM round trips for nothing); `T > 64` takes
the decomposed pipeline. The decomposed path at T=64 is retained as an A/B
gate configuration, not as production.

### Decode attention, runtime T

`attention_decode` changes (both builds, single-stream and AD_BATCHED):
- `t_max` (the KV time stride) becomes a params word, replacing compile-time
  `AD_T_MAX` in `ad_row_offset` — the exact `AD_PARAM_*_STRIDE` precedent.
- The per-warp SMEM score and P rows move to per-(head,stream) DRAM scratch
  regions (base + strides via params words); the 32-word reduction rows STAY
  in SMEM. Chunk count becomes runtime `ceil(t_max_rt/32)` — warp-uniform (a
  params load, so the wave loop takes the known AD_BATCHED-style taint: ~2
  extra SETRPC spans, zero runtime divergence).
- Phase A/B/C structure, barrier discipline, and the branchless `t < t_cur`
  masking are untouched.

### Elementwise kernels: runtime row counts

`LN_TOKENS` / `RQ_ROWS` / `RA_ROWS` / `SC_T`-style compile-time row counts
become runtime values, collapsing the {1,2,4,8,16,64}-row DEFINES ELF zoo
(the batched-decode `_t1`/`_tB` combos included — the harness passes B at
runtime instead). Arg budget: `requant_epilog` and `softmax_causal` have a
spare arg5; `layernorm_full` and `resid_add16` are full, so rows pack into
the high bits of an existing shift arg (the MM_FUSE arg3 `M|sA<<16|sB<<24`
precedent — rows ≤ 1024 needs 11 bits). Arg-passed bounds stay
uniform-seeded (a0–a5), so no new divergence-pass spans on those kernels.

### Host layout, runtime-T

`gpt2_prefill_layout.h`'s constexpr bump allocation becomes a runtime layout
struct parameterized on (T_padM, T_padN), computed once per run; at T=64
every offset is required to equal today's constants (asserted in the bench).
New regions: per-head Kt operand (64×T_padN ≤ 128 KB), S/C2 scratch
([T_padM][T_padN] int32 ≤ 4 MB + [T_padM][64] int32, reused across heads), P
([T_padM][T_padN] int8 ≤ 1 MB), den (4 KB). Peak at T=1024 ≈ 35 MB of
activations above the ~286 MB weight region — comfortably below the KV base
at 384 MB; the static asserts become runtime checks. KV cache: `t_max`
becomes a harness runtime value threaded through the (already-generic)
`gpt2_kv_*` helpers; single-stream at 1024 = ~18.9 MB, fits.

## Phases

**Phase 0 — baseline + decisions.** Confirm the five scope defaults. Capture
the flagship baselines to gate against: real prefill 43,756,084 cycles
(43,756,563 short-prompt), decode 10.11M/step fixed, batched B=16
1,427,055/token, `gpt2_generate` outputs. `bench_compare` snapshot.

**Phase A — runtime rows + runtime layout (behavior-preserving).**
Elementwise runtime row counts (kernels + every harness call site + CMake
combo deletion) and the runtime layout struct. Follow
`resources/refactor_workflow.md`. Gate: full regression green; every real
gate bit-exact; T=64 layout offsets equal today's constants; cycle deltas
within noise (runtime bounds change the instruction stream slightly — record
the delta, expect ≪1%).

**Phase B — decomposed prefill attention.** Host Kᵀ prep, S / softmax / P·V
launches, the new `attn_ctx_epilog` kernel (+ its `_cc` unit bench vs the
`gpt2_stage_goldens` single-head reference), chain wiring behind the T>64 arm
select. Gate: decomposed path at T=64 **bit-exact vs `attention_head`** per
stage and end-to-end (all 12 real layer-0 heads + the full block/prefill
goldens); production T=64 path untouched (cycle-identical).

**Phase C — arbitrary-T prefill end-to-end.** Embedding gather beyond
position 63 (full wpe), runtime-T chain, `gen-ref` real gates at a non-64,
non-multiple-of-64 length (e.g. prompt 200), synthetic-small CI at a padded
shape (e.g. T=160) vs the C++ stage goldens (already runtime-dim). Gate:
bit-exact ids + logits vs `gen-ref` at ≥2 lengths; T=64 flagship unchanged.

**Phase D — decode runtime-T + eviction.** `attention_decode` params-word
strides + DRAM score/P scratch, runtime `t_max` through the KV helpers and
`DecodeBufs`/append bookkeeping, long-generation gates. Gate:
`attention_decode_cc_bench` sweep extended to T_cur ∈ {96, 512, 1024};
existing 96-cap real gates bit-exact AND cycle-recorded (eviction adds L1
traffic — expect small growth, record it); a real long run (e.g. prompt 200 +
100 steps) bit-exact vs `gen-ref`; batched synth gates green at the 96 cap.

**Phase E — demo, clipping, measurement, closeout.** Lift
`gpt2_generate_cc_bench`/`gpt2_generate.py` limits to the new ceiling;
diagonal-clipped per-M-band S launches (host loop, zero kernel change, ~2×
on the S class); dramsim3 runs at T=512/1024 recording the score-traffic
share (§ Pause points); consolidation review; docs; commit closeout.

Each phase is independently committable with green regression.

## Validation

- **Oracles**: `attention_head` at T=64 (stage-level, the strongest);
  `gen-ref` at any length (end-to-end ids + int32 logits rows); the C++
  stage goldens for synth CI; all existing real gates as no-regression locks.
- **Always-run CI**: synth arbitrary-T prefill (T=160), synth decode past 96
  where the synth KV arena allows, the `attn_ctx_epilog` unit bench, the
  T=64 decomposed-vs-fused A/B gate.
- **Real (skip-without-weights)**: two prefill lengths, one long generation,
  the T_cur sweep, flagship-baseline cycle equality where paths are meant to
  be untouched.

## Pause points (recorded, not implemented)

1. **Fused two-pass flash-style attention** — the follow-on this plan
   deliberately defers. Bar: the Phase-E dramsim3 measurement. Scoping
   estimate: S+P round trips at T=1024 ≈ 10 MB/head → ~1.4 GB/prefill
   (~0.7 GB with Phase-E clipping) vs the ~124 MB weight stream — an
   estimated ~100–150M-cycle share of a ~1B-cycle prefill. If measurement
   comes in materially above that, the fused kernel is the next project, and
   it lands onto this plan's any-T oracle.
2. **On-device Kᵀ repack** (replacing host prep) — pairs naturally with 1.
3. **Batched decode past T_MAX=96** — a memory-map-growth decision (1 GiB
   map or B×T cap policy).
4. **Row-masked / narrow-M S matmul tiles near the diagonal** — only if the
   Phase-E clipping measurement shows the residual triangle waste matters.

## Non-goals

- Flash-style fused attention (pause point 1), online-rescale softmax in any
  form (breaks bit-exactness), continuous/ragged batching, sampling beyond
  greedy, map growth beyond 512 MiB, any hardware/ISA/simulator change.

## Documentation obligations (trigger table walk)

- `resources/perf_sim_arch.md`: `attn_ctx_epilog` kernel + bench, the
  decomposed-attention chain, runtime-row kernels, decode eviction.
- `.claude/CLAUDE.md` / `AGENTS.md`: Project Structure entries (new kernel
  dir), the prefill/decode capability paragraphs, this plan in the history.
- `README.md` + `resources/onboarding.md`: the new length limits and demo
  flags.
- `resources/kernel_cc_programming_model.md`: only if the packed-arg
  row-count idiom is worth documenting as a pattern (likely one line).
- Architectural spec: **no edit expected** — this plan is pure software; any
  discovered spec touch is a scope flag, not a silent edit.
- `UNTESTED.md`: per the standing rule for anything that ships ahead of its
  targeted tests.
