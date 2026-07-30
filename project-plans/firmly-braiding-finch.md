# Arbitrary-length inference + tensor-form batched decode attention (`firmly-braiding-finch`)

**Supersedes and merges** `plainly-stretching-plover.md` (arbitrary-length
prefill/decode, no flash attention) and `nimbly-pivoting-lyrebird.md`
(tensor-form batched decode attention) into one sequenced execution. The two
plans collide only in `attention_decode`; the merge resolves that collision by
construction: runtime-T infrastructure lands first, the KV cache goes
tile-major **before** any runtime-T decode work touches it, and plover's DRAM
score/P eviction is built **only for the scalar arm** (which the tensor arm
keeps as its permanent oracle) — so nothing is built that a later phase
deletes.

**Thesis.** In one pass: (1) lift the fixed T=64 prompt / 96-position
generation ceiling to T=1024 with zero new hardware, by decomposing prefill
attention into DRAM-staged launches of existing kernels plus ONE new
elementwise kernel, and de-hardcoding T from the host layout and the
elementwise row-count DEFINES; (2) reorient batched decode attention's two
matmuls onto `TMMA` (compute `Sᵀ = K·Qᵀ` so the KV cache streams in native
orientation and only the 1 KB Q block transposes), taking the decode attention
class from ~10.07M cycles/step at B=16 toward a ~110k-cycle array floor.
Zero ISA/RTL/spec change anywhere; bit-exactness is preserved throughout
(TMMA reassociates exact integer sums — nothing changes; flash-style
online-rescale softmax remains excluded because it cannot reproduce
`_attention_fixed`).

## Scope decisions (defaults — confirm at kickoff)

1. **Ceiling T=1024** (wpe extent). Prompt pads to 64-granular T_padM; score
   columns pad to 128-granular T_padN (wspec arm for S). Padding exactness is
   the causality argument: masked padded columns, never-read padded rows.
2. **Prefill arm selection is shape-aware:** T == 64 keeps the fused
   `attention_head` launch (production + strongest oracle); T > 64 takes the
   decomposed path. Decomposed-at-64 is retained as an A/B gate only.
3. **Host-side Kᵀ staging** for prefill v1 (consistent with existing per-head
   host repacks). On-device repack stays a recorded follow-on.
4. **KV cache goes tile-major** (`[head][t_tile][d_tile][16t][16d]`, int8,
   XOR-swizzled per spec §2.2) — the one invasive layout change, done once,
   early, and both decode arms live on it. Append = four 16 B chunks at
   stride 256 instead of one 64 B row (negligible).
5. **Decode arms:** scalar `attention_decode` (runtime-T strides, per-warp
   score/P rows evicted to DRAM scratch; SMEM keeps only the 32-word
   reduction rows) is the oracle at every (B, T) and the production arm at
   low B and large T. Tensor arm `AD_TENSOR` is production at B ≥ threshold
   (measured, expected ≥ 4) and T_pad ≤ ~480 (TMEM: T_pad rows of Sᵀ + 32 of
   ctx against 512 physical rows); beyond that TMEM limit it falls back to
   scalar (chunked tensor form is a pause point). `--no-tensor-attn` forces
   scalar.
6. **Batched decode T cap** rises from 96 only as far as the existing 512 MiB
   map allows per B (map growth to 1 GiB is out of scope; the cap is harness
   policy, not kernel code, once strides are runtime).
7. **Rectangular S matmul first**, then the zero-kernel-change mitigation:
   per-64-row M-band S launches with N clipped to the diagonal (~2× on the S
   class at large T).
8. **Greedy decode only. Softmax stays scalar per-lane** in the tensor arm
   (lanes 16..31 idle at B=16 — pause point, not v1).
9. **No ISA, no RTL, no spec change.** Any phase that wants one is a
   stop-and-report.

## The structure (reference — details in the two source plans)

**Prefill T > 64, per head:** host Kᵀ → `S = Q·Kt` (`matmul_shared`, wspec)
→ `softmax_causal` at runtime T (row stride T_padN) → `C2 = P·V`
(`matmul_shared`, data-parallel: N=64) → **`attn_ctx_epilog`** (the one new
kernel: `attention_head` phase 7b reading C from DRAM — per-row RECIP_NORM +
per-column requant; args c_base, den_base, ctx_out, cx_m_base, cx_s, rows).
[T][T] scores live in DRAM by design; fused two-pass flash-style attention is
a measured follow-on, gated on this plan's dramsim3 score-traffic number.

**Tensor decode, per head at B=16, T_pad=96:**
`Sᵀ = K·Qᵀ` (A = K[t][d] native tiles, B = Qᵀ 1 KB) → two barrier-free
per-lane `TMEMRD` sweeps (lane c = stream c; max, then EXP2NEG/round/clip
P + den, packing P as A-tiles via word-packed `SHST`) → `ctx = P·V`
(B = V native tiles) → existing RECIP_NORM/requant epilog. 48 TMMA/head →
110,592 cycles/step array floor vs ~10.07M scalar today. Wave loop over
heads only (streams are inside the tile). SMEM ≈ 14.5 KB/head → two heads in
flight (tightest constraint; fallback = halve the staged t-range).

**Elementwise runtime rows:** `LN_TOKENS`/`RQ_ROWS`/`RA_ROWS`/`SC_T`-style
compile-time counts become runtime values (spare arg or high-bits packing per
the MM_FUSE arg3 precedent; bounds stay uniform-seeded — no new divergence
spans), collapsing the DEFINES ELF zoo including the batched `_t1`/`_tB`
combos.

**Host layout:** `gpt2_prefill_layout.h` constexpr bump allocation → runtime
struct on (T_padM, T_padN); at T=64 every offset must equal today's constants
(asserted). KV `t_max` becomes a runtime value through the `gpt2_kv_*`
helpers and `DecodeBufs`/append bookkeeping.

## Phases (each independently committable, green `--target check`)

- **P0 — baselines + scope confirmation.** Capture flagship gates to lock
  against: real prefill 43,756,084 cycles, decode 10.11M/step fixed, batched
  B=16 1,427,055/token, `gpt2_generate` outputs. Per-class B=16 step split
  with attention broken into score/softmax/P·V/epilog sub-costs; confirm the
  44.1% share ± 1pp and the 110,592-cycle floor (stop-and-report if off >2×).
  `bench_compare` snapshot.
- **P1 — runtime rows + runtime layout** (behavior-preserving; follow
  `resources/refactor_workflow.md`). Gate: full regression green, every real
  gate bit-exact, T=64 offsets equal today's constants, cycle delta ≪1%
  (recorded).
- **P2 — tile-major KV cache, scalar arm only.** Layout, append descriptor,
  prefill K/V harvest hook, scalar `attention_decode` addressing. Gate: every
  existing decode gate bit-exact (`real_a` all streams/columns, `real_b`,
  all synth incl. `_memo`/`_memo_replicate`, `attention_decode_cc_bench`
  full matrix); cycle delta ≈ 0.
- **P3 — decomposed prefill attention.** Host Kᵀ prep, S/softmax/P·V
  launches, `attn_ctx_epilog` + its `_cc` unit bench vs `gpt2_stage_goldens`,
  T>64 arm select. Gate: decomposed-at-64 bit-exact vs `attention_head` per
  stage and end-to-end (all 12 real layer-0 heads + block/prefill goldens);
  production T=64 path cycle-identical.
- **P4 — arbitrary-T prefill end-to-end.** Full-wpe embedding gather,
  runtime-T chain. Gate: bit-exact ids + logits vs `gen-ref` at ≥2 real
  lengths (incl. a non-multiple-of-64, e.g. 200); synth CI at a padded shape
  (e.g. T=160); T=64 flagship unchanged.
- **P5 — decode runtime-T, scalar arm.** Params-word `t_max` strides (both
  builds), DRAM score/P scratch, runtime KV depth. Gate:
  `attention_decode_cc_bench` sweep extended to T_cur ∈ {96, 512, 1024};
  existing 96-cap real gates bit-exact and cycle-recorded (eviction adds L1
  traffic — record it); real long run (prompt 200 + 100 steps) bit-exact vs
  `gen-ref`; batched synth gates green.
- **P6 — tensor decode arm (`AD_TENSOR`), data-parallel.** Qᵀ stage, Sᵀ,
  the two TMEMRD sweeps, P repack (gated standalone vs a host-computed P
  BEFORE wiring P·V — orientation bugs are silent-wrong), ctx, epilog. Gate:
  bench bit-exact vs `attention_decode_row_reference` across the full
  T_cur × warps × B ∈ {1,2,4,8,16} matrix (ragged T_cur proves padded
  t ≥ T_cur yields P = 0); then `real_a` bit-exact end-to-end; class share
  reported. Runtime divergent-branch count stays 0.
- **P7 — arm selection + optional `AD_WSPEC`.** Sweep B × warp counts, pick
  the crossover, wire into the MT16-style selection point with
  `--no-tensor-attn`. Below threshold: cycle-identical to pre-plan; above:
  bit-exact and faster. Then the warp-specialized variant (stork transplant),
  default-off, adopted only if it wins on the real configuration (else a
  measured negative like `MM_SHADOW_EPILOG`).
- **P8 — demo, clipping, measurement, closeout.** Lift
  `gpt2_generate_cc_bench`/`gpt2_generate.py` limits; diagonal-clipped
  M-band S launches; dramsim3 at T=512/1024 recording the score-traffic
  share (the flash-attention pause-point bar) and the B=16 step both
  backends (the dramsim3-vs-fixed gap will widen — quote both);
  full `run_workload_benchmarks.sh` sweep; `bench_compare.py --baseline
  <pre-plan ref>`; consolidation review; docs; atomic commits per phase
  already made — final trigger-table verification.

## Validation (inherited, not invented)

- **Oracles:** `attention_head` at T=64 (stage-level, strongest); the scalar
  decode arm at every (B, T); `gen-ref` at any length (ids + int32 logits);
  the C++ stage goldens for synth CI; `decode_logits_i32.bin` (unmodified —
  TMMA bit-exactness makes it valid for the tensor arm); all existing real
  gates as no-regression locks. No phase may weaken an existing gate.
- **Always-run CI:** synth arbitrary-T prefill (T=160), synth decode past 96
  where the synth arena allows, `attn_ctx_epilog` unit bench, decomposed-vs-
  fused T=64 A/B, tensor-vs-scalar decode A/B, batch synth + pad-row + memo
  gates.
- **Real (skip-without-weights):** two prefill lengths, one long generation,
  the T_cur sweep, `real_a`/`real_b`, flagship-cycle equality where paths
  are meant untouched.

## Risks (top three)

1. **Tensor-arm SMEM budget** (14.5 KB/head vs 32 KB): measure in P6 before
   optimizing; fallback halves the staged t-range.
2. **P repack orientation** — silent-wrong; standalone gate before P·V.
3. **Phase-count discipline:** P2 (layout) and P5 (runtime-T) both touch
   scalar `attention_decode`; keep them separate commits so bisection stays
   clean.

## Pause points (recorded, not implemented — union, minus retired items)

1. Fused two-pass flash-style prefill attention — bar: the P8 dramsim3
   score-traffic measurement (~est. 100–150M-cycle share of a ~1B-cycle
   T=1024 prefill).
2. On-device Kᵀ repack (pairs with 1).
3. Chunked tensor decode for T_pad > ~480 (TMEM multi-residency).
4. Batched decode past the map budget — 1 GiB map decision.
5. Lanes 16..31 idle in tensor softmax sweeps at B=16 (two streams/lane).
6. B > 16 (two Sᵀ column groups; ISA already expresses it; gated on map).
7. Prefill per-head launch fusion (851k/layer) — untouched, still the top
   prefill attention item.
8. Row-masked/narrow-M S tiles near the diagonal — only if P8 clipping
   measurement shows residual triangle waste matters.
9. Packed SIMD (2026-07 audit #1 hardware lever) — NOT retired; stays the
   lever for the scalar arm, softmax sweeps, and elementwise stages. What IS
   retired: the "tensor-core form of the decode dots" item
   (`widely-weaving-wren`), because at B ≥ 16 the dots are not 1×64 anymore.

## Non-goals

Flash/online-rescale attention in any form; continuous/ragged batching;
sampling beyond greedy; map growth beyond 512 MiB; any ISA/RTL/simulator/
spec §2.2 change; TMMA shape generalization; changes to the matmul class or
prefill attention beyond the decomposed T>64 arm.

## Documentation obligations (trigger-table walk, union)

- `resources/perf_sim_arch.md`: `attn_ctx_epilog` kernel + bench, decomposed
  chain, runtime-row kernels, tile-major KV layout, tensor decode arm.
- `resources/kernel_cc_programming_model.md`: transposed-output /
  stationary-small-operand idiom; tile-major cache rule next to the
  engine-vs-SIMT boundary rule; packed-arg row-count idiom (one line).
- `.claude/CLAUDE.md` / `AGENTS.md`: Project Structure (new kernel dir, new
  arms/flags/layout), capability paragraphs, this plan in the history.
- `README.md` + `resources/onboarding.md`: new length limits, demo flags,
  `--no-tensor-attn`.
- `resources/trace_and_perf_counters.md`: only if an arm-split counter lands.
- Architectural spec: **no edit expected** — pure software; a discovered
  spec touch is a scope flag, not a silent edit.
- `UNTESTED.md`: per the standing rule; expected empty — every phase gate is
  a test.

---

## P6 revision (2026-07-30) — the tensor decode form was block-diagonal

Everything above this line is the ORIGINAL plan text, kept intact as design
history. This section supersedes the P6 bullet and the "Tensor decode"
structure passage, and reverses one pause-point disposition.

### The finding: batched lockstep streams do not supply the M dimension

`nimbly-pivoting-lyrebird`'s thesis — "at B = 16 there are 16 query rows per
head, and the array's M dimension is exactly what lockstep batching produces
for free" — is **false**. Both of its matmuls,

```
Sᵀ = K · Qᵀ    A = K[t][d]        B = Qᵀ[d][stream]   C = Sᵀ[t][stream]
ctx = P · V    A = P[stream][t]   B = V[t][d]         C = ctx[stream][d]
```

carry **no stream index on the streamed operand**. `TMMA` computes
`C[i][j] += A[i][k]·B[k][j]`, so the first product evaluates
`Sᵀ[t][j] = Σ_d K[t][d]·q_j[d]` — all sixteen streams' scores against **one**
stream's K. The same defect applies to `V` in the second product.

Batched lockstep decode gives every stream its **own** KV cache; this is not
ambiguous anywhere in the tree:

- `gpt2_decode_layout.h` — "the cache generalizes to B CONTIGUOUS COPIES of the
  single-stream layout: `kv_base(s) = GPT2_KV_BASE + s*GPT2_KV_STREAM_STRIDE`";
- `gpt2_decode_batch.h` — `append_kv_row` is issued per stream, and the
  attention launch passes `AD_PARAM_KV_STRIDE`;
- `attention_decode_kernel.c` (AD_BATCHED) — `k_base + stream*kv_stride + head_off`;
- `attention_decode_cc_bench.cpp` — K/V are seeded distinctly per stream.

Sixteen lockstep streams are sixteen query rows against **sixteen different**
K matrices: a batched GEMV, i.e. a block-diagonal GEMM, which a 16x16x16
weight-stationary array cannot collapse into one GEMM. The M slot is filled for
free only when 16 query rows share one K — prefill (already tensor-form),
multi-query attention, or beam search. None of those is batched decode.

**Corroboration inside the source plan.** lyrebird quotes K/V staging at
~28.3 MB/step, which is `16 streams x 12 layers x 12 heads x 2 x 96 x 64` —
i.e. it already counts per-stream caches. The matmul shape it proposes would
stage each head's K once, not once per stream, for ~1.77 MB. The traffic figure
and the matmul shape cannot both be right.

**The replicated-prompt trap.** `gpt2_decode_batch_real_a` runs 16 IDENTICAL
prompts (prefill is memoized and byte-replicated), so all 16 caches are
identical and the block-diagonal form reproduces the golden exactly. **`real_a`
alone cannot gate decode attention.** `real_b` (stream 1 = the study prompt
rotated by 32) and the distinct-prompt synth gates are the ones that catch it,
as is the unit bench at `n_stream >= 2`. This is now a standing rule: any
attention-arm change must gate on `real_b` + distinct-prompt synth, with
`real_a` necessary but not sufficient.

### The corrected form is per-(head, stream), padded

The only valid tensor form pads the unused dimension 16x and keeps the unit of
work at one (head, stream) pair — the same unit the scalar arm uses:

```
S   = q · Kᵀ    A = q padded to 16 rows (row 0 live)   K-dim = d (4 k-tiles)
                B = Kᵀ[d][t]                           N-dim = t
                C = S[0][t]         1 live row x 16 t per col-tile

ctx = p · V     A = p padded to 16 rows (row 0 live)   K-dim = t (t_tiles)
                B = V[t][d]                            N-dim = d
                C = ctx[0][d]       1 live row x 64 d (2 col-groups, LO+HI)
```

Per (head, stream) at `T_pad` = 96: S is `4 k-tiles x 3 col-groups x (LO+HI)` =
**24 TMMA**; ctx is `6 k-tiles x 2 col-groups x (LO+HI)` = **24 TMMA**. 48
TMMA/unit — the same 48 lyrebird claimed per *head*, now per *(head, stream)*.

**Corrected floor:** `48 x 16 cyc x 16 streams x 12 heads x 12 layers` =
**1,769,472 cycles/step** at B = 16, exactly 16x lyrebird's 110,592. The factor
of 16 IS the padding waste.

### Why the output's fast axis must be t (and d), not the stream

The naive repair — keep `Sᵀ = K·qᵀ` and simply narrow it to one stream, so the
output is `C[t][0]` — is a measured dead end. `TMEMRD(row)` delivers column `c`
to lane `c`, so an output whose column axis is the (now extent-1) stream index
yields **one useful lane per readback**. The softmax then runs serially on lane
0: 96 `TMEMRD` + 96 executions of the per-value chain, against the scalar arm's
3 executions with 32 lanes live.

Instruction counts from the shipped `attention_decode_batch_cc_kernel.elf`
disassembly (per (head, stream) unit, `T_cur` = 96, 3 strided-t chunks):

| phase | scalar arm today | `C[t][0]` form | corrected `C[0][t]` form |
|---|---|---|---|
| A scores | ~1,650 | ~150 (TMMA + staging) | ~150 |
| B softmax | ~505 (352 = rowmax tree) | **~4,000** | ~505 |
| C P·V + epilog | ~2,630 | ~150 | ~150 |
| **total** | **~4,785** | **~4,300 (≈1.1x)** | **~805 (≈5.9x)** |

(Cross-check: `4,785 x 2,304 units` = 11.0M instructions/step against the
measured ~11.2M-cycle attention class at IPC ~0.82 — the counts are sound.)

So the output column axis must carry `t` for S and `d` for ctx. `ctx = p·V`
already does (`B = V[t][d]`, native cache orientation). `S = q·Kᵀ` requires the
B-operand `Kᵀ[d][t]`, which the P2 tile-major cache — deliberately built as
`[t][d]` to serve K-as-A and V-as-B with one layout — does not supply. TMMA has
no transpose mode, and an on-device per-unit transpose (6 KB SIMT scatter per
(head, stream)) costs more than it saves.

**Consequence: the tensor arm needs a Kᵀ operand the current layout cannot
provide.** The costed option is a **Kᵀ mirror block** alongside K and V
(`[d_tile][t_tile][16 d][16 t]`, same §2.2 swizzle), written by the host-side
`append_kv_row` and the prefill K/V harvest hook. Cache DRAM grows 2 blocks ->
3 (+50%: 28.3 MB -> 42.5 MB at B=16/T=96, inside the 128 MiB above
`GPT2_KV_BASE`; `gpt2_kv_budget_fits` and the per-B depth table need
re-deriving). The scalar arm is untouched — it keeps reading `K[t][d]` and
remains the permanent oracle. **Honest caveat:** the append is host-side in this
harness, so the transposed write (64 scattered byte-stores per head/layer/stream
/step, ~147 KB/step) costs **zero simulated cycles**; on real hardware it is a
small real cost, best folded into the qkv requant epilog rather than measured
here. This is an un-modelled cost and must be stated wherever the arm's win is
quoted.

### Honest projections (report, don't promise)

At B = 16, fixed backend, corrected form:

| Quantity | Today (post-P5) | Projected |
|---|---|---|
| Attention class / step | ~11.2M cyc | ~2.5-3.5M cyc (**~3.2-4.5x**) |
| Array floor component | — | 1,769,472 cyc |
| Step total | ~22.8M cyc | ~14-15M cyc (**~1.4-1.5x**) |

Not lyrebird's 10-16x. The residual is the padding waste (15/16 of the array's
N slots idle) plus the 352-instruction cross-lane rowmax tree, which becomes
~44% of the corrected form's instruction count and is the next lever (packed
SIMD, pause point 9, or a shallower tree).

### Arm-selection consequence

Selection can no longer be a threshold on **B**. The padding waste is
`15/16` regardless of batch size — the unit of work is (head, stream) in both
arms, so the tensor arm's advantage over the scalar arm is **B-independent**.
The crossover is a function of **T and shape**: the tensor arm's fixed
per-unit overhead (copy-engine descriptors, `TMEMZ`, base-select switches,
`TWAIT`/barrier schedule) is amortized over `T_pad`, so it wins above some
`T_cur` and loses below it, at every B including B = 1. P7 must therefore sweep
**T x warp count** and pick a T threshold, not sweep B. `--no-tensor-attn`
remains the oracle-forcing flag.

### Pause-point 9 reversal

Pause point 9 recorded the "tensor-core form of the decode dots"
(`widely-weaving-wren`) as **retired**, on the premise that "at B >= 16 the dots
are not 1x64 anymore". That premise is false: per (head, stream) the dots are
still exactly `1x64 · 64xT_cur`, at every B. The retirement is **REVERSED**.
The item is re-opened and this section is its corrected form: the dots go on the
array in M-padded shape, at 1/16 array utilization, gated on the Kᵀ mirror
block. What genuinely remains retired is nothing — packed SIMD (also pause
point 9) was already recorded as NOT retired and stays the strongest lever for
the scalar arm, the rowmax tree, and the softmax chain.

### Revised P6 gate order

1. Kᵀ mirror block (host layout + append + harvest), scalar arm untouched;
   existing decode gates bit-exact and cycle-neutral.
2. Standalone `S = q·Kᵀ` stage, gated vs host-computed scores at
   `n_stream >= 2` with **distinct per-stream caches** — the gate that catches
   the block-diagonal bug — and measured against the scalar arm's phase A.
3. P repack standalone vs a host-computed P (orientation is silent-wrong).
4. ctx, epilog, end-to-end.
5. Full matrix `T_cur x warps x B in {1,2,4,8,16}` incl. ragged and >96;
   then `real_b` + distinct-prompt synth (mandatory) and `real_a` (necessary,
   not sufficient); divergent branches 0.

## P7 (2026-07-30) — arm selection, and the AD_WSPEC negative

### There is no crossover

The P6 revision predicted a T threshold. The sweep found none: the tensor arm is
faster at **every** measured point. Scalar/tensor cycles per launch, real 12-head
config (`attention_decode_cc_bench`, fixed backend):

| nw \ T_cur | 16 | 32 | 48 | 64 | 96 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.66x | 1.99x | 2.38x | 2.64x | 3.10x | 3.43x | 4.20x | 4.76x |
| 2 | 1.49x | 1.80x | 2.14x | 2.38x | 2.86x | 3.22x | 4.16x | 5.92x |
| 4 | 1.55x | 1.83x | 2.22x | 2.48x | 2.97x | 3.38x | 4.31x | 5.00x |
| 8 | 1.59x | 1.90x | 2.30x | 2.56x | 3.01x | 3.36x | 4.07x | 4.66x |

(B = 16. The same sweep at **B = 1** lands within ~0.1x everywhere — 1.47x/2.72x/
4.63x at T = 16/96/512, nw = 8 — confirming the M-padding waste is
batch-independent, as the P6 revision argued.) Below the table's floor it still
wins: at nw = 8, B = 16, T_cur = 1 the scalar arm takes 333,707 cycles against
the tensor arm's 264,836 (**1.26x**), because the tensor arm's per-unit cost is
dominated by fixed staging that a 1-position launch pays anyway.

**Selection rule as implemented:** tensor arm ON unless forced off. Its footprint
is flat in T (48 TMEM rows, 3,712 B SMEM per warp) and its only structural
requirement is the Kt mirror, which the layout now always carries — so no
validity bound survives to test against. `--no-tensor-attn` (and either
pre-existing scalar force flag) selects the scalar oracle. This lives at the same
resolution point as the MT16 narrow-M override.

**Scoping decision (deviation, deliberate):** the flip covers the BATCHED decode
path only. `gpt2_decode_step.h`'s B = 1 adapter stays pinned to the LOOPED arm,
preserving its documented cycle-identity invariant. The tensor arm would win
there too, but at B = 1 decode is matmul/weight-streaming bound (matmul 83.7% of
the step), so the step-level gain is ~5% — not worth spending the invariant on.
Flipping it is a separate, deliberate change.

### The TMEMZ tax (found while diagnosing wspec, fixed)

`TMMA` writes all 16 rows of a row-block, but M-padding means only **row 0** of
each block is ever read — rows 1..15 are the zero-padded A rows' products. `TMEMZ`
occupies the array, so zeroing the 15 dead rows was pure tax: **38,363 of the
launch's 185,819 array cycles (20.6%)** at T_cur = 65. Zeroing only the live row
(dead rows accumulate unread int32 garbage — harmless) cuts TMEMZ per unit from
`16*groups + 32` to `groups + 2`. Measured, nw = 8, B = 16: T = 96
380,953 -> **362,020** (-5.0%), T = 512 1,162,779 -> **1,061,762** (-8.7%),
bit-exact, and the table above already includes it.

### AD_WSPEC: reasoned negative, NOT built

The stork transplant was not implemented. Four measurements say it cannot win
here, and the last one says it cannot even be built at 8 warps:

1. **The orchestrator FIFO is already saturated.** The real B = 16 launch shows
   `fifo_full` 64,447 cycles = **17.0%** of the launch — eight ordinary warps
   already issue tensor work faster than the array retires it. Warp
   specialization adds issue-ahead capacity, which is not the scarce resource.
2. **Warp parallelism is already exhausted.** Doubling 4 -> 8 warps buys only
   **1.05x-1.13x** across the whole T range (1.11x at T = 96). Redistributing the
   existing eight warps' work cannot buy much when adding four more buys 11%.
   The arm is array/dependency-bound, not occupancy-bound.
3. **The handoff granularity is wrong by two orders of magnitude.** The
   producer/consumer boundary is one 32-position column group of ONE
   (head, stream) unit — roughly 130 array cycles of TMMA against ~40
   instructions of softmax, and **576 handoffs per launch** (3 groups x 192
   units). `solely-steering-stork` amortized ONE all-warp `BARRIER` over a whole
   64x128 SM tile.
4. **The pipelined form does not fit TMEM.** Avoiding a ping-pong (S -> softmax
   -> P -> ctx is a tight cycle *within* a unit) requires software-pipelining
   across UNITS, i.e. two units resident per warp = 96 TMEM rows/warp. At 8 warps
   that is **768 > 512 physical rows**.

Recorded as a measured negative, `MM_SHADOW_EPILOG` precedent. What the wspec
diagnostics actually bought was finding #2 above.

**Remaining headroom, ranked** (real B = 16, T_cur = 65 launch, post-fix): array
busy ~41% of the launch; the balance is `twait` (625,918 warp-cycles = ~20.7% of
wall per warp) on the serial stage -> TMMA -> drain -> readback -> repack -> TMMA
-> drain chain *within* a unit. The cheapest attack is a **second S accumulator
parity** (ping-pong the 16-row S block so group g+1's TMMA overlaps group g's
readback) — 64 TMEM rows/warp x 8 warps = exactly 512, the physical limit. Not
attempted here.

## P8 (2026-07-30) — closeout

### Headline numbers

| | pre-plan (cee3e6d) | now | |
|---|---|---|---|
| Real prefill T=64, fixed | 43,755,231 | **43,755,231** | untouched, bit-exact |
| Prompt length ceiling | 64 | **1..1024** | map-budget bound, not a kernel shape |
| Decode KV depth ceiling | 96 | **map-budget** (1024 at B<=4) | |
| B=16 decode step, fixed | 23,544,075 | **16,669,697** | 1.41x |
| B=16 aggregate tok/s, fixed | 101.94 | **143.97** | |
| B=16 decode step, DDR3-800 | — | **22,430,085** | 107.00 tok/s |
| Decode attention class, fixed | 11,186,828 (47.5%) | **4,312,451 (25.9%)** | 2.59x |

**Quote both backends.** Fixed 143.97 vs DDR3 107.00 tok/s — the fixed/DDR3 gap
WIDENED from 1.23x (pre-plan 105.11/85.44) to **1.35x**, exactly as the plan
predicted: the tensor arm compresses the same K/V staging traffic into a shorter
step. On DDR3 the matmul class rises to 59.7% and attention falls to 22.5%.

`bash tests/run_workload_benchmarks.sh`: **25/25 pass**.
`bench_compare.py --baseline cee3e6d`: **+0.0% on every covered benchmark**
(15 of them) — a clean no-regression result for everything outside the decode/
prefill attention paths. **Tooling gap found:** `tools/bench_compare.py` carries a
hardcoded bench list that predates the whole GPT-2 chain, so it covers none of
`mlp_forward_cc`, `layernorm_full_cc`, `softmax_causal_cc`, `attention_head_cc`,
`attn_ctx_epilog_cc`, `requant_epilog_cc`, `resid_add16_cc`, `gpt2_prefill_cc`,
`gpt2_decode_gen_cc`, `gpt2_decode_batch_cc` — i.e. none of this plan's subject
matter. The workload sweep does cover them. Left unfixed (a scope call).

### Diagonal-clipped M-band S launches: NOT IMPLEMENTED — premise false

Scope decision 7 assumed this was "zero kernel change, host launch geometry
only". It is not, and the blocker is structural:

* `matmul_shared` uses its `n` argument as BOTH the N extent AND the C row pitch
  (`c_base + (m_row*n + n_col + lane)*4`). Clipping N per M-band therefore
  compacts the score rows instead of leaving them at the global `t_pad_n` pitch
  that `softmax_causal` reads.
* Running `softmax_causal` per band over a compact band buffer would fix the
  pitch, but its causal predicate masks columns with `~((row - col) >> 31)` on
  its OWN row index — a band starting at global row m0 needs `j <= m0 + i`, and
  there is no row-offset argument.

So clipping needs exactly one of: a separate C-pitch argument on `matmul_shared`
(all six arg slots are already used — would need arg packing, the MM_FUSE arg3
precedent), or a row-offset argument on `softmax_causal` (much smaller; the band
form then works end to end). **The prize is also below the plan's estimate:** the
S/P.V work scales as `sum_b 64 * pad128(64(b+1))` against `T*T`, which is
**1.60x at T=512 and 1.78x at T=1024**, not ~2x — the 128-granular column pad
costs at the head of every band. Recorded as a costed follow-on, not attempted.

### Flash-attention pause point: the bar, and it is CLEARED more decisively than estimated

Score-matrix DRAM traffic in the decomposed prefill arm is exact from the layout:
per head-layer the S buffer is written once and read once (`4*t_pad_m*t_pad_n`
bytes each) and P likewise (`1*` each) — **~10*T^2 bytes per head-layer**, i.e.
`10*T^2*144` for 12 layers x 12 heads:

| T | score traffic | at the measured ~4.9 B/cyc streaming rate |
|---|---|---|
| 512 | 377.5 MB | ~77M cycles |
| 1024 | 1,509.9 MB | **~308M cycles** |

The plan estimated a ~100-150M-cycle share of a ~1B-cycle T=1024 prefill. The
arithmetic says **~308M — 2-3x the estimate, roughly 30% of the prefill**. The
flash-attention bar is therefore cleared with room to spare, and fused two-pass
attention becomes the single largest remaining prefill item at long context.
**This is ANALYTIC** (exact byte counts x a measured streaming rate), not a
counter reading; a measured number wants a per-region DRAM-traffic counter, which
does not exist and would be a simulator change (out of scope here).

### Pause points — final state

1. **Fused two-pass flash-style prefill attention** — bar CLEARED (above,
   ~308M cycles / ~30% of a T=1024 prefill). Now the top long-context item.
2. **On-device Kt repack** — still open; pairs with 1.
3. **Chunked tensor decode for T_pad > ~480** — RETIRED as stated. The shipped
   arm's TMEM/SMEM footprint is flat in T (48 rows, 3,712 B per warp), so no
   depth limit survives; the bound the item named never materialised.
4. **Batched decode past the map budget** — open, and now tighter: the Kt mirror
   costs +50% cache DRAM (B=16 -> T <= 288).
5. **Lanes 16..31 idle in the tensor softmax sweeps** — VOID. It described the
   block-diagonal form; the shipped per-(head, stream) form uses all 32 lanes
   (lane L owns t = 32g + L).
6. **B > 16** — open, unchanged.
7. **Prefill per-head launch fusion** (851k/layer) — open, unchanged.
8. **Diagonal-clipped / row-masked S near the diagonal** — costed above; needs a
   `softmax_causal` row offset. 1.60x-1.78x on the S class, not 2x.
9. **Tensor-core form of the decode dots** — the `widely-weaving-wren`
   retirement was PREMISE-FALSE (see the P6 revision) and was reversed, then
   delivered in corrected M-padded form. **Packed SIMD stands unretired** and is
   still the strongest lever for the scalar arm, the softmax chain and the
   elementwise stages.
10. **Second S accumulator parity** (NEW, from P7): ping-pong the 16-row S block
    so group g+1's TMMA overlaps group g's readback. 64 TMEM rows/warp x 8 warps
    = exactly 512, the physical limit. Attacks the 625,918 warp-cycles of
    `twait` on the within-unit serial chain.
11. **B=1 decode adapter on the tensor arm** (NEW, from P7): worth ~5% of the
    batch-1 step (decode is matmul-bound at B=1); deliberately not taken, to
    preserve `run_decode_step`'s cycle-identity invariant.
12. **The P.V 2-warp pin** in the decomposed prefill arm (N = hd = 64 needs
    n_blocks <= 2) — unchanged; a narrower-N matmul build would lift it.

### Consolidation review — deferred findings

Four findings that stated something FALSE about shipped behaviour were fixed
before commit (dead `--tensor-attention` flag now genuinely forces the arm plus a
contradiction check; stale "NOT the default" comments in `gpt2_decode_batch.h`
and the bench; `softmax_causal`'s `[T][T]` / `T=64` / `ceil(T/num_warps)` /
`row < T` / "s is a kernel arg" contract drift; and `gpt2_decode_layout.h`'s
`12*2*12*6144` footprint arithmetic, which predated the Kt mirror). The rest were
accepted as deferrals:

- **`AttnArm` enum consolidation** — three booleans (`looped`/`batched`/`tensor`)
  encode one three-way choice across `BatchElfs` and `BatchOptions`; an enum
  would delete the precedence logic and the contradiction check. Highest-leverage
  cleanup on this list.
- **Six-copy ELF-fallback dedup** — the `#ifndef FOO_ELF / #define` block is
  repeated across the decode/prefill benches and headers.
- **`fold()` `cls_div` gap** — a class divisor path that no caller exercises.
- **Narrow-M lm_head selection drift** — `gpt2_decode_prefill.h:278` and
  `gpt2_prefill_cc_bench.cpp:426` resolve the MT16 override independently and
  could diverge.
- **`tools/bench_compare.py` list coverage** — hardcoded and predating the whole
  GPT-2 chain (see the P8 closeout).
- **`attention_decode_cc_bench` unregistered** in `run_workload_benchmarks.sh`,
  so the tensor arm's unit bench is not in the canonical sweep.
- **Dead constants** — `AD_PARAM_BYTES` / `AD_PARAM_BYTES_BATCHED` and some
  layout macros are now referenced only by their own static assertions.
- **`--t1` alias** retained for compatibility after the row count became runtime.
- **Misc comment drift** in the decode benches.
