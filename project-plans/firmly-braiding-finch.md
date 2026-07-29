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
