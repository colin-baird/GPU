# Tensor-form batched decode attention (`nimbly-pivoting-lyrebird`)

**Thesis.** Batched lockstep decode already supplies the operand that decode
attention was missing. `attention_decode`'s shape was rejected for the tensor
core as `1×64 · 64×T_cur` — one query row against a 16-row array is 1/16
utilization, so the kernel computes per-lane scalar 64-MAC dots on the 4-lane
multiply unit. At B = 16 there are **16 query rows per head**, and the array's
`M` dimension is exactly what lockstep batching produces for free. Reorienting
the two attention matmuls onto `TMMA` — with the score matrix computed
**transposed** so that the KV cache stays the streaming operand and only the
1 KB Q block is transposed — takes the decode attention class from ~10.07M
cycles/step to a ~110k-cycle array floor. **Zero ISA change, zero RTL change,
zero new goldens.** This retires the "tensor-core form of the
`1×64 · 64×T_cur` dots" pause point recorded in
`project-plans/widely-weaving-wren.md` by observing that at B ≥ 16 the dots are
not `1×64` anymore.

**Where the cycles are today** (measured, `widely-weaving-wren` Phase 3
closeout, B = 16, fixed backend): step = 22.8M cycles ≈ 1,427,055
cycles/aggregate token; attention is the **top class at 44.1%** (~10.07M
cycles/step) and is real scalar-MAC work, not launch serialization — one
`attention_decode` launch measures IPC 0.82, 61.5% scalar-MUL occupancy, zero
`twait`. The matmul class is ~13.39M cycles/step (415,004,657 over 31 steps)
and is invariant in B by construction.

**Why this shape.**

- **Prefill attention is already tensor form.** `attention_head_kernel.c`
  computes Q·Kᵀ into TMEM rows 0..127 and P·V into rows 128..255 via
  `TMMA`/`TMEMZ`/`TWAIT`. Prefill attention's residual cost is the 12
  sequential near-zero-tensor per-head launches (851k/layer) — a launch-fusion
  item, not a tensorization item, and **out of scope here**.
- **Transpose the small operand, not the cache.** The naive form
  `S = Q·Kᵀ` wants the B-operand to be `Kᵀ[d][t]`, i.e. a transposed cache.
  Computing `Sᵀ = K·Qᵀ` instead puts the cache in its native `[t][d]`
  orientation as the streaming A-operand and transposes only the 16×64 Q block
  (1 KB). K is also the *right* operand to stream: the array is
  weight-stationary, Q is small and reused across every one of the T_cur keys.
- **V needs no transpose at all.** `ctx = P·V` wants B-operand `V[k=t][j=d]` —
  the cache layout as stored.
- **The softmax gets cheaper, not harder.** `TMEMRD` of an `Sᵀ` row lands one
  key position across 32 lanes with lane `c` = stream `c`. Row-max and row-sum
  become per-lane accumulations across successive `TMEMRD`s: **both cross-lane
  reduction trees and both `__syncthreads()` per wave disappear.**
- **Bit-exactness is free.** `TMMA` accumulates the same signed int8×int8→int32
  products with wrapping adds (spec §2.2). Reassociating an exact integer sum
  changes nothing, so the existing `decode_logits_i32.bin` gate and
  `gpt2_golden::attention_decode_row_reference` stay valid unmodified — same
  property that made `widely-weaving-wren` cheap to validate.

## Proposed scope (defaults — confirm at kickoff)

1. **B = 16 is the design point; B < 16 keeps the scalar arm.** The tensor arm
   pads the stream dimension to the 16-row tile, so its utilization is B/16.
   Ship it as an **arm selection** on B (threshold measured in Phase 3, expected
   B ≥ 4), with the existing scalar kernel retained as the production arm below
   the threshold **and as the permanent A/B oracle** — the `MM_SIMT_STAGE` /
   `--no-wspec-matmul` precedent.
2. **KV cache becomes tile-major** (`§ The structure`). This is a host-layout
   change in `gpt2_decode_layout.h` plus a change to the append descriptor and
   to the prefill K/V harvest hook. It is the one invasive piece.
3. **T ceiling stays at `GPT2_DECODE_T_MAX` = 96** for this plan. Interaction
   with `plainly-stretching-plover` (arbitrary-length, T→1024) is a sequencing
   question, not a conflict — see `§ Interaction with in-flight plans`.
4. **Softmax stays scalar** (per-lane-per-stream). Lanes 16..31 idle at B = 16;
   an SFU-side packing of two streams per lane is a recorded pause point, not
   v1.
5. **No new ISA, no RTL, no spec §2.2 change.** If any phase discovers it needs
   one, that is a stop-and-report, not a scope expansion.

## The structure

### The two matmuls

```
Sᵀ = K · Qᵀ      A = K[t][d]        16 t-rows × K=64      ← native cache layout
                 B = Qᵀ[d][stream]  K=64 × 16 streams     ← transpose 1 KB
                 C = Sᵀ[t][stream]  ceil(T_cur/16)·16 TMEM rows × 16 cols (LO)

ctx = P · V      A = P[stream][t]   16 streams × K=T_pad  ← repack from TMEMRD
                 B = V[t][d]        K=t × 16 d            ← native cache layout
                 C = ctx[stream][d] 16 TMEM rows × 64 cols (2 row-groups, LO+HI)
```

Per head at T_pad = 96, B = 16: `Sᵀ` is 6 row-tiles × 4 k-tiles × 1 col-tile =
**24 TMMA**; `ctx` is 1 row-tile × 6 k-tiles × 4 col-tiles = **24 TMMA**. 48
TMMA/head → 576/layer → **6,912 TMMA/step** → 6,912 × 16 = **110,592 cycles** of
array occupancy per step for all 12 layers × 12 heads × 16 streams. That is the
floor the plan is chasing, against ~10.07M today.

### Tile-major KV cache (the invasive piece)

A 16×64 block of `[t][d]` is four 256 B `TMMA` tiles (d-groups of 16), and
staging that from the current row-major 64 B rows is an `L=16, stride=64`
`CPSHAPE` descriptor — precisely the 8× line-read amplification case that made
the flat-copy kernels lose under the copy engine
(`project-plans/swiftly-ferrying-osprey.md`). Fix it at the source: store K and
V as

```
[head][t_tile][d_tile][16 t][16 d]   int8, XOR-swizzled per spec §2.2
```

- **Append cost is unchanged in kind.** Appending token `t` for one head writes
  four 16 B chunks at stride 256, into row `swz(t & 15, tile_base)` of each of
  the four d-tiles — instead of one contiguous 64 B row. Four short stores
  instead of one, per head per layer per stream, once per step. Negligible; the
  swizzle is one XOR of the low 3 bits (`gpu_tile_swz`).
- **Staging becomes contiguous.** A head's K block for a t-tile range is a
  contiguous run of 256 B tiles → one flat copy-engine descriptor, no
  amplification, no cross-row line reuse required (the recorded engine
  improvement stays unneeded).
- **One layout serves both operands.** K-as-A and V-as-B want the identical
  `[t][d]` tile shape, so K and V blocks are structurally the same.
- **The scalar arm must keep working on the new layout** (it is the oracle).
  Its per-lane strided reads become tile-indexed reads; this is an addressing
  change to Phases A and C of the existing kernel, not a restructure.

### Softmax and the P repack

With `Sᵀ` in TMEM, lane `c` owns stream `c` for the entire row sweep:

- **Phase A′ (row max).** Loop `TMEMRD` over the T_pad `Sᵀ` rows, folding
  `max` per lane. Padded/invalid `t ≥ T_cur` contribute `INT32_MIN` by the
  existing branchless sign-shift mask. **No barrier.**
- **Phase B′ (P + denominator).** Second `TMEMRD` sweep: delta → EXP2NEG →
  `sra_round` → clip, masked to 0 for invalid `t`, accumulating the
  denominator per lane. **No barrier.** P must land as A-tiles
  `P[stream][t]`, so pack four consecutive `t` bytes into one word per lane and
  emit one `SHST` per 4 rows (SMEM stores are word-masked — no byte-granular
  store path, spec §2.4/§5.7).
- **Phase C′ (epilog).** `ctx` comes back as 16 TMEM rows × 64 columns; the
  existing RECIP_NORM + per-column requant math is unchanged, now with lane `c`
  ↔ stream `c` for the denominator and lane ↔ `d` for the columns. One repack
  of `den` across lanes (or keep it in SMEM) bridges the two orientations.

The wave loop over the flattened `(head, stream)` space collapses to a wave
loop over **heads only** — the stream dimension is inside the tile. 12 heads
over 8 warps is 2 waves at 75% occupancy again, which is why the steering-warp
structure below matters more than it did for the flattened scalar arm.

### TMEM and SMEM budget

- **TMEM** is 512 rows × 32 cols (spec §7.1). One head needs 96 rows for `Sᵀ`
  plus 32 for `ctx` = 128 rows → **4 heads resident**, or 2 heads
  double-buffered. `TMEMZ` before each accumulate chain: 128 rows/head →
  18,432 `TMEMZ`/step, ~0.2% of the array floor.
- **SMEM** per head in flight: K 6 KB + V 6 KB + P 1.5 KB + Qᵀ 1 KB ≈ 14.5 KB
  against the 32 KB scratchpad → two heads in flight, which is exactly enough
  to double-buffer the copy engine against the array. This is the tightest
  constraint in the plan and the most likely source of a Phase-2 redesign.
- **Warp specialization.** The structure transplants from
  `project-plans/solely-steering-stork.md` directly: warp 0 issues every
  `CPASYNC` descriptor and every `TMMA` into one TMEM parity while warps 1..7
  run the softmax sweeps and the P repack out of the other, one all-warp
  `BARRIER` per head-tile. Build it as a **variant arm** (`AD_WSPEC`) after the
  data-parallel form is bit-exact, per the stork precedent.

## Phases

Each phase ends at a green `cmake --build build --target check` plus its own
gate. No phase is allowed to weaken an existing gate.

- **Phase 0 — measurement baseline and shape confirmation.** Per-class cycle
  split of one B=16 step with the attention class broken down into
  score-dot / softmax / P·V / epilog sub-costs; confirm the ~10.07M and the
  4-lane MUL saturation; record the K/V staging byte count per step (expected
  ~28.3 MB) and the resulting B/cyc if the class hit its floor. **Gate:** the
  measured attention share reproduces 44.1% ± 1pp; the arithmetic floor is
  confirmed at 110,592 cycles/step. Stop-and-report if the floor is off by more
  than 2×.
- **Phase 1 — tile-major KV cache, scalar arm only.** Change
  `gpt2_decode_layout.h`, the append descriptor (`append_kv_row` in
  `gpt2_decode_batch.h`), the prefill K/V harvest hook
  (`gpt2_decode_prefill.h`), and the scalar `attention_decode` addressing. No
  tensor code. **Gate:** every existing decode gate still bit-exact —
  `gpt2_decode_batch_real_a` (all 16 streams, all 50257 columns),
  `_real_b`, all synth gates including `_memo` / `_memo_replicate`, and
  `attention_decode_cc_bench` across the T_cur × warp-count × n_stream matrix.
  Cycle delta reported, expected ≈ 0.
- **Phase 2 — the tensor arm, data-parallel.** New `AD_TENSOR` build of
  `attention_decode_kernel.c`: Qᵀ stage, `Sᵀ = K·Qᵀ`, the two barrier-free
  `TMEMRD` sweeps, the P repack, `ctx = P·V`, existing epilog. **Gate:**
  `attention_decode_cc_bench` bit-exact vs
  `gpt2_golden::attention_decode_row_reference` across the full matrix at
  B ∈ {1,2,4,8,16}; then `gpt2_decode_batch_real_a` bit-exact end-to-end.
  Report cycles/step and the class share.
- **Phase 3 — arm selection.** Sweep B ∈ {1,2,4,8,16} × warp counts, pick the
  crossover, wire it into the same selection point the MT16 narrow-M override
  uses. **Gate:** below-threshold configurations are cycle-identical to
  pre-plan; above-threshold are bit-exact and faster. `--no-tensor-attn`
  forces the scalar arm (the permanent oracle flag).
- **Phase 4 — warp-specialized variant (`AD_WSPEC`), default-off.** Steering
  warp issues descriptors + TMMA; epilog fleet runs softmax and the repack.
  **Gate:** bit-exact; adopted as default only if it wins on the real
  configuration, otherwise recorded as a measured negative like
  `MM_SHADOW_EPILOG`.
- **Phase 5 — closeout.** Full `run_workload_benchmarks.sh` sweep, both memory
  backends, `bench_compare.py --baseline <pre-plan ref>`, consolidation review,
  documentation walk, single atomic commit per the trigger table.

## Validation

The gate structure is inherited, not invented — that is the point of the
bit-exactness argument:

- **Real A** (`gpt2_decode_batch_real_a`, B=16): every stream's per-step int32
  logits row bit-exact vs `decode_logits_i32.bin` across all 50,257 true-vocab
  columns. This is the end-to-end gate and it is unmodified.
- **Real B** (`gpt2_decode_batch_real_b`, B=2): stream-vs-solo with the
  `stream0 != stream1` positive control — catches a tile-major append that
  aliases across streams.
- **Unit** (`attention_decode_cc_bench`): the tensor arm vs
  `attention_decode_row_reference` at T_cur ∈ {1, 33, 65, 96} — the ragged-T
  cases are the ones that exercise tile padding, and the invariant to prove is
  that padded `t ≥ T_cur` produce **P = 0** so the padded k-slices of `P·V`
  contribute nothing.
- **Synth CI** (always-run): the batch synth gates plus the B < tile pad-row
  invariant, all against `gpt2_decode_synth.h`'s single golden trace.
- **Divergence counter:** runtime divergent-branch count must stay **0** — the
  wave loop is now over heads only (fewer tainted bounds), so this should
  improve, not regress.

## Measured expectations (report, don't promise)

At B = 16, fixed backend, if the class lands within 5–10× of its floor:

| Quantity | Today | Projected |
|---|---|---|
| Attention class / step | ~10.07M cyc (44.1%) | ~0.6–1.1M cyc (~5–8%) |
| Step total | 22.8M cyc | ~13.5–14.0M cyc |
| Cycles / aggregate token | 1,427,055 | ~845k–875k |
| Aggregate tok/s @ 150 MHz | 105.11 | ~170–180 |
| MFU (250 MOP/token vs 76.8 GOP/s) | 34% | ~55–58% |

At B = 1 the same kernel is ~110k padded vs ~442k scalar (≈4×), but batch-1
decode sits at the ~124 MB/token weight-streaming wall, so the wall-clock
movement there is small — which is why arm selection, not replacement, is the
shipping shape.

## Risks

- **SMEM capacity (highest).** 14.5 KB/head against 32 KB leaves exactly two
  heads in flight. If double-buffering the copy engine against the array needs
  more, the fallback is halving the staged t-range per pass (3 t-tiles instead
  of 6), which doubles descriptor count and costs re-staging of Qᵀ. Measure in
  Phase 2 before optimizing.
- **DRAM pressure rises.** K/V staging (~28.3 MB/step) is unchanged in bytes
  but compresses into a ~13.5M-cycle step alongside the ~124 MB weight stream:
  combined ≈ 11 B/cyc. The dramsim3-vs-fixed gap (today 85.44 vs 105.11 tok/s)
  will **widen**, and the honest headline should quote both. The known
  ~5M cycles/step of launch-serialization headroom is the lever that recovers
  it, and it is not in this plan.
- **The P repack is the one genuinely new piece of device code.** Orientation
  bugs there are silent-wrong, not crash-wrong. Mitigate by gating the repack
  standalone in `attention_decode_cc_bench` against a host-computed `P` before
  wiring `P·V`.
- **Two arms over one layout.** The scalar arm must be maintained on the
  tile-major cache. That is deliberate (it is the oracle) but it is real
  ongoing cost, exactly as `MM_SIMT_STAGE` is.

## Interaction with in-flight plans

`project-plans/plainly-stretching-plover.md` (arbitrary-length prefill+decode)
also rewrites `attention_decode` — it makes T runtime and evicts the per-warp
score/P rows to DRAM. The two do not conflict but they collide in the same
file, and **plover should land first**: its DRAM eviction disappears entirely
under this plan (`Sᵀ` lives in TMEM, and the P repack is tile-sized, not
T-sized), so doing lyrebird first would build a structure plover then has to
re-derive. Sequenced the other way round, lyrebird inherits plover's runtime-T
strides and the tile count simply becomes `ceil(T_cur/16)`. Flag at kickoff:
plover's `AD_T_MAX`-sized SMEM rows are the thing this plan deletes.

## Pause points (recorded, not implemented)

1. **Lanes 16..31 idle in the softmax sweeps at B = 16.** Packing two streams
   per lane, or two `TMEMRD` rows per lane, would halve the sweep. Measure the
   sweep share in Phase 2 before deciding.
2. **B > 16.** The tile is 16 rows; B = 32 is two tiles and two `Sᵀ` column
   groups (LO + HI), which the ISA already expresses. Gated on the KV map
   growth decision, not on the kernel.
3. **Prefill attention launch fusion.** The 12 sequential per-head launches
   (851k/layer) are untouched here and remain the top prefill attention item.
4. **Packed SIMD** (the 2026-07 bottleneck-audit #1 hardware lever) is
   **not** retired by this plan — it stays the lever for the scalar arm, the
   softmax sweeps, and the elementwise stages. What this plan retires is
   specifically the "tensor-core form of the decode dots" item.

## Non-goals

- No ISA, RTL, or spec §2.2 change. No `TMMA` shape generalization (row-masked
  TMMA below M=16 remains superseded).
- No flash-attention / online-rescale form — it cannot reproduce
  `_attention_fixed` bit-exactly (the plover finding, unchanged here).
- No change to prefill attention, the matmul class, or the elementwise stages.
- No continuous/ragged batching. Lockstep only.

## Documentation obligations (trigger table walk)

- `resources/gpu_architectural_spec.md` — **no change expected** (no
  architectural behavior change). If a phase proposes one, that is a
  stop-and-report.
- `resources/kernel_cc_programming_model.md` — **required**: the
  transposed-output / stationary-small-operand idiom and the tile-major cache
  layout rule belong next to the existing engine-vs-SIMT boundary rule.
- `AGENTS.md` — Project Structure entries for `attention_decode_cc/` and
  `gpt2_decode_cc/` (new arm, new layout, new flags); the decode passage in
  "What This Is".
- `README.md` / `resources/onboarding.md` — only if a new user-visible flag
  (`--no-tensor-attn`) is added, which it is.
- `resources/trace_and_perf_counters.md` — only if a new counter is added for
  the arm split.
- `UNTESTED.md` — expected empty for this plan; every phase gate is a test.
