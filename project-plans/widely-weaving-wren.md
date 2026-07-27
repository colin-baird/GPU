# Batched decode streams (`widely-weaving-wren`)

**Thesis.** Decode B independent token streams per step by making rows 0..B−1
of the existing M-padded matmul A-staging buffers real — one stream's
activation per row — so the five per-step matmul launches (already computing
16 rows and discarding 15 post-MT16) produce B tokens for the same cycles and
the same ~124 MB/step weight stream. Target: **~110 aggregate tok/s at B=16
(fixed backend)** from the measured 2026-07-26 baseline of 10.11M cycles/token
(~14.8 tok/s), with per-stream step latency growing only ~2×. This is the #1
recorded decode lever past the DDR3 weight-streaming wall
(`quietly-caching-heron` pause point 1; the 2026-07 bottleneck audit), and v1
is **pure host-harness + DEFINES-rebuild work — zero new hardware, zero new
kernel source in Phase 1**.

**Why this shape (all inputs measured).**

- Post-MT16, every decode matmul runs the `MM_MT16` build at 4 warps: 16 rows
  computed, 1 useful. Per step: projections 5.81M + lm_head 2.67M = **8.48M
  cycles — invariant for 1..16 streams**. Batching divides the per-token
  matmul cost by B with literally no launch change.
- The weight stream is the wall on honest DRAM: 15.05M cycles/step DDR3 vs
  ~13.8M streaming floor (124 MB at ~9 B/cyc). B=16 amortizes it to
  ~0.9M cycles/token — the only software route past the wall (faster DRAM is
  the only hardware route; sub-M=16 row-masked TMMA is measured-superseded).
- `attention_decode` is per-stream by construction (57.3k cyc × 12
  layers = 0.69M/stream/step at T_cur=65, scalar-MUL-bound, tile 0) and
  becomes the dominant class at B≥8. v1 loops it (zero kernel work); the
  Phase-2 batched variant is the one piece of new device code in the plan.
- Stream independence is exact: batch-1 semantics per stream, weights shared,
  no cross-stream math anywhere. This gives a free, maximally strict
  correctness gate (below) with **no new golden tooling**.

## Proposed scope (defaults — confirm at kickoff)

1. **Lockstep batching only**: all B streams at the same position (same
   t_prev/t_cur every step). Continuous batching (ragged T_cur, streams
   joining/leaving) is a NON-GOAL for v1; nothing here forecloses it, but it
   pushes per-stream T_cur and masking into the attention kernel and a
   scheduler into the harness.
2. **B=16 is the design point** (fills the MT16 tile exactly). B is a runtime
   harness parameter 1..16; B>16 (M=32/64 builds) is out — attention dominates
   before the bigger tiles pay.
3. **Greedy decoding per stream** (argmax), matching the existing benches.
4. **Prefill stays per-stream sequential** through the existing best-arm chain
   (B × 43.76M one-time). Batched prefill is a non-goal.
5. **Real-mode CI shape**: identical-prompt independence gates (below) rather
   than new multi-prompt goldens from `tools/gpt2_model.py`. Distinct-prompt
   real traces are an optional Phase-3 extra, not a dependency.

## The structure

**Memory map (stream-major KV).** The pinned cache generalizes to B contiguous
copies of the existing per-layer/per-head layout:
`kv_base(s) = GPT2_KV_BASE + s * kv_stride` where `kv_stride` is the current
single-stream footprint (12 layers × 2 × 12 heads × 96 × 64 = **1,769,472 B**;
B=16 = **27.0 MiB** — fits the 512 MiB map with the ~124 MB weight residency).
*(Phase-0 correction: this passage originally read 2,654,208 B / ~42.5 MB — the
factor list was right but the product substituted T_MAX for head_dim, a 1.5×
overstatement. The header's `GPT2_KV_TOTAL_BYTES` has always been 1,769,472.
The § Risks item-3 per-step KV *read* figure is computed from T_cur, not this
footprint, and is unaffected.)*
Attention addressing = existing offsets + stream base; append = B rows/head/
layer. Activation staging: the existing [64][K] A-buffers hold rows 0..B−1
live (one per stream); rows B..63 stay zero (same discipline as today's rows
1..63 — the zeroing happens once at init and the row-targeted kernels never
touch pad rows).

**Per-step chain (`run_decode_step_batched`, lockstep).** Host embeds B fed
tokens (B wte/wpe row gathers) → per layer: B-row LN → qkv matmul (MT16,
UNCHANGED) → B-row requant → KV append ×B → attention (B launches v1 /
1 launch v2) → proj → B-row resid → ln2 → fc1+GELU → fc2 → resid → ln_f →
lm_head (MT16, UNCHANGED, all 16 rows now meaningful for B=16) → B host
argmaxes → feed back.

**Elementwise B-row variants.** `layernorm_full_t1` / `requant_epilog_*_t1` /
`resid_add16_t1` are row-count DEFINES builds (`LN_TOKENS` / `RA_ROWS` / the
requant row define); batched decode adds `=B` combos — the established
pattern (the synth t1 combos in `tests/gpt2_decode_cc/CMakeLists.txt` are
exactly this).

**Correctness gates (the independence property).** A batched run's stream s
must equal a batch-1 run of the same prompt bit-for-bit:
- **Real gate A (identical prompts)**: B=16 copies of the study prompt →
  every stream's per-step int32 logits row must equal the EXISTING
  `decode_logits_i32.bin` golden exactly, all steps.
- **Real gate B (spot independence)**: B=2, stream 0 = study prompt gated as
  above; stream 1 = a shifted variant gated stream-vs-solo (run it batch-1 in
  the same process, compare bit-exact).
- **Synth CI (always-run)**: B∈{2,4} at d_model 128, same machinery vs the
  C++ stage goldens per stream + cross-checked against B=1 runs.

## Phases

**Phase 0 — layout + audit (no behavior change).** Write
`gpt2_decode_layout.h` stream-major extension (kv_stride, kv_base(s), budget
constants) + the batched-buffer plan. Audit: (a) the three elementwise row
defines accept arbitrary row counts ≤64 at both real and synth widths (build
`=16` and `=4` combos, run their unit benches vs goldens); (b) DRAM budget
table (weights + B×KV + B-row staging within 512 MiB); (c) confirm
`attention_decode`'s SMEM peak is per-launch (stream-loop v1 adds none).
*Gate:* audit table in this doc; `=B` ELF combos build and pass unit gates.

### Phase 0 results (2026-07-26) — COMPLETE, all gates green

**Layout.** `gpt2_decode_layout.h` gains `GPT2_DECODE_MAX_STREAMS` (16),
`GPT2_KV_STREAM_STRIDE` (== the unchanged `GPT2_KV_TOTAL_BYTES`),
`GPT2_KV_BATCH_BYTES(b)` / `GPT2_KV_ALL_STREAMS_BYTES`, a static assert that
B=16 fits the map, and stream-aware helpers `gpt2_kv_stream_base(...)` (generic
geometry, for the synth bump base) / `gpt2_kv_base_of_stream(s)` /
`gpt2_kv_base_of_s(s,L)` / `gpt2_kv_vbase_of_s(s,L)`. The pre-existing
`gpt2_kv_base_of(L)` / `gpt2_kv_vbase_of(L)` / `gpt2_kv_offset(h,t)` are
re-expressed as the stream-0 wrappers with bit-identical semantics; all four
existing decode benches pass unchanged (`gpt2_decode_step_real`,
`gpt2_decode_gen_real` bit-exact).

**(a) KV footprint.** Per stream: block 12·96·64 = 73,728 B; layer stride
147,456 B; all 12 layers **1,769,472 B (1.6875 MiB)**. B=16 = **28,311,552 B
(27.0 MiB)**. Above `GPT2_KV_BASE` (0x18000000) the map has 128.0 MiB, so B=16
uses 21% and 101.0 MiB stays free (the region would hold 75 streams). Synth
(2 layers, 2 heads): 49,152 B/stream, 786,432 B at B=16 — trivial inside that
bench's ~62 MiB bump arena.

**(b) DRAM budget, 512 MiB map** (read from the layout headers, not estimated):

| Region | Base | Size | End |
|---|---|---|---|
| Legacy 64 MB map (.data + per-lane stacks) | 0 | 67,108,864 | 64.0 MiB |
| Artifact blob `gpt2_artifacts.bin` | 64.0 MiB | 164,355,840 | 220.74 MiB |
| Transposed weights (12 layers + lm_head) | 220.74 MiB | **123,568,128** | 338.59 MiB (`kWtEnd`) |
| Activation/decode staging | 338.59 MiB | **15,597,824** | 353.46 MiB (`kScratchEnd`) |
| — gap — | 353.46 MiB | 32,022,528 | 384.0 MiB |
| **KV cache, B=16** | 384.0 MiB | **28,311,552** | 411.0 MiB |
| Free | 411.0 MiB | **105,906,176** | 512.0 MiB |

Weights: 12 × 7,077,888 + 768·50304 = 123,568,128 B. Scratch high-water is
dominated by `kLmC` (64×50304×4 = 12,877,824). **No overlap risk**: the
30.54 MiB gap between `kScratchEnd` and `GPT2_KV_BASE` is guarded by the two
existing `static_assert(GPT2_KV_BASE >= kScratchEnd)`, and batching grows only
the KV region — upward, into reserved space, away from scratch.

**(c) Staging buffers at B rows — NO allocation change needed.** Every
`DecodeBufs` field is already backed by a **64-row** buffer in both real
(`gpt2_prefill_layout.h` regions at `kT = 64`) and synth (`alloc(T * …)`,
T = 64) mode; today only row 0 is live and rows 1..63 are zeroed once at init.
Rows 0..15 are therefore already addressable and already zero. Live extent at
B=16 is 3,895,552 B (3.72 MiB) of the 15,597,824 B already allocated — 25%,
zero new DRAM. Row addressing is uniform (`base + s * width * elem_bytes`; every
buffer is dense row-major with pitch == its natural width), so v1 attention
passes `b.qkv + s*QKV_N`, `b.ctx + s*C`, `gpt2_kv_{base,vbase}_of_s(s, L)`.
`attn_params` / `rq_params` stay single shared blocks — their contents are
per-*layer* constants, identical across streams under lockstep (the one place
continuous batching would break, hence the non-goal). Pad rows are a *cycle*
concern, not a correctness one: each matmul output row is independent, so
garbage in A rows B..15 pollutes only C rows B..15, which nobody reads.
`lmC` is the one buffer whose touched footprint grows materially (3.2 MB read
per step for 16 argmaxes vs 200 KB) — watch it in the Phase-3 DDR3 number.

**(d) attention_decode SMEM — per-launch, 7,168 B of 32,768 B (21.9%).**
Every SMEM address in the kernel is `*_OFF + warp * *_PER_WARP`, indexed by
warp id ALONE — no dependence on `t_cur`, stream, or head beyond the
compile-time `AD_N_HEAD`. The scratchpad is per-launch, so B sequential
launches each peak at the same 7,168 B (peak is `max`, not `sum`). Even the
Phase-2 batched variant adds none: the per-warp regions are already rewritten
per head-wave, fenced by the two all-warp barriers. **SMEM is not a constraint
anywhere in this plan.**

**Risk #1 (elementwise row-define limits) is DEAD.** 20 new DEFINES ELFs build
clean — `layernorm_full_b{2,4,8,16}`, `resid_add16_b{2,4,8,16}`,
`requant_epilog_{plain,gelu}_b{2,4,8,16}` at real width, and
`layernorm_full_synth_b{2,4}` / `resid_add16_synth_b{2,4}` at d_model 128.
The three unit benches' `--t1` flag generalized to **`--rows N`** (`--t1` kept
as an alias for `--rows 1`); 15 new CTest entries including one adversarial
`--rows 16 --num-warps=3` per kernel (6 uneven waves, last wave one live row +
two guarded-off warps). **Runtime divergence is 0 at every (rows, warps) combo
tested** — 1/2/4/8/16/64 rows × both widths × the w3 variant — and the B≥4
assembly is structurally identical to the 64-row default (no spill regression;
B=2 differs by +4..8 B of text where one spill lands past the 12-bit `tp`
immediate). Cycles scale as expected (LN 11.2k/13.4k/18.7k/35.2k at B=2/4/8/16
vs 135k at 64; resid 6.4k/7.7k/11.9k/22.2k vs 84.6k). Full suite 162/162.

**Clarification for Phase 1:** requant's column count `n` is a RUNTIME kernel
arg, so the real-width `RQ_ROWS=B` ELFs serve the synth width too — there are
no `requant_epilog_*_synth_b*` targets and the harness must not look for them.

**Phase 1 — batched lockstep harness (the bulk; host code only).**
`run_decode_step_batched` in a shared header beside `gpt2_decode_step.h`
(B=1 must reduce to the existing path — keep `run_decode_step` delegating or
gated-identical); B-row elementwise launches; v1 attention = B launches with
per-stream kv_base; per-stream argmax + feedback loop; sequential prefills
filling per-stream caches via the existing harvest hook. New bench
`gpt2_decode_batch_cc_bench`: synth CI (B=2/4, always-run, registered in
`run_workload_benchmarks.sh`) + real gates A and B (SKIP 77 without
weights/goldens). *Gate:* all independence gates bit-exact; perf snapshot
(cycles/step, cycles/token, class split) recorded here. *Expectation to check:*
step ≈ 8.48M + B×0.69M + elementwise(B) ≈ 21–22M at B=16 (~1.35M/token).

### Phase 1 results (2026-07-26) — COMPLETE, all gates bit-exact

**What shipped.** Phase 1A put the lockstep step routine in
`tests/gpt2_decode_cc/gpt2_decode_batch.h` (`run_decode_step_batched`) with
`gpt2_decode_step.h` reduced to its B=1 adapter — proven by the B=1 measurement
below being *cycle-identical* (10,107,715) to `gpt2_decode_step_cc_bench`.
Phase 1B added the bench `tests/gpt2_decode_cc/gpt2_decode_batch_cc_bench.cpp`
(`--batch B`, `--steps N`, `--prefill-each`, `--json`), registered the synth arm
in `tests/run_workload_benchmarks.sh`, and factored the real-weight prefill that
all three decode benches share into `tests/gpt2_decode_cc/gpt2_decode_prefill.h`
(weight prep / embedding / 12 blocks with K/V harvest into a caller-supplied
stream base / ln_f + narrow-M lm_head). ZERO new kernels, zero hardware change.

**Gates — all bit-exact.**

| Gate | Configuration | Result |
|---|---|---|
| Real A (identical prompts) | `--real --batch 16 --steps 2` | all 16 streams x 2 steps bit-exact vs `decode_logits_i32.bin` over the full 50,257-column true vocab; every argmax == `decode_tokens_i32.bin`. Wall clock 2m18s |
| Real B (spot independence) | `--real --batch 2 --steps 2` | stream 1 (study prompt rotated by 32) bit-exact vs its batch-1 solo re-run from an independent post-prefill KV copy; positive control confirms streams 0 and 1 DIFFER (argmax 262 vs 2479); stream 0 gated against the golden as in A. Wall clock 3m10s |
| Synth CI (always-run) | B in {1,2,4}, distinct prompts | every stream's prefill + per-step logits row and id bit-exact vs the `gpt2_stage_goldens.h` C++ golden AND vs its own batch-1 re-run; positive control confirms the streams differ |
| Pad-row (Risk #2) | every B < 16 | rows B..63 of `post_ln`/`ctx`/`gelu`/`ln_f` are 0 nonzero bytes after the last step, real and synth |
| Memoization | `--real --batch 4 --steps 1 --prefill-each` | 4 genuine prefills of the same prompt produce BYTE-IDENTICAL KV snapshots (0 differing), and the resulting decode step is cycle-identical to the memoized B=4 run (12,546,720 both ways). Run at B=4, not B=2, because B=2 is reserved for gate B's distinct prompts. 4m40s vs 1m25s memoized |

**Perf snapshot (fixed backend, 8 warps, `--steps 1`, T_cur = 65).** Cycles.

| B | step cycles | cycles/token | aggregate tok/s | matmul | attention | epilog | LN | resid |
|---|---|---|---|---|---|---|---|---|
| 1 | 10,107,715 | 10,107,715 | 14.8 | 8,465,604 | 686,929 | 594,040 | 236,919 | 124,223 |
| 2 | 10,949,058 | 5,474,529 | 27.4 | 8,465,604 | 1,377,726 | 662,004 | 286,794 | 156,930 |
| 4 | 12,546,720 | 3,136,680 | 47.8 | 8,465,604 | 2,767,154 | 776,384 | 338,976 | 198,602 |
| 8 | 16,022,777 | 2,002,847 | 74.9 | 8,465,604 | 5,529,947 | 1,256,611 | 472,587 | 298,028 |
| 16 | 23,427,535 | 1,464,221 | **102.4** | 8,465,604 | 11,071,757 | 2,440,327 | 892,356 | 557,491 |

**Against the expectations, honestly.**

- **matmul 8.48M/step invariant in B: CONFIRMED, exactly.** 8,465,604 cycles at
  every B from 1 to 16 — the same five launches, bit-for-bit the same schedule.
  This is the whole lever and it holds.
- **attention ~0.69M per stream per step: CONFIRMED.** 686,929 / 688,863 /
  691,789 / 691,243 / 691,985 per stream at B = 1/2/4/8/16. It is the dominant
  class from B=8 on (47.3% at B=16), exactly as the plan predicted — Phase 2's
  batched attention kernel is the indicated next step.
- **Step ~21–22M at B=16: MISSED by ~7% — measured 23.43M.** The gap is
  entirely the elementwise classes: the plan estimated ~1.5–2M at B=16, the
  measurement is **3.89M** (epilog 2.44M + LN 0.89M + resid 0.56M). Elementwise
  grows ~4.1x from B=1 to B=16 (0.96M -> 3.89M) — sublinear in B, but not
  nearly as flat as the estimate assumed.
- **~110 aggregate tok/s at B=16: MISSED — measured 102.4 tok/s** (1.464M
  cycles/token), a **6.9x** speedup over the 14.8 tok/s batch-1 baseline rather
  than the projected ~7.5x. Per-stream step latency grows 2.32x (10.11M ->
  23.43M), close to the projected ~2.1x.
- Phase 1A's scratch B=2 probe (10.95M) reproduces exactly (10,949,058 at
  `--steps 1`; 10,954,846 averaged over two steps as T_cur grows).

**Prefill memoization (and why it is not a correctness shortcut).** Prefill is
per-stream and sequential, so gate A at B=16 would cost 16 x 43.76M cycles.
A given token sequence is instead prefilled ONCE and later identical-prompt
streams get that stream's KV region replicated by a host byte copy plus the
prefill argmax. That pair is the ENTIRE carry from prefill into the step loop
(the step's first act is to overwrite the residual rows from the fed-token
embedding), the gates are all on the DECODE steps, gate B still runs two genuine
independent prefills, and `--prefill-each` both disables the memoization and
cross-checks that same-prompt caches come out byte-identical. Gate A's wall
clock with memoization is 2m18s; without it, ~17 minutes.

**CTest.** Five new entries — `gpt2_decode_batch_synth` (B=2),
`gpt2_decode_batch_synth_b4` (B=4), `gpt2_decode_batch_synth_w2` (the
adversarial 2-warp variant: d_model 128 tiles the matmul warp grid at {1,2,4,8}
but NOT 3, and 2 warps also drops the decode matmuls off the MM_MT16 4-warp path
onto the classic M=64 build), plus `gpt2_decode_batch_real_a` / `_real_b`
(SKIP 77, TIMEOUT 3600, both at `--steps 2` per Risk #5). Full suite
**167/167 pass** (162 before + 5), including every pre-existing real prefill/
decode gate after the `gpt2_decode_prefill.h` extraction; real_a 151s, real_b
197s, whole suite 5m37s at `-j3`.

**Standing observations for Phase 2/3.**

1. Attention is now the top class (47.3% at B=16) and is pure per-stream launch
   serialization — the Phase-2 batched `attention_decode` is the indicated work,
   and its ceiling is large (11.07M of a 23.43M step).
2. The elementwise overshoot above is the second item: 3.89M/step at B=16, of
   which the epilog (requant) class is 2.44M. Worth a look before assuming
   Phase 2 alone reaches ~150 tok/s.
3. The B=2 solo re-run costs 10,107,697 cycles vs the B=1 batched step's
   10,107,715 — an 18-cycle delta from the solo run addressing a different KV
   stream slot (different L1 set mapping), not from any batching effect.

**Phase 2 — batched attention kernel (the one new device-code piece;
conditional on the Phase-1 profile, which is expected to show attention
~50%).** `attention_decode` variant: one launch = one layer × all heads × all
B streams (outer stream loop, warp-uniform stream indices from a launch arg,
kv_base = base + s×stride; per-row math byte-identical). A/B vs the looped
form — outputs must be bit-exact by construction; adopt only on measured win.
*Gate:* bit-exact vs v1 on all gates; measured delta recorded (target: the
B×launch serialization and per-launch staging amortized; attention class
meaningfully down at B=16).

### Phase 2 results (2026-07-26) — COMPLETE, bit-exact, adopted at B ≥ 2

**Design override: FLATTEN, not nest.** The phase text above sketched an "outer
stream loop". It was built as a **flattened work space** instead, and the
difference is the point. The unit of work is the pair `(head, stream)`; there are
`n_head * n_stream` of them and warp `w` in wave `v` owns
`unit = v*num_warps + w`, decomposed `stream = unit / AD_N_HEAD`,
`head = unit - stream*AD_N_HEAD`. A nested outer loop would have preserved the
existing tail-wave waste once per stream — 12 heads over 8 warps is 2 waves at
75% occupancy, so B=16 would run 32 waves, 16 of them half idle. Flattened, the
same work is **24 fully packed waves**. The packing win rides on top of the
launch-serialization win; both are in the measurement below and neither alone
explains it.

**What shipped.** `kernel_cc/examples/attention_decode_kernel.c` gains an
`#if defined(AD_BATCHED)` `kernel_main`; the three `GPU_NOINLINE` phase helpers
and every line of per-`(head, stream)` math are shared, unmodified source, and
the stream bias is applied to the four base addresses at the call site
(`k_base + stream*kv_stride`, `v_base + stream*kv_stride`,
`qkv_base + stream*qkv_stride`, `ctx_out + stream*ctx_stride`). The single-stream
build's `.text` and section layout are IDENTICAL to the pre-Phase-2 build
(objdump-verified; the raw ELF hash is not a valid check — gcc embeds a random
temp-object name in `.strtab`), so the shipped B=1 decode path is untouched:
`gpt2_decode_step_real` / `gpt2_decode_gen_real` still pass, and the B=1 looped
step still measures **10,107,715** cycles exactly.

The batched fields are **params-block words [4..7]** (`n_stream`, `kv_stride`,
`qkv_stride`, `ctx_stride`) — no new kernel args, and `n_stream` is a RUNTIME
word, so ONE batched ELF per head count serves every B (two built:
`attention_decode_batch_cc_kernel` at `AD_N_HEAD=12`,
`attention_decode_batch_synth_cc_kernel` at 2). Host side,
`gpt2_decode_batch.h`'s `BatchElfs` carries both ELFs plus an explicit
`batched_attn` toggle (the `matmul_elfs()` arm pattern), and the bench exposes
`--looped-attention` / `--batched-attention`.

**Risk #4 (divergence-pass taint) — checked, small, explained.** The whole
12-head kernel goes **12 → 14 SETRPC/JOIN spans**. The three phase helpers are
UNCHANGED at 12 (their `active` guard arrives as a plain argument register and
still prunes); the 2 new spans are both in `kernel_main`, on the wave loop's
zero-trip guard and back-edge. Cause: `n_stream` arrives as a params-block
**load**, and the pass treats every load as a lane-varying taint source
regardless of how uniform its address looks, so the loop bound is tainted even
though it is genuinely warp-uniform. **Runtime divergence is 0 at every measured
point** — `attention_decode_cc_bench` sweeps T_cur ∈ {1,33,65,96} × head counts
{12,2} × warps {8,3} (plus a `--num-warps=5` CTest) × n_stream {1,2,3}, 64 points,
all BIT-EXACT, `divergent_branches` 0 everywhere. Codegen note worth recording:
despite the compile-time divisor, gcc does **not** strength-reduce
`unit / AD_N_HEAD` — it emits a `divu`/`remu` pair, once per wave on the
warp-uniform path. Negligible, but assumed otherwise until the `.div.s` was read.

**Diagnostic first: is `attention_decode` latency-bound or throughput-bound?**
One v1 launch, real 12-head config, T_cur = 65, 8 warps (fixed backend):

| cycles | issued | IPC | mul_busy | sfu_busy | twait | tensor tile |
|---|---|---|---|---|---|---|
| 57,300 | 46,779 | **0.82** | 35,249 (61.5%) | 1,008 (1.8%) | 0 | 0 |

**Throughput-bound, not latency-bound.** Against a 1.0 issue ceiling the launch
already issues 0.82, with the 4-lane scalar multiply unit occupied 62% of the
launch and *zero* time parked on a completion gate. There are only ~18% idle
issue slots for batching to fill. This predicts the result before it was measured:
the win must come from **wave packing and per-launch overhead**, not from filling
stalls, and it must be a *modest fraction* of the class.

**A/B, real weights, fixed backend, 8 warps, `--steps 1`, T_cur = 65.** Cycles.
Every run is gated: all streams' int32 logits rows bit-exact vs
`decode_logits_i32.bin` over the full 50,257 true-vocab columns and every argmax
vs `decode_tokens_i32.bin` — `id_fail=0 logit_fail=0` on all ten runs.

| B | arm | step | attention | Δ attn | Δ step | cycles/token | agg tok/s |
|---|---|---|---|---|---|---|---|
| 1 | looped | 10,107,715 | 686,929 | — | — | 10,107,715 | 14.84 |
| 1 | batched | 10,116,012 | 695,226 | **+1.21%** | +0.08% | 10,116,012 | 14.83 |
| 2 | looped | 10,949,058 | 1,377,726 | — | — | 5,474,529 | 27.40 |
| 2 | batched | 10,808,404 | 1,237,072 | **−10.21%** | −1.28% | 5,404,202 | 27.76 |
| 4 | looped | 12,546,720 | 2,767,154 | — | — | 3,136,680 | 47.82 |
| 4 | batched | 12,241,574 | 2,462,008 | **−11.03%** | −2.43% | 3,060,394 | 49.01 |
| 8 | looped | 16,022,777 | 5,529,947 | — | — | 2,002,847 | 74.89 |
| 8 | batched | 15,391,902 | 4,899,072 | **−11.41%** | −3.94% | 1,923,988 | 77.96 |
| 16 | looped | 23,427,535 | 11,071,757 | — | — | 1,464,221 | 102.44 |
| 16 | batched | **22,118,426** | **9,762,648** | **−11.82%** | **−5.59%** | **1,382,402** | **108.51** |

matmul stays 8,465,604 at every B and on both arms; epilog / LN / resid are
byte-for-byte identical between arms (the change touches nothing else). The
looped column reproduces Phase 1 exactly at every B.

**Reading the number honestly.** The attention class drops a consistent
**~11–12%** from B=2 on, and the whole step **5.6%** at B=16 — **102.4 → 108.5
aggregate tok/s**. That is a real win and it is *much smaller* than the wave
arithmetic suggests. Per `(head, stream)` unit at B=16: 57,665 → 50,847 cycles.
Naively, the looped arm runs 32 waves for 192 units and the batched arm 24, so
if a wave's cost were occupancy-independent the ratio would be 0.75; measured
0.882. The gap IS the diagnostic: a wave's cost is not occupancy-independent on a
throughput-bound launch. A half-filled tail wave (4 of 8 warps) finishes faster
per warp than a full one, because the 4-lane MUL, the LSU and the SFU are
contended — so consolidating tail waves recovers the *fixed* per-wave cost
(barriers, wave prologue, the phase-helper call sequence) but not the work
itself. Add the removal of 15 of 16 launch prologues per layer (issued
instructions fall ~4–5% per merged pair, measured standalone at n_stream 2 and 3)
and ~11–12% is the whole available prize. **The plan's ~150 tok/s hope was not
reachable through this lever**, and the diagnostic says why in one line: at 0.82
IPC there was never 50% of idle attention time to reclaim.

At B=1 the batched arm is **1.21% slower** on the attention class (the extra
params loads, the divu/remu, the 2 instrumented spans) with nothing to amortize —
exactly as expected, and the reason the adopted default is shape-aware.

**Adopt: YES, at B ≥ 2.** `use_batched_attention()` in the bench selects batched
for B ≥ 2 and looped at B = 1, mirroring the shape-aware `wspec_matmul` default
in `gpt2_prefill_chain.h`. `--looped-attention` / `--batched-attention` force
either arm. `gpt2_decode_step.h` (the B = 1 single-stream adapter) is pinned to
the looped arm permanently, so `gpt2_decode_step_real` / `gpt2_decode_gen_real`
stay cycle-identical.

**Gates.** All Phase-1 gates re-pass on the batched arm, plus a new cross-arm
oracle: the synth bench now re-runs the whole batch on the OTHER arm from
restored post-prefill caches and requires bit-identical traces, and the
stream-vs-solo re-runs (synth gate (ii), real gate B) were switched to the
LOOPED arm so they double as arm-vs-arm comparisons.

| Gate | Configuration | Result |
|---|---|---|
| Real A | `--real --batch 16 --steps 2` (CTest, batched default) | all 16 streams × 2 steps bit-exact vs `decode_logits_i32.bin` / `decode_tokens_i32.bin`; 139 s |
| Real A, both arms | `--real --batch B --steps 1`, B ∈ {1,2,4,8,16} × {looped, batched} | 10/10 `id_fail=0 logit_fail=0` |
| Real B | `--real --batch 2 --steps 2` (CTest) | batched stream 1 bit-exact vs its LOOPED batch-1 solo re-run; positive control confirms streams 0/1 differ; 198 s |
| Synth CI | B ∈ {1,2,4}, distinct prompts, ± `--looped-attention` | golden + stream-vs-solo + cross-arm all 0 differing; pad-row 0 |
| Unit, batched kernel | `attention_decode_cc_bench`, 64 points | every `(stream, head)` ctx row element-exact vs `attention_decode_row_reference`; divergence 0 |

**CTest.** Three new entries — `attention_decode_cc_bench_w5` (5 warps divides
none of the batched work spaces 12/24/36/2/4/6, so every point runs a partial
tail wave), `gpt2_decode_batch_synth_b1` (exercises the B = 1 looped default AND
the cross-arm gate at a 2-unit-over-8-warp wave), and
`gpt2_decode_batch_synth_looped` (keeps the v1 arm as a first-class CI citizen).
Full suite **170/170 pass** (167 before Phase 2 + 3, one pre-existing SKIP),
including every real prefill/decode/block gate; 260 s at `-j3`. Workload suite
24/24 pass. Note for `bench_compare` users: the `gpt2_decode_batch_cc` workload
entry's `cycles` metric moves 2.84M → 3.17M because the synth bench now also runs
the whole batch through the OTHER attention arm as a cross-arm gate — a gate
addition, not a regression; the reported step cycles fall (378,623 looped →
334,230 batched at synth B=2, −11.7%).

**Standing observations for Phase 3.**

1. Attention is still the top class at B=16 (9.76M of a 22.12M step, 44.1%) and
   is now genuinely *work*, not serialization: 0.82 IPC, 62% scalar-MUL
   occupancy, zero twait. Cutting it further means cutting scalar MACs — packed
   SIMD, or a tensor-core formulation of the q·K and P·V dots at the awkward
   1×64 · 64×T_cur shape. **Both are hardware/ISA items and out of scope here**
   (plan § Non-goals); recorded as a pause point, not implemented.
2. The elementwise overshoot from Phase 1 is untouched and is now the clear
   second item: 3.89M/step at B=16 (17.6%), of which epilog (requant) is 2.44M.
3. The `divu`/`remu` non-strength-reduction and the load-taint span cost are both
   generic kernel_cc findings, written up as "Flatten nested work spaces into ONE
   wave loop" in `resources/kernel_cc_programming_model.md` § Performance
   guidance 5.

**Phase 3 — closeout.** Batched N-token generation mode in the bench (the
Phase-4-style deliverable: B streams × N tokens, gates A/B over the full
trace); DDR3 measurement (expect the weight wall amortized: per-token memory
share ~0.9M cycles); docs walked (CLAUDE.md/README decode passages, this
plan's result sections, heron pause-point cross-reference); consolidation
review; UNTESTED entries for anything not covered by the standing gates.

## Measured expectations (report, don't promise)

From the 2026-07-26 measurements: matmul 8.48M/step invariant; attention
0.69M/stream/step at T_cur=65 (grows ~linearly toward T=96); elementwise
~1.5–2M/step at B=16 (B-row builds; today 0.9M at 1 row). **v1 at B=16 ≈
21–22M cycles/step ≈ 1.35M/token ≈ ~110 tok/s aggregate fixed** (~7.5× the
14.8 tok/s baseline), step latency ~2.1× a batch-1 step. DDR3: weight
traffic unchanged per step → ~0.9M cycles/token amortized; expect the step
to land near max(compute, ~13.8M memory floor) ≈ ~22–24M → ~100+ tok/s
aggregate. Phase 2 target: attention class down enough to approach
~150 tok/s; beyond that the levers are the packed-SIMD ISA item (audit
memory: attacks the softmax/LN scalar streams) — out of scope here.

## Risks

1. **Elementwise row-define limits**: a `=16` combo may hit register/SMEM
   assumptions sized for 1 or 64 rows. Phase 0 builds and unit-gates them
   first; fallback is per-row looped launches (host cost only).
2. **Pad-row discipline**: with B<16 live rows, rows B..15 of A-staging must
   stay zero across steps (the t1 argument generalizes: B-row kernels touch
   only rows 0..B−1). Stated invariant + a synth gate at B<tile.
3. **KV read growth**: B streams read B× cached K/V (~19 MB/step at B=16 vs
   124 MB weights) — small, but on DDR3 it adds to the floor; the Phase-3
   DDR3 measurement is the check, not a projection.
4. **Divergence-pass taint in the batched attention kernel**: the stream loop
   must keep stream indices warp-uniform (launch-arg + CSR idiom, the
   attention_head noinline-helper pattern) or SETRPC/JOIN spans blow up.
   Phase 2 checks the .div.s like every kernel effort.
5. **Bench wall-time**: real gate A is B=16 streams × N steps of simulation.
   Keep CTest at N=2 steps (the standing-regression bound); full traces by
   hand for the perf record, as with `gpt2_decode_gen_real --steps 4`.

## Non-goals

- **Continuous/ragged batching** (per-stream T_cur, admission): v1 is
  lockstep; recorded as the natural v2 if serving-shaped work ever matters.
- **Batched prefill** (prompt phase stays sequential per stream).
- **Any hardware change**: no row-masked TMMA (superseded), no wider MUL, no
  memory-system work. If a Phase-1/2 measurement contradicts the expectations
  above, that is a pause point to record, not a license to add hardware.
- **Sampling beyond greedy; B>16; cross-stream anything.**

## Documentation & process

Standard trigger-table walk per phase commit (README/CLAUDE.md decode
passages, this plan's result sections; `perf_sim_arch.md` only if sim/runner
files change — none expected). New bench registered in
`run_workload_benchmarks.sh` (synth). The refactor-workflow checklist does
NOT apply (new behavior); this is a feature effort — single-agent by default,
with the multi-agent workflow available if the user invokes it.
