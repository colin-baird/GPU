# GPT-2 Autoregressive Decode + KV Cache (`quietly-caching-heron`)

**Status: COMPLETE (2026-07-24) — all phases done; the simulator does end-to-end
inference.** Promoted from sketch 2026-07-23 on user go-ahead ("follow up the prefill
kernel with a decode kernel so we can do inference end to end"). Follow-on to
`precious-tumbling-melody` (full 12-layer prefill, complete: last-token logits
bit-exact, argmax ' the').

## Scope (user decisions, 2026-07-23)

- **Deliverable:** end-to-end inference on the simulator — prefill the fixed 64-token
  study prompt (existing `gpt2_prefill_cc` chain), then **greedy-decode N=32 tokens**
  one at a time with a KV cache (T_max = 96), each step's argmax fed back as the next
  input. Exit: the generated token-id sequence matches the Phase-0 tool's fixed-point
  free-running greedy trace **exactly**, with per-step logits bit-exact at gated steps.
- **Batch 1, greedy only.** Sampling (temperature/top-p), batch decode, prompts ≠ the
  study prompt, and KV quantization below int8 are out of scope.
- **Perf expectation set by the user:** this architecture is a poor fit for batch-1
  decode (spec §9.1 "GEMV is inefficient by design", ≤1/16 A-tile utilization) and
  **bad first-run performance is explicitly accepted**. The GEMV-utilization hardware
  pause point is therefore **PRE-WAIVED for v1**: measure and record the utilization
  data (it feeds the future hardware-lever discussion — narrow-N tile mode vs batching
  decode streams), but do NOT pause the effort on it.

## Key correctness argument (why goldens come from full re-forwards)

In the V3 integer math, KV-cached incremental decode and a full forward at the grown
length are **exactly equal on the last row**: matmul rows are independent, softmax row
t depends only on score row t, LN/residual/requant are per-token, and all scales are
static (position-independent). So the Phase-0 golden generator just re-runs
`fixed_forward` at each grown length and takes the last row — and the simulator's
KV-cached implementation matching those goldens bit-exactly IS the verification of
that equivalence (the sim is the incremental implementation).

## Phases

### Phase 0 — Decode golden trace + quantization health (offline; `tools/gpt2_model.py decode`)

New `decode` subcommand (numpy-only, same discipline as the existing tool):
1. **Float free-running greedy trace** (float forward at growing T, argmax over the
   true 50257 vocab, append, repeat) — the reference text.
2. **Fixed-point free-running greedy trace** (existing `fixed_forward`, V3 manifest
   from the existing artifacts — no recipe changes, no blob regeneration) — THE golden
   the simulator must reproduce exactly.
3. **Teacher-forced stepwise agreement**: fixed argmax vs float argmax on the float
   trace's context at every step (free-running traces diverge after the first
   mismatch; this is the honest per-step accuracy number). Report; no hard bar
   (Phase-0 prefill bar was 89.1% all-position top-1 — expect similar).
4. **Quantization health at positions ≥ 64**: the V3 recipe is static/position-
   independent and `wpe_q` already covers all 1024 positions in the blob; the run
   itself exercises the `chk*` range guards at T up to 96 (hard gate: no violations).
   Record the int16 residual rail fraction at the sink token at grown T (12% at T=64).
5. **Emit decode artifacts** (deterministic, sha-indexed, under
   `models/gpt2/artifacts/decode/`, gitignored like the rest): the fixed trace ids,
   per-step last-row int32 logits [N][50257], and **step-0 (T=65) per-stage 1-row
   goldens** (last row of each blk stage for all 12 layers + ln_f + logits row) for
   Phase-3 stage gating.

**Exit:** regression green (T=64 logits still bit-exact, `verify-artifacts` +
`gpt2_model_selftest` pass), decode emission deterministic, traces + agreement
reported, generated text decoded for the report.

**Phase 0 COMPLETE (2026-07-23).** `tools/gpt2_model.py decode` (additive-only diff;
manifest loaded straight from the committed blob — no recalibration; pure
trace/agreement helpers selftest-covered weights-free). Emission
(`decode --steps 32 --emit` → `models/gpt2/artifacts/decode/`, 114 files, gitignored)
verified deterministic across three independent runs (agent ×2 + orchestrator ×1,
byte-identical): `decode_tokens_i32.bin` (96 ids), `decode_logits_i32.bin`
(int32 [32][50257] fixed free-running last rows; row 0 == `study_logits_i32.bin`
bit-exact), step-0 (T=65, context = prompt + fed-back 262) last-row goldens for ALL
stages incl. `h0_resid` (the fed-back token's embedding row — the Phase-3 launch-0
gate) + ln_f + logits, `decode_index.json` (sha/shape/dtype per file).
**THE golden trace (fixed free-run, greedy):** `262 614 286 262 614 286 …` →
`' the year of the year of …'` (degenerate greedy loop — expected for GPT-2 greedy;
the float free-run loops too: `' the soul, it was the spring of the soul, …'`).
First free-running divergence at step 1 (both start 262 `' the'`); **teacher-forced
stepwise agreement 28/32 = 87.5%** (consistent with the 89.1% prefill bar).
Quantization health at grown T: chk\* guards held at every T ∈ [64, 96]; aggregate
int16 residual rail 11.96% @ T=96 (vs 11.99% @ T=64 — flat); sink-token row rail
31.6% (recorded watch-item, unchanged behavior). Existing artifacts untouched
(`gpt2_artifacts.bin` sha unchanged, `verify-artifacts` PASS).

### Phase 1 — KV-cache map + host decode-loop harness (no new kernels)

- KV-cache region in the 512 MiB map's scratch (per layer K and V, int8; at T_max=96
  this is tiny — ~1.7 MB total; layout finalized by the Phase-2 attention design,
  default K row-major `[head][t][64]` and V likewise so a row-reading kernel appends
  by writing one row).
- Cache init from prefill: the prefill chain's per-layer qkv stage output already
  contains K and V for all 64 prompt positions — host copies them into the cache
  layout once after each layer's qkv launch (or after the whole prefill; decide by
  what keeps the prefill bench untouched).
- Host decode-loop skeleton in a new `tests/gpt2_decode_cc/` bench: per-step launch
  chain (mirroring `run_block` at M=1 shapes), host-side argmax over the true vocab,
  feedback, N-step loop. Smoke with stubbed stages.

**Exit:** cache-init from a real prefill matches the qkv goldens' K/V columns; loop
skeleton runs N steps under CTest (synthetic).

**Phase 1 COMPLETE (2026-07-23).** `tests/gpt2_decode_cc/` (gpt2_decode_layout.h +
gpt2_decode_cc_bench + CMake): pinned KV cache at `GPT2_KV_BASE 0x18000000` (384 MiB;
prefill scratch high-water is ~353 MiB, no-overlap static-asserted), per layer K then
V, int8 head-major `[12][96][64]` (append = one 64-B row per head), 1.73 MB total,
dual-language index helpers. The prefill chain infra was factored, behavior-preserving,
into `tests/gpt2_prefill_cc/gpt2_prefill_chain.h` (do_launch/run_block + an optional
post-qkv hook — the K/V harvest point) and `gpt2_prefill_synth.h` (single-source synth
fixture generators), consumed by both benches (prefill bench −357 lines, all its gates
still green/bit-exact). CTest: `gpt2_decode_kvinit_real` (SKIP 77; harvests K/V from
all 12 layers' qkv stages and verifies **every cached byte — 12 layers × 12 heads ×
64 rows × 64 B of K and of V — bit-exact vs the blkL_qkv goldens**, ~48.1M chain
cycles since lm_head is skipped), `gpt2_decode_kvinit_synth` (+`_w2`) (kvinit vs the
C++ stage golden + a stubbed 32-step decode-loop skeleton verifying cache append
offsets, cell contents, and argmax-feedback bookkeeping). Regression 100/100.
Phase-2 notes recorded: the shared `kQkv` scratch buffer is overwritten every layer,
so the harvest hook must fire inside `run_block` (it does); qkv row layout is
`[Q(768)|K(768)|V(768)]` with head h's K at cols 768+64h.

### Phase 2 — Decode-shaped kernels

- **Single-token elementwise variants** of `layernorm_full` / `resid_add16` /
  `requant_epilog`: same sources, `add_gpu_kernel(DEFINES ...)` overriding the
  row-count macros to 1 (add `#ifndef` guards where missing, per the Phase-4
  synthetic-variant precedent). One warp does the row; the wave/barrier structure
  stays uniform by construction.
- **Variable-T single-row attention** (new kernel): per head, scores = q·Kᵀ over
  T_cur cached keys (a 64-length dot per key — scalar-path per-lane MACs; the tensor
  core earns nothing at 1×64·64×T_cur), then a 1-row variable-length softmax (2b
  idioms: runtime max + sum trees with uniform-guarded tail lanes, branchless mask —
  no causal mask needed, every cached position is valid), then ctx = P·V over T_cur
  rows, RECIP_NORM + requant epilog. T_cur is a runtime arg.
- **Projection path decision** (qkv / proj / fc1 / fc2 / lm_head at M=1): candidates
  (a) reuse `matmul_shared` with M padded to 64 (zero new code; ~64× wasted rows;
  ~40M+ sim cycles/step — wall-clock hostile), (b) a gemv-shaped single-A-tile path
  (M=16 pad, 4× less waste), (c) scalar-path SIMT gemv (no tensor core; N·K MACs
  spread over warps — at 1×768·768×2304 that's ~1.8M MACs, plausibly competitive
  with the padded tensor path at these shapes). Prototype the cheapest two, measure,
  pick by measured cycles/step and sim wall-clock; **record the utilization numbers
  for the pre-waived pause point**.

**Exit:** each new/variant kernel bit-exact vs a C++ golden (`gpt2_stage_goldens.h`
extended where needed) in a weights-free synthetic CI bench, runtime divergence 0,
compilation healthy.

**Phase 2 COMPLETE (2026-07-24).** Two parallel work packages, both bit-exact, full
regression 107/107:
- **Single-token variants:** `layernorm_full_t1` / `resid_add16_t1` /
  `requant_epilog_{plain,gelu}_t1` ELFs via `add_gpu_kernel(DEFINES ...)` overriding
  the now-`#ifndef`-guarded row-count macros to 1 (zero kernel-source changes; LN's
  barrier structure verified uniform at 1 row). Always-run `--t1` CTest coverage in
  the three existing bench dirs.
- **PROJECTION-PATH DECISION: reuse `matmul_shared` UNCHANGED, M padded to 64**
  (row 0 real, rows 1–63 garbage, only C row 0 consumed). The scalar-SIMT prototype
  `gemv_scalar_kernel.c` (39 instr, divergence 0, coalesced column ownership) LOST
  on all five decode shapes — measured (8 warps, fixed backend, cycles):
  qkv 489k vs 718k, proj 165k vs 240k, fc1 652k vs 961k, fc2 616k vs 957k,
  lm_head 10.54M vs 15.67M (matmul-M64 vs gemv_scalar; ratio ~0.64–0.69). Root
  cause: one MUL per MAC saturates the narrow 4-lane multiply unit (~70% mul-busy,
  cache hit ~76%, mem idle ~3%) — the scalar path is compute-bound on MUL, not
  memory-bound. Kernel + `--measure` mode kept in `tests/gpt2_decode_cc/` as the
  standing measurement baseline. **Pre-waived pause-point record:** decode's tensor
  path wastes 63/64 A-tile rows by construction; future hardware levers if decode
  perf is ever wanted = narrow-M tile mode, batching decode streams, or a wider
  multiply unit (which would also flip the scalar-path verdict).
- **`attention_decode_kernel.c`** (+ `tests/attention_decode_cc/`): one launch = one
  layer's all-head decode attention; scalar q·K dots over T_cur cached keys (pinned
  KV layout), 2b softmax chain with `t < T_cur` validity as branchless data (no
  causal mask on the last row), P·V with coalesced V loads, RECIP_NORM + per-column
  requant. Runtime `T_cur`; heads sweep warps in uniform waves, 2 barriers/wave;
  598 instr, 0 spills, divergence 0; SMEM 7,168 B @ 8 warps. Bit-exact vs the new
  append-only `gpt2_golden::attention_decode_row_reference` (last-row slice of
  `_attention_fixed`) across T_cur {1,33,65,96} × {12,2} heads × warp counts
  {8,3,2}. **Phase-3 budget number: 65,083 cycles/layer** (T_cur=96, 12 heads,
  8 warps) — attention is ~3% of a decode step; the padded matmuls (~23M/step +
  lm_head 10.5M) will dominate, consistent with the pre-waived pause point.

### Phase 3 — One decode step end-to-end (T 64→65, real weights)

Chain step 0 as fine-grained host launches (ln1 → qkv → append K/V → attention ×12 →
proj → resid1 → ln2 → fc1+GELU → fc2 → resid2, ×12 layers → ln_f → lm_head), every
stage gated element-exact vs the Phase-0 step-0 goldens; argmax must equal the fixed
trace's first generated token.

**Exit:** step-0 bit-exact per stage; first cycles/decode-token measurement.

**Phase 3 COMPLETE (2026-07-24).** `tests/gpt2_decode_cc/gpt2_decode_step.h`
(`run_decode_step` — a pure function of (fed_token, t_prev, t_cur) over the fixed
buffer/weight/cache set, returning the argmax id; designed for the Phase-4 loop) +
`gpt2_decode_step_cc_bench` (CTest `gpt2_decode_step_real`, SKIP 77 without weights
or the decode goldens). Runs prefill WITH lm_head + K/V harvest, cross-checks the
prefill argmax == `decode_tokens[64]` (262), then chains ONE decode step at M=1
shapes: embedding (`resid_add16_t1`) → 12×[ln1_t1 → qkv `matmul_shared` M-padded-64
→ requant_t1 → host K/V append at t=64 → `attention_decode` (T_cur=65) → proj+
requant_t1 → resid_t1 → ln2_t1 → fc1+GELU_t1 → fc2+requant_t1 → resid_t1] → ln_f_t1
→ lm_head M64. **All 111 stage gates bit-exact** (h0.resid + 9×12 + ln_f +
logits_i32; logits also match `decode_logits_i32.bin` row 1), **argmax = 614** ==
`decode_tokens[65]`. Buffers: the step reuses the dead prefill scratch 1:1 (row 0
live; A-staging pad rows zeroed once at init, outside the loop); prefill argmax read
from kLmC row 63 BEFORE the step overwrites it. Cycles (8 warps, fixed): prefill
58.81M, decode step **35.22M** (~4.3 decode-tok/s @ 150 MHz), step class split
**matmul 95.3%** / attention 2.0% / epilog 1.7% / LN 0.7% / resid 0.4% — the
M-padding waste is the whole story, exactly the pre-waived pause point. Projected
prefill + 32 steps ≈ 1.19B cycles. Regression 108/108.

### Phase 4 — N-token greedy decode end-to-end (the deliverable)

- Real weights: prefill + 32 decode steps; generated ids match the Phase-0 fixed
  free-running trace exactly (per-step last-row logits gated on a sampled subset if
  full gating is slow); print the decoded text. Opt-in (SKIP 77 without weights).
- Synthetic-small always-run CI decode config (2 layers, d_model 128, reusing the
  prefill synth pattern + `gpt2_stage_goldens.h` composition) registered in
  `run_workload_benchmarks.sh` + CTest.
- Perf report: cycles/decode-token vs prefill's 919k/prompt-token, stage-class split,
  A-tile utilization measurement → recorded as the standing GEMV hardware-lever note
  (pause point below).

**Exit:** end-to-end inference (prefill → generated text) on the simulator, ids exact
vs golden; perf + utilization report written; hardware-lever question written up for
a future decision (no hardware change in this effort).

**Phase 4 COMPLETE (2026-07-24) — THE DELIVERABLE.**
`tests/gpt2_decode_cc/gpt2_decode_gen_cc_bench` loops the untouched Phase-3
`run_decode_step`: prefill argmax = g[0] (262), then N−1 steps feeding g[k−1] at
t_prev=64+k−1 → g[k]. **Full 32-token real run: all 32 generated ids == the Phase-0
fixed free-running golden trace** (`262 614 286 262 614 286 …` = ' the year of the
year of …') **and all 32 per-step int32 logits rows bit-exact** (id_fail=0,
logit_fail=0); KV bound asserted (last fed token at cache position 94 < T_MAX 96).
CTest `gpt2_decode_gen_real` keeps a `--steps 4` prefix as the standing real
regression (~4 min); `gpt2_decode_gen_synth` (+`_w2`) always-run runs the SAME step
machinery — including true argmax-feedback embedding via synthetic wte/wpe and two
new DEFINES combos (`layernorm_full_synth_t1`, `resid_add16_synth_t1`) — vs a C++
golden, and is registered in `run_workload_benchmarks.sh`. Regression 111/111,
0 skips.

**Perf report (8 warps).** Fixed backend: prefill 58,810,512 cyc; 31 decode steps
1,093,459,538; grand total 1,152,270,050; **35.27M cycles/decode-token ≈ 4.25
tok/s** at 150 MHz. dramsim3 DDR3-800 (from `--steps 4`): prefill +5.1%,
**+7.1%/decode-token → ~3.97 tok/s**; honest 32-token projection ≈ 1.23B cycles.
Step class split: **matmul 95.2%** / attention 2.1% / epilog 1.7% / LN 0.7% /
resid 0.4%. **Standing hardware-lever record (pause point 1, pre-waived, now fully
quantified):** batch-1 decode wastes 63/64 tensor A-tile rows (measured vs the
scalar-SIMT alternative, which is worse — MUL-bound); decode is ~38× more expensive
per token than prefill. Levers if decode perf is ever wanted: narrow-M tile mode,
batching ~16 decode streams (restores prefill-like utilization), or a wider multiply
unit (which would also flip the scalar-path verdict). No hardware change was needed
or made anywhere in this effort.

**[UPDATE 2026-07-26 — narrow-M lever LANDED (the 2026-07 bottleneck audit).]**
The step's five matmuls (four projections + lm_head) now run the `MM_MT16` build
as 4-warp launches with M padded to 16 (`run_decode_step` `do_matmul`; classic
M=64 fallback when the MT16 ELF is absent or num_warps < 4, preserving the w2
CI variant). Measured ~3.7× per shape (qkv 461k→123k, proj 156k→42k, fc1
613k→164k, fc2 601k→154k, lm_head 10.01M→2.67M standalone-confirmed in-chain):
**step 33.63M → 10,107,715 cycles fixed (~14.8 tok/s, 3.33×); dramsim3 15.05M
(~10.0 tok/s)** — all 111 stage gates and 4-step generation ids/logits still
bit-exact. Step split is now matmul 83.7% / attention 6.8% / epilog 5.9%. On
DDR3 the step sits near the ~124 MB/token weight-streaming floor (~13.8M cyc at
~9 B/cyc), so pause point 1's remaining levers are batched decode streams
(planned: `project-plans/widely-weaving-wren.md`) or faster external memory;
sub-M=16 row-masked TMMA is superseded (memory-bound).

**[UPDATE 2026-07-27 — batched decode streams LANDED, pause point 1 CLOSED in
software (`project-plans/widely-weaving-wren.md`).]** The "batching ~16 decode
streams" lever above is implemented and measured. `run_decode_step_batched`
(`tests/gpt2_decode_cc/gpt2_decode_batch.h`) decodes B lockstep streams per step
by making rows 0..B−1 of the already-M-padded staging buffers real — one
stream's activation per row — over B stream-major KV-cache copies, plus a
flattened batched `attention_decode` arm (one launch per layer covering all
heads × all streams). **Zero hardware change**; the elementwise stages are
row-count DEFINES rebuilds of unmodified kernel sources.

The prediction here — that batching "restores prefill-like utilization" — holds
exactly, and to the integer: over a 31-step trace the matmul class totals
**415,004,657 cycles at B=1 and 415,004,657 at B=16**, the same integer for 16×
the tokens. Full 32-token generation at B=16: **1,427,055 cycles/token,
105.11 aggregate tok/s fixed (7.12× the 14.8 baseline) / 85.44 tok/s dramsim3
(8.60×)**, every step bit-exact vs `decode_logits_i32.bin` across all 16 streams
and the full 50,257-column vocab. On DDR3 the weight stream amortizes to
836,703 cycles/token, sitting on the analytic floor. The KV-read growth this
plan's layout invited (B× cached K/V) costs 0.85% of the step — measured, not
projected.

Two things this measurement changes about the record above. First, "faster
external memory" is no longer the *only* remaining route: the DDR3 step is
27.37M vs a `max(compute, floor)` model's 22–24M, because the matmuls and
attention are **separate serialized host launches**, so memory stall adds to
compute instead of overlapping it — ~5M cycles/step of scheduling headroom that
needs no faster DRAM. Second, the class ranking has inverted: attention is now
the top decode class (44.1% at B=16) and, unlike before, it is real scalar-MAC
work rather than launch serialization — a single launch measures IPC 0.82 with
61.5% scalar-MUL occupancy and zero `twait`. Cutting it further means fewer
MACs (packed SIMD, or a tensor-core form of the 1×64·64×T_cur dots), which is a
NEW hardware pause point, recorded in the wren plan and not implemented.

## Hardware pause points

1. **GEMV-shaped matmuls** — PRE-WAIVED for v1 by the user (bad perf accepted).
   Measure and record only. Future levers if perf work is ever wanted: narrow-N
   A-tile mode, batching 16 decode streams, or leaning on the scalar path.
2. **Variable-length reductions** — if the uniform-guarded tail-lane idiom turns out
   to have a real cost cliff at runtime T (not expected at T≤96), classic pause rules
   apply.
3. **KV append cost** — appending one K row per step is trivial at the chosen
   row-major layout; only revisit if a tensor-tiled K layout is ever adopted.

## Documentation & process

Same discipline as the prefill effort: trigger-table obligations per phase (README /
perf_sim_arch / kernel_cc_programming_model for new kernels + idioms; CLAUDE.md
structure listing for the new test dir), UNTESTED.md for weights-dependent paths,
atomic per-phase commits gated on full regression, Opus sub-agent implementation with
pinned specs + mechanical acceptance gates, orchestrator (me) independently re-running
gates and creating all commits.
