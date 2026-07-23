# Plan: MLP-Forward Inference Test Kernel (`mlp_forward_cc`)

> **Status: implemented 2026-07-22.** All phases complete; the bench is
> registered and green on both backends (fixed and DRAMSim3), 70/70 ctest
> including the `--num-warps=3` adversarial configuration. One design addition
> was discovered during implementation, not anticipated by the plan below: in
> the norm epilog, a runtime-indexed local `int8_t` array defeated the
> spill-interleave pass (its all-or-nothing rewrite bails on a local whose
> address is taken); it was replaced with four named scalars so the pass can
> still coalesce any spills.

## Context

Every layer-level primitive of quantized LLM inference now exists as an individually
verified kernel_cc bench: embedding gather (`embedding_gather_cc`), tensor-core linear
layers (`gemv_cc`, `matmul_shared_cc`), fused linear + SFU activation with requant
(`fused_linear_activation_cc`), softmax (`softmax_row_cc`, `softmax_cc`), and RMS/layer
norm (`rmsnorm_cc`, `layernorm_lite_cc`). What has never been exercised is the **chain**:
one kernel whose layer-N output is layer-N+1's input, across warps, in one launch.

This plan composes the proven pieces into the project's first end-to-end inference test:
a **quantized MLP forward pass** — embedding gather → linear+SiLU → linear → RMSNorm →
logits — verified bit-exactly against a host reference. It is a *correctness-first
integration bench*, not a tuning exercise; the three genuinely new pieces are:

1. **Inter-layer activation format** — saturating requant to INT8 and repacking 4 bytes/word
   into the tile layout the next layer's TMMA consumes (the "requant-pack epilog").
2. **Cross-warp layer chaining** — layer N+1 consumes *all* warps' layer-N output, a
   dependency none of the existing kernels have (`gpu_twait()` + `__syncthreads()` per
   layer boundary, with uniform per-warp barrier counts).
3. **A host-side bit-exact multi-layer reference** — the same integer math and
   `sfu_evaluate` chain, end to end.

**Attention is explicitly out of scope** (phase-2 follow-on): Q·Kᵀ needs a transposed
operand built from *computed* data and softmax over it; the layer-chaining pattern this
plan establishes is its prerequisite.

This document is a plan only — it modifies no code.

## Model configuration (v1, fixed at compile time)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Tokens per launch `T` | 16 | Exactly one A-tile row block: every linear is a true 16×K×M matmul (full array utilization), not a GEMV. |
| `d_model` | 64 | 4 K-tiles; norm row = 16 packed words. |
| `d_ff` | 256 | 8 output bands of 32 → all 8 resident warps busy in the widest layer. |
| `vocab` | 64 | 2 output bands; logits stay INT32 (final output, no requant). |
| Weights/activations | INT8 | INT32 accumulate, per-layer power-of-two requant shifts. |

All dims are multiples of 32 (LO/HI super-tile readout constraint) and 16 (tile
constraint). Weights total ~36 KB INT8 — trivial against 64 MB DMEM.

**Layer chain** (one kernel launch, `kernel_main` args:
`arg0`=emb table, `arg1`=token ids, `arg2`=weights blob base, `arg3`=logits out base):

```
gather:  X[16×64]   = emb_table[token_ids[0..15]]            (INT8, into SMEM)
L1:      H[16×256]  = requant8(SiLU(X · W1[64×256]))          (TMMA + SFU epilog)
L2:      Y[16×64]   = requant8(X? no — plain: H · W2[256×64]) (TMMA epilog, no activation)
norm:    N[16×64]   = rmsnorm_row(Y)  per token, d=64         (RSQRT epilog)
logits:  L[16×64]   = N · W3[64×64]                            (TMMA, INT32 out to global)
```

Residual connections are a listed follow-on (a per-lane add in the L2 epilog once the
basic chain is green), not part of v1.

## Design decisions (proposed)

### 1. Inter-layer activations live in SMEM, in A-tile-major layout (zero-copy TMMA input)

Activations never round-trip through global memory between layers. Each layer's
requant-pack epilog writes its INT8 output directly into an SMEM region laid out as a
sequence of row-major 16×16 A-tiles (tile `kt` at `base + kt*256`), i.e. **already in the
layout TMMA streams** — the next layer passes `a_base = H_base + kt*256` straight to
`gpu_tmma_lo/hi` with **no staging copy at all** for A. Only B (weight) tiles are staged
from global per k-tile, exactly like `copy_tile256` today.

This also sidesteps a semantic question entirely: BARRIER's contract guarantees
*shared-memory* store→load visibility across warps (spec §2.5); cross-warp handoff
through *global* memory has no analogous stated guarantee and would need its own
investigation. SMEM-resident activations stay inside the contracted path.

**SMEM budget** (32 KB = 8192 words total; per-warp staging bases follow the existing
`warp << 11` convention only where per-warp; resident buffers get fixed global addresses):

| Region | Size | Notes |
|--------|------|-------|
| `X` tiles (16×64) | 1 KB | gather output; L1's A input |
| `H` tiles (16×256) | 4 KB | L1 output; L2's A input |
| `Y`/`N` tiles (16×64) | 1 KB | L2 output; normed in place; logits' A input |
| B staging, per warp | 512 B × 8 = 4 KB | `blo`/`bhi` 256 B each (existing idiom) |
| Repack scratch, per warp | 2 KB × 8 = 16 KB | 16 rows × 32 cols × 1 word (see #2) |
| **Total** | **26 KB** | 6 KB headroom; the plan's SMEM map is a single header-comment table in the kernel, asserted against `shared_mem_size_words` in the bench. |

### 2. The requant-pack epilog (the one genuinely new kernel utility)

After a layer's TMMA rounds, warp `w` holds `[16 tokens × 32 cols]` INT32 in its 16 TMEM
rows. `gpu_tmemrd(row)` hands lane `c` exactly one column value — but a packed A-tile word
holds 4 *columns* of one token row, and SMEM is word-granular (no byte stores), so packing
requires one cross-lane bounce through scratch:

1. **Scatter:** for each of the 16 rows: `tmemrd` → per-lane requant
   (`sat8((acc << S1 → SFU → >> S2))` for L1; `sat8(acc >> S)` for L2) → `gpu_shst` the
   byte value as a word into `scratch[row][lane]`.
2. `__syncthreads()` (already required at the layer boundary — no extra barrier).
3. **Repack:** 16 tokens × 8 words-per-band = 128 packed words per warp band; each lane
   reads 4 scratch words, `gpu_pack_i8x4`, and `gpu_shst`s one word into the destination
   A-tile position (band → tile column range is a fixed affine map).

`sat8` is an explicit saturating clamp to [−128, 127] — **new**; the existing FLA epilog
relies on data ranges instead of clamping, which is not safe once layers chain. The epilog
is written once as a `GPU_INLINE` helper parameterized by (scratch base, dest base, dest
column offset, shift constants, activation on/off) and reused by L1 and L2.

### 3. Work partitioning: output-column bands in waves, uniform barrier counts

Layer with `W_out` columns → `W_out/32` bands; warp `w` computes bands
`w, w+num_warps, …` (the `rmsnorm_cc` wave discipline). All warps execute every wave loop
and every `__syncthreads()` regardless of whether they own a band in it — BARRIER is
all-resident-warp, and an unequal per-warp barrier count deadlocks. At the default 8
warps: L1 = 8 bands (1 wave, all busy), L2/logits = 2 bands (1 wave, 6 warps
barrier-only), norm = 16 token rows in 2 waves. The kernel must stay correct at any
`--num-warps` in 1..8; idle-band warps still barrier.

### 4. TMEM via the set-once base idiom

One `switch (gpu_warp_id())` at kernel top: `gpu_set_tmem_base(warp * 32)` — then a
single shared body uses base-relative literal rows 0..15 everywhere (per gpu.h
hardware-truth 4; do **not** copy the older per-warp-switch bodies from `gemv_kernel.c`).
8 warps × 32-row bases fit `tmem_rows = 256` exactly. Each layer's bands reuse the same 16
rows (`gpu_tmemz` before each band's first TMMA pair; `gpu_twait()` before restaging).

### 5. Fixed per-layer requant shifts, mirrored host/kernel

Compile-time constants (like today's `ACCUM_TO_Q411_SHIFT`), defined once in a small
shared header included by both the kernel and the bench so they cannot drift:
`tests/mlp_forward_cc/mlp_forward_params.h` (dims, per-layer shifts, SFU FID). Shift
values are chosen in Phase 0 by running the host reference on the generated data and
asserting (a) SiLU inputs stay inside Q4.11's ±8 clamp window, (b) each layer's INT8
outputs occupy a healthy range (not all-zero, not rail-pinned). Data-dependent /
per-channel scales are a follow-on.

### 6. Bit-exact host reference, same harness pattern

`build_case()` runs the full chain in plain C++ integer math with `sfu_evaluate` on the
same SFU image the simulator loads (the `fused_linear_activation_cc` precedent, extended
to multiple layers): embed → matmul INT32 → shift → SiLU via `sfu_evaluate` → shift →
`sat8` → … → final INT32 logits. Verification compares the 16×64 logits words exactly.
Weight/token generation uses the existing deterministic modular formulas. The host-side
weight^T tile packer (`load_weight_tiles`) is generalized to arbitrary (K, M) and shared —
either factored into `tests/common/` or duplicated per the existing bench convention
(decide at implementation; two copies already exist, a third argues for factoring).

## What this deliberately does NOT do (v1 scope fence)

- **No attention** (needs computed-operand transpose + softmax-over-computed-data).
- **No residual adds** (trivial epilog extension; follow-on).
- **No multi-token-tile sequences** (`T > 16` = outer wave loop over token tiles; follow-on).
- **No performance tuning** — plain `gpu_twait()` per k-tile, no `gpu_twait_group`
  double-buffer pipelining, no resident-weight reuse. Occupancy will be modest and that is
  fine; the bench reports MACs/cycle as a baseline for later tuning, and the tuned
  `matmul_shared_cc` idioms are the known levers.
- **No KV cache, no sampling, no multi-launch host loop.**

## New files / registration

| Artifact | Action |
|----------|--------|
| `kernel_cc/examples/mlp_forward_kernel.c` | CREATE — the chained kernel (single `kernel_main`, layer bodies as `GPU_INLINE` helpers, SMEM map table in the header comment). |
| `tests/mlp_forward_cc/mlp_forward_params.h` | CREATE — shared dims/shifts/FID constants (kernel + bench). |
| `tests/mlp_forward_cc/mlp_forward_cc_bench.cpp` | CREATE — harness per the `fused_linear_activation_cc` pattern: multi-layer `build_case`, weight-blob loader, SFU image load, `--json`, backend flags. |
| `tests/mlp_forward_cc/CMakeLists.txt` | CREATE — `add_gpu_kernel` + bench target (copy the `fused_linear_activation_cc` pattern). |
| `/workspace/CMakeLists.txt` | MODIFY — `add_subdirectory(tests/mlp_forward_cc)`. |
| `tests/run_workload_benchmarks.sh` | MODIFY — add `mlp_forward_cc` to the C-primary bench list (RESULT/SUMMARY contract). |

No `.S` reference kernel — C-primary policy; there is no legacy `.S` to mirror, and this
bench *is* the composition test.

## Phased implementation

**Phase 0 — Parameters + host reference (host-only; no kernel).**
Write `mlp_forward_params.h` and the bench with `build_case` running the full chain;
choose the requant shifts against the generated data (assert the SiLU Q4.11 window and
INT8 range health). Checkpoint: reference chain runs standalone, prints layer-range
diagnostics; shifts locked.

**Phase 1 — Gather + L1 in-kernel.**
Kernel with SMEM map, set-once TMEM bases, gather into `X` tiles, L1 TMMA loop, the
requant-pack epilog into `H`. Bench verifies `H` (temporarily stored to global by a debug
tail) against the reference's layer-1 output. Checkpoint: first cross-warp chained layer
bit-exact — the requant-pack epilog and band/wave discipline are proven here.

**Phase 2 — L2 + norm + logits (full chain).**
Add L2 (epilog without activation), in-place RMSNorm over `Y` (per-token-row, word-owning
lanes 0..15, redundant-uniform ssq per the `rmsnorm_cc` style, RSQRT epilog with its
`ssq >= 1` guard), logits matmul with INT32 global store. Remove the Phase-1 debug tail.
Checkpoint: end-to-end logits bit-exact at `--num-warps` 1, 2, 4, 8 on the fixed backend.

**Phase 3 — Harness completeness + registration.**
`--json` derived metrics (`macs_per_cycle` over the summed layer MACs, `tokens_per_cycle`),
register in `run_workload_benchmarks.sh`, verify on the DRAMSim3 backend. Checkpoint:
`bash tests/run_workload_benchmarks.sh --build-dir build` green including `mlp_forward_cc`
on both backends; full `ctest` suite still green; IMEM `.text` size measured and reported
(link error = the bump decision point, see risks).

**Phase 4 — Docs.**
Trigger-table walk (below); update this plan's status header.

## Verification

- Build: `cmake -B build && cmake --build build -j8`.
- `ctest --test-dir build` — full suite stays green (no sim/library changes expected; this
  is kernel + bench only).
- `bash ./tests/run_workload_benchmarks.sh --build-dir build` — all benches including the
  new one, fixed + DRAMSim3 backends; consume RESULT/SUMMARY lines.
- Bit-exact logits at `--num-warps=1,2,4,8` (partitioning-independence is the real test of
  the band/wave/barrier discipline).
- `python3 tools/bench_compare.py` baseline noise check on the existing benches (this
  change should be a pure addition; clear `tools/.bench_history.db` first per the
  dirty-cache memory note).

## Documentation updates (trigger-table walk)

| Doc | Why |
|-----|-----|
| `resources/kernel_cc_programming_model.md` | New authoring idioms: SMEM-resident A-tile-major inter-layer activations, the requant-pack epilog (scratch scatter + repack, `sat8`), cross-warp layer chaining (`twait` + barrier, uniform barrier counts), set-once-base multi-layer TMEM reuse. |
| `README.md`, `resources/onboarding.md` | New user-visible benchmark (the first end-to-end inference bench). |
| `.claude/CLAUDE.md` (= `AGENTS.md`) | Project Structure: `tests/mlp_forward_cc/` + example kernel entry; "What This Is" gains the inference-chain milestone. |
| `resources/gpu_architectural_spec.md` | **Only if** `GPU_INSTR_MEM_BYTES` is raised (instruction-memory size is an architectural parameter). No other spec change — no ISA/pipeline/memory behavior is touched. |
| `resources/trace_and_perf_counters.md` | No change expected (no new counters; reuses existing Stats). |
| `UNTESTED.md` | Entries only if a phase lands without its checkpoint verification. |

## Risks / open questions

1. **Requant scale validity (MEDIUM).** Chained shifts can silently collapse ranges
   (all-zero H) or rail-pin. Mitigation: Phase 0 chooses shifts against the actual
   generated data with explicit range assertions in `build_case`; `sat8` on both sides
   keeps kernel/reference bit-exact even at the rails.
2. **Barrier-count uniformity across layers (MEDIUM).** Any early-out or per-warp-variant
   loop trip desynchronizes BARRIER and deadlocks. Mitigation: single shared body, wave
   loops with uniform bounds, idle bands still barrier; the `--num-warps` sweep in Phase 2
   is the detector (a deadlock shows as the bench's max-cycles timeout + snapshot dump).
3. **SMEM map aliasing (MEDIUM).** Six regions, two conventions (fixed global vs
   per-warp). Mitigation: one authoritative map table in the kernel header; bench asserts
   total ≤ `shared_mem_size_words`; regions are non-overlapping by static layout, no
   runtime overlays in v1 despite the 6 KB headroom being tighter than today's kernels.
4. **IMEM `.text` budget (LOW-MEDIUM).** Five inlined layer bodies + epilogs in one
   kernel — the largest kernel_cc `.text` yet. The linker `MEMORY` check makes overflow a
   hard link error. If it trips: first try `-Os`-style source discipline (the epilog is
   shared, bodies are loops), then bump `GPU_INSTR_MEM_BYTES` (one CMake value; spec
   update + FPGA BRAM cost weighed per the budget doc, and model-what-synthesizes).
5. **Repack correctness (MEDIUM).** The scratch scatter/repack index math (band → tile
   column affine map) is fiddly and new. Mitigation: Phase 1 verifies H bit-exactly before
   anything is built on top; the debug-tail store makes layer-1 output directly
   observable.
6. **SiLU Q4.11 window (LOW).** L1 accumulators (K=64, |w|,|x| ≤ 4-ish with the modular
   generators) shifted into Q4.11 must stay inside ±8. Phase 0 asserts it; if violated,
   reduce the pre-SFU shift (the FLA precedent maps accum/1024 comfortably inside the
   window).
7. **Spill/stack pressure (LOW).** The chained body holds more live pointers than any
   existing kernel. The spill-interleave pass + per-lane stacks make spills correct if
   they happen; `unique_lines_histogram` / spill counts are the diagnostic if cycle
   numbers look pathological. Not a correctness risk.

## Follow-ons (explicitly deferred)

Residual adds → variable `T` via token-tile waves → attention block (Q·Kᵀ transpose of
computed data + softmax-over-computed-rows + V matmul) → per-channel/data-driven quant
scales → performance pass (`gpu_twait_group` double-buffering, resident-weight reuse,
occupancy target vs the tuned matmul's 84%) → multi-block/KV-shaped decode loop.

## Critical files (read/respect before implementing)

- `kernel_cc/include/gpu.h` — the intrinsics contract (set-once base, twait, LO/HI
  super-tiles, SFU FIDs, pack helpers).
- `kernel_cc/examples/fused_linear_activation_kernel.c` + `tests/fused_linear_activation_cc/fused_linear_activation_cc_bench.cpp`
  — the per-layer pattern and harness template this plan extends.
- `tests/rmsnorm_cc/rmsnorm_kernel.c` — wave/barrier discipline + RSQRT epilog.
- `kernel_cc/examples/embedding_gather_kernel.c` — gather idiom.
- `tests/matmul_shared_cc/` — full-A-tile matmul staging (and, later, the tuning idioms).
- `resources/kernel_cc_programming_model.md` §Performance guidance, §The tensor core.
- `tests/run_workload_benchmarks.sh` — bench-list registration format.
