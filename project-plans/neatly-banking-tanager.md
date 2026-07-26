# SMEM Bank Conflicts for the Tensor Array Streamer — Phased Plan (`neatly-banking-tanager`)

## Context

The tensor array's SMEM streamer is the one memory consumer in the design whose bank
behavior is **explicitly unmodeled** (spec §10: *"v1 assumes a conflict-free SMEM layout for
`TMMA` weight/activation streams and `TMEMLD` bursts"*). Everything else — `SHLD`/`SHST`
through the `SharedMemoryUnit`, the global coalescer — pays a modeled conflict cost. The
consequence is that the current operand layout is conflict-free only *by accident*, and the
one kernel that matters most (`matmul_shared`) stages its operands at **8-way bank
conflict** with no reported symptom.

**Agreed scope (user decisions, 2026-07-24):**

- **The goal is plausibility on real hardware.** Array inputs must be laid out so that
  neither the streamer's reads nor the stager's writes conflict on the SMEM banks. This is a
  correctness-of-modeling change first and a performance change second.
- **The existing bank-usage guarantee is abandoned outright.** §4.6.1's "weight stream
  occupies SMEM channels 16–31, activation 0–15" is deleted, not weakened and preserved.
  Nothing replaces it beyond the C1–C3 contract below.
- **Array feed rate stays at 16 B/cyc per stream.** Widening is a follow-on effort.
- **Enforcement is a hard fault** (new `EBREAK` cause, panic + drain), not a modeled
  slowdown. Rationale in § Why a fault, not a stall.
- **Breaking kernels is acceptable.** Kernels that do not conform to the new layout may be
  disabled and their conversion deferred to later efforts, provided the breakage is
  **loud** — see § Breakage discipline, which is the one place this permission has a limit.
- **Hardware pause rule** (inherited from `precious-tumbling-melody.md`): when a phase hits a
  hardware limitation, pause, write up options with measured data, decide with the user.

---

## Measured baseline (2026-07-24, default bench shapes, `build/`)

| Bench | cycles | `shared_mem_loads` | `shared_mem_stores` | bank conflicts | peak degree | `tensor_stream_smem_blocked` |
|---|---|---|---|---|---|---|
| `matmul_shared_cc` | 15,656 | **0** | 384 | **2,688** | **8** | 8,196 (52%) |
| `fused_linear_activation_cc` | 3,728 | 0 | 384 | 0 | 1 | 2,102 |
| `mlp_forward_cc` | 23,795 | 432 | 512 | 640 | 1 | 2,395 |
| `layernorm_full_cc` | 135,184 | 4,096 | 128 | 0 | 1 | 0 |
| `softmax_cc` | 14,870 | 2,048 | 64 | 0 | 1 | 0 |
| `rmsnorm_cc` | 13,560 | 2,048 | 64 | 0 | 1 | 0 |

Reading of the table:

- **Every measured conflict is on the staging (`SHST`) side, and `matmul_shared` owns
  essentially all of it** — 384 accesses, *100% at degree 8*, costing 2,688 serialization
  cycles (17% of that bench). `fused_linear_activation` stages the same 256-B tiles at
  degree 1, so this is a layout accident, not a structural cost.
- **The streamer's read-port monopoly costs nothing today.** It owns the read ports 52% of
  the time in `matmul_shared`, but that kernel issues **zero** `SHLD`. The suite splits
  cleanly: tensor-heavy kernels don't `SHLD`; `SHLD`-heavy kernels (LN/softmax) run no
  tensor ops.
- The streamer consumes **8 of 32 words/cycle** (25% of scratchpad read bandwidth) while
  holding 100% of the read ports.

---

## Findings that reframe the problem

**F1 — The timing model has no addresses in the tensor path.** `TensorOp`
(`sim/include/gpu_sim/timing/tensor_unit.h:21`) carries type, warp, TMEM row, PC — no
`a_base`/`b_base`. `TensorUnit` is a pure occupancy model: `array_dim` cycles of weight
stream, `array_dim` of activation, per §4.6.1's pinned constants. Plumbing operand bases
from decode → `DispatchInput` → `TensorOp` is unavoidable groundwork.

**F2 — The streamer is conflict-free today by accident, not by contract.** At 16 B/cyc over
a contiguous 256-B tile it reads 4 *consecutive* words per cycle = 4 distinct banks, so
intra-stream conflicts are structurally impossible. The weight and activation streams avoid
*each other* only because every tile base in every kernel happens to be ≡ 0 (mod 128 B) and
the activation stream is skewed one cycle: weight takes the bank quad `{4c..4c+3}`,
activation `{4c−4..4c−1}`. Disjoint by luck.

The disjointness condition falls out statically. With both bases 16-B aligned, each cycle's
4 words form an *aligned* quad; the weight quad index is `(b_base>>4 + c) & 7` and the
activation's is `(a_base>>4 + c − 1) & 7`. The cycle index `c` cancels:

> **Under the current contiguous layout the two streams collide on every cycle iff
> `((a_base >> 4) − (b_base >> 4)) & 7 == 1`, and never collide otherwise.**

A few gates at issue. Nothing checks it today, and a tile staged at a 16-B-aligned-but-not-
128-B-aligned base — entirely legal — would collide 4-wide on every cycle of every tile with
no reported symptom.

**F3 — §4.6.1's channel-partition claim is not merely unenforced; it is unachievable.**
The spec states: *"A `TMMA`'s weight stream occupies SMEM channels 16–31 at 16 B/cyc; its
activation stream occupies channels 0–15."* A 256-B tile walked linearly at 16 B/cyc spans
`256/128 = 2` full bank rows — it **must** touch all 32 banks, twice. Confining the weight
stream to the upper 16 banks would require storing tiles strided (16 B used, 16 B skipped),
doubling tile footprint; `matmul_shared` occupies **exactly** 32,768 B at 8 warps (128 tiles
× 256 B, verified), so there is no room. Per the scope decision above, this claim is
**deleted**. No bank-range guarantee replaces it.

**F4 — The staging pathology has a one-line root cause.** The 256-B tile stride is ≡ 0
(mod 128 B), so every tile begins in the same bank quad. A full-line A staging pass writes
one M-row's 128 K-bytes across **8 different k-tiles at the same within-tile row**, so all
32 lanes land in 4 banks, 8 words deep → degree 8. `mm_stage_b` has the identical structure
(4 strips × 2 halves at one k-row) and the identical degree. `fused_linear_activation`
escapes only because it copies a tile as a flat 64-word run.

---

## The contract

Replace §4.6.1's deleted channel-partition sentence with the achievable rule. Stated over a
`TMMA` with activation base `a_base`, weight base `b_base`, and the row stride the streamer
walks:

- **C1 — Alignment.** Both operand bases are 16-B aligned. (Unaligned bases make each
  cycle's 4-word read straddle two quads, guaranteeing collisions and defeating any static
  analysis.)
- **C2 — Inter-stream disjointness.** The weight and activation streams must never contend
  for a bank in the same cycle. Under the current contiguous layout this is F2's
  `((a_base >> 4) − (b_base >> 4)) & 7 != 1`; under the strided layout below it is a
  per-tile quad comparison. Static either way.
- **C3 — Intra-stream freedom from conflict.** A stream's 4 words in any one cycle occupy 4
  distinct banks. Automatic for any 16-B-aligned contiguous 16-B read; a real obligation
  once tile rows are stored non-contiguously.

C1–C3 are checkable at issue from the two operand registers alone — no data-dependent state,
no lookahead. That is what makes the hard-fault enforcement cheap in RTL.

**Explicitly *not* part of the contract:** which banks an operand occupies. Software may
place tiles anywhere satisfying C1–C3; the hardware promises nothing about bank ranges.

### Why a fault, not a stall

A weight-stationary systolic array streaming on a fixed cadence **has no backpressure path**.
Once a tile's weight stream starts, a PE column expects its byte on a specific cycle; there
is no mechanism to stall the diagonal wavefront mid-tile. So a streamer bank conflict is not
"a few extra cycles" the way a `SHLD` conflict is — the hardware would have to either
pre-scan the tile's bank set and delay the *whole tile start* (a scan the orchestrator has no
port for), or corrupt the tile. Making violation an architectural fault matches what the
hardware can actually do, matches the existing treatment of the other warp-uniformity
contracts (`TMMA` under a partial mask is cause `0x3`), and costs a comparator at issue.

---

## Design — the operand layout

Find one tile layout where **both** the streamer (reads 16 B/cycle down a tile) and the
stager (writes 128 B across 8 tiles at one row) are conflict-free. Three families were
considered.

### Rejected — tile-base rotation (pad the stride to 272 B)

Give tile `t` base `region + t*256 + (t&7)*16` so consecutive tiles start in different
quads. Staging becomes degree 1; the streamer is unchanged. **Costs 16 B/tile × 128 tiles =
2 KB**, and `matmul_shared` is exactly full at 32,768 B. Dead at 8 warps.

### Rejected — repartition the staging pass

Have a pass cover 8 M-rows × 16 K-bytes (one tile, 8 rows) instead of 1 M-row × 128 K-bytes.
Degree 1, no layout change. But it turns one full-cache-line global read into eight 16-B
reads of eight different lines — `w_A` goes from 1 to 8, destroying the `AI_eff = 42.7`
arithmetic intensity the 64×128 re-tiling exists to deliver. Dead.

### Recommended — row-interleaved tile groups (zero space cost)

Group the 8 tiles that a single staging pass touches into one 2,048-B **row-interleaved
group**, addressed as

```
addr(tile, row, byte) = group_base + row*128 + tile*16 + byte     tile ∈ [0,8), row ∈ [0,16)
```

i.e. all 8 tiles' row `r` sit side by side in one 128-B bank row, instead of each tile
occupying a contiguous 256-B blob. Same 2,048 B for 8 tiles — **no padding, no footprint
change**, so the 32,768-B map survives unchanged.

**Staging becomes trivially conflict-free.** A pass writing row `r` targets
`group + r*128 + lane*4` — 32 *consecutive* words, one per bank, **degree 1**. The
destination swizzle collapses from `mm_stage_a`'s three-term bit-slice
(`(l>>4)<<11 | ((l>>2)&3)<<8 | (l&3)<<2`) to `l << 2`. A and B staging become the same flat
128-B contiguous store — the pattern `fused_linear_activation` already hits degree 1 with.

**The streamer walks a stride instead of a run.** Tile `t`'s rows are at
`group + t*16 + r*128`, so the address generator's increment changes from 16 B to 128 B.
Each cycle still reads 4 consecutive words (C3 holds); the quad is now *constant* across the
tile at `((group>>4) + t) & 7` rather than sweeping. C2 therefore reduces to a single static
comparison per `TMMA`: **the activation tile's quad must differ from the weight tile's.**

With the bank-usage guarantee abandoned, that is the *whole* cross-stream requirement — no
half-space partition to satisfy, no dependence on the kernel's round-alternation structure.
Phase 2 still has to show a concrete quad assignment exists for every `matmul_shared` shape
(the `MM_TMMA8` macro pairs A tile `kt` against B tiles `(kt, nb, LO/HI)`, so the 8 pairings
per round all need distinct-quad solutions), but this is now a small satisfiability check
rather than a structural claim.

**The cost is that the tile layout is ISA-visible.** The functional model bakes it in at
`sim/src/functional/functional_model.cpp:396` (`a_tile[i][k] = read_byte(a_base + i*16 + k)`).
Changing it touches the functional model, the streamer, `tests/common/weight_tile_packer.h`,
every tensor kernel, and `kernel_cc_programming_model.md`'s tile contract.

> **Open design question for Phase 2:** whether the 128-B row stride is *fixed* in the ISA
> (simplest; one global convention) or *selectable* (a `TSTRIDE`-style set-once register in
> the `TMEMBASE` mould). There is no spare field in the `TMMA` encoding for a per-instruction
> stride. Recommend fixed unless Phase 2 finds a kernel that genuinely needs both.

---

## Breakage discipline

Kernel breakage is permitted, with one hard limit.

**A non-conforming kernel must fail loudly, never silently.** The danger in Phase 3 is
specific: a kernel that still stages tiles in the old contiguous layout, run against a
functional model that now reads the row-interleaved layout, does not fault — it reads the
wrong bytes and **computes wrong numbers**. Nothing in C1–C3 catches it, because its bases
are still 16-B aligned and may still satisfy C2. The layout change is a silent-corruption
hazard, not a fault.

The mechanism that saves us is that every bench validates against a golden, so an unconverted
kernel goes red in CTest. That makes the required discipline:

1. Per kernel, the layout change and the restage are **atomic** — they land in the same
   commit or the kernel is disabled.
2. A kernel whose conversion is deferred is **disabled explicitly** (CTest removed or marked
   `WILL_FAIL`/`DISABLED` with a reason string naming this plan), never left failing or
   left passing-by-luck.
3. Every deferral gets an entry in § Deferred conversions below and in `UNTESTED.md`, naming
   the kernel, why it was deferred, and what conforming will require.
4. **No deferral may leave a kernel that runs and produces unvalidated output.** If a kernel
   cannot be converted and cannot be disabled, that is a pause point, not a judgement call.

### Deferred conversions

*(Populated during Phases 3–4. Format: kernel — reason — work required to conform.)*

| Kernel | Status | Reason | Work to conform |
|---|---|---|---|
| _(none yet)_ | | | |

---

## Phases

Ordering principle: **measure → correct the spec → derive → change the model → enforce →
convert what's cheap, defer the rest.** Enforcement moves ahead of full kernel conversion,
which the breakage permission makes possible.

### Phase 0 — Plumb addresses; observe only (no behavior change)

Carry `a_base`/`b_base` (and `TMEMLD`'s base) from the decoder through `DispatchInput` into
`TensorOp`. Add a **read-only** bank-set model in `TensorUnit` that computes each stream's
per-cycle bank sets and records C1/C2/C3 violations into new `Stats` counters
(`tensor_stream_bank_conflict_cycles`, `tensor_stream_contract_violations`, plus a degree
histogram mirroring `shared_mem_conflict_histogram`). **Nothing feeds back into timing.**

- **Gate:** full regression green; **every bench's cycle count bit-identical to the
  pre-change baseline** (proves the model is observation-only); violation census printed for
  the whole suite.
- **This phase is the de-risk.** F2's "conformance is accidental but universal" is arithmetic
  over the kernels' region bases (all 4 KB-aligned, all tiles at `n*256`), not a measurement.
  Phase 0 replaces derivation with data.
- **Pause point:** if the census shows violations in shipping kernels — `attention_head`'s
  computed-operand Kᵀ transpose is the likeliest candidate — that is a latent real-hardware
  correctness finding. Stop and report before Phase 1.

#### Phase 0 result — COMPLETE (2026-07-24)

Landed: `TraceEvent::tensor_a_base/tensor_b_base` (functional-model capture at execute,
the `div_dividend` precedent) → `TensorOp::a_base/b_base` → the pure
`analyze_stream_banks()` in `tensor_unit.h`, which delegates bank arithmetic to the existing
`bank_conflict_degree()` so the streamer and `SharedMemoryUnit` cannot drift. Six new
`Stats` counters + a degree histogram, folded in via a per-cycle `Wire` so a
writeback-stall-frozen re-evaluation cannot double-count. Plus a one-shot `std::cerr`
diagnostic on the first violation of a run — the counters alone are invisible in the benches
that print their own summary (`attention_head`, the whole gpt2 chain), so without it a
violating kernel would look identical to a conforming one there.

**Gates, all met:**
- All **35** bench stdout+stderr captures **byte-identical** to the pre-change baseline.
- Regression **114/114** (113 baseline + `test_tensor_stream_banks`); `timing_naming_lint`
  clean after annotating the diagnostic latch `// sim-instrumentation`.

**Census: ZERO contract violations across the entire suite** — all 35 benches, covering the
GPT-2 prefill and 32-step decode chains and `attention_head`'s computed-operand Kᵀ
transpose. The JSON-emitting benches analyze 2,448 `TMMA` ops, **100% in the degree-1
bucket**; no bench emitted a violation diagnostic. **The pause point did not trigger.**

F2's "conformance is accidental but universal" is therefore confirmed by measurement, not
just derivation. Two things make that claim trustworthy rather than vacuous:
- The C2 unit test sweeps all 8 base residues and asserts **exactly one** is bad, and that
  it is residue 1 — pinning the model to the derived identity rather than to an example.
- End-to-end tests drive deliberately violating bases through `TensorUnit` and assert the
  counters increment, so "no violations found" means the detector works, not that it is
  inert.

One incidental finding, now documented in the test: two operand tiles that **overlap** read
the same words, which broadcast-merge into a single bank access rather than conflicting. A
naive C2 test using bases 16 B apart therefore measures nothing. Real A/B tiles never alias,
so this has no bearing on the contract — but it is a trap for anyone writing a C2 test.

### Phase 1 — Spec: define the contract, delete the guarantee (docs only)

Delete §4.6.1's channel-partition sentence. Write C1–C3 in its place, including the F2 static
identity as the normative rule and the explicit non-guarantee about bank ranges. Update the
§5.7 streamer-ownership paragraph's implicit assumptions and retire the §10 "Bank-conflict
modeling on the tensor stream" exclusion.

- **Gate:** `doc-alignment-audit` over §2.2 / §4.6.1 / §5.7 / §7.1 / §10 reports no new
  misalignment; Phase-0 counters documented in `trace_and_perf_counters.md`.

### Phase 2 — Layout derivation + mechanical checker

Settle the row-interleaved layout and the fixed-vs-selectable stride question. Write a
checker (host-side, in the spirit of `tools/test_divergence_pass.py`) that takes a kernel's
tile-base assignment and **proves** staging degree 1 and C2 quad-disjointness for every
shape, rather than trusting a hand derivation.

- **Gate:** the checker validates the proposed `matmul_shared` layout for all supported
  `num_warps ∈ {1,2,3,4,8}` and both `K mod 128 ∈ {0,64}` cases, **and** reproduces the
  known-bad degree 8 for the current layout (negative control).

#### Phase 2 result — THE RECOMMENDED LAYOUT IS DEAD (2026-07-24)

`tools/tensor_layout_check.py` (registered as CTest `tensor_layout_check`, self-validating:
it exits nonzero unless its model reproduces both measured facts about the shipping layout).
Negative control passed — the model independently reproduces degree-8 staging *and* the
zero-violation stream census.

**The row-interleaved layout satisfies staging and breaks the stream contract.** Staging
goes to degree 1 across all 256 passes, exactly as designed — and **128 of 1024 TMMA operand
pairs violate C2**. That figure is invariant: all 8 B-region quad rotations, and a
*rotating* address generator (a hardware swizzle, tested to be thorough), give identical
128/1024.

An exhaustive search settles it. There are only **two** ways to pack 8 tiles × 16 rows ×
16 B into a 2048-B group as `tile*Ta + row*Sa` — `(256,16)` contiguous and `(16,128)`
row-interleaved. Across all 32 configurations (both A packings × both B packings × 8
rotations): **infeasible**.

**The obstruction is structural, and 1/8 is exactly what theory predicts:**
- Degree-1 staging *requires* a pass's 32 lane-words to cover all 32 banks, i.e. the 8 tiles
  it touches sit on 8 distinct bank quads — one each.
- C2 requires a TMMA's A tile to avoid the colliding quad of the B tile it streams against.
- A band's **4 warps share one A tile** but consume **all 8 B tiles** of a group (that
  sharing is the entire point of the cooperative design). So whatever quad the A tile
  occupies, exactly one of those 8 B tiles sits on the colliding quad — and that pairing is
  issued.

Equivalently: the shipping layout is C2-safe precisely *because* every tile is 256-B aligned,
so every tile's quad sequence is identical and the relative offset is always 0. Degree-1
staging demands the opposite — tiles spread across 8 distinct quads. **The two requirements
are direct negations of each other.**

**What this means for the effort.** The correctness goal is already met and was met before
this plan started: the shipping layout satisfies C1–C3 with zero violations (Phase 0 census).
The 8-way staging conflict is a *performance* cost on `SHST`, which the hardware genuinely
can absorb — it serializes on the write ports, it is already modelled, and it is already
charged. Phases 3–4 as written would trade a real correctness property for a partial
performance win. **They should not proceed as specified.** Decision required — see
§ Phase 2 fallout.

### Phase 3 — Model + ISA change, with `matmul_shared` converted atomically

Apply the layout to the functional model's `TMMA`/`TMEMLD` operand addressing, the timing
streamer's address generator, and `tests/common/weight_tile_packer.h`. Convert
`matmul_shared`'s staging in the same change — it is the kernel that motivates this work and
the one whose conversion is fully designed.

- **Gate:** `matmul_shared_cc` output bit-exact and its conflict histogram at degree 1; every
  *other* tensor kernel either bit-exact or **explicitly disabled** per § Breakage discipline.
- **Gate:** no kernel is left running with unvalidated output.
- Expect churn in any test asserting on raw SMEM contents rather than results.

### Phase 4 — Triage the remaining tensor kernels

Convert what is cheap (`fused_linear_activation`, `mlp_forward` are flat-copy stagers and
should be near-mechanical). Defer the expensive ones — `attention_head` /
`attention_decode`'s computed-operand transpose is the known hard case — into
§ Deferred conversions.

- **Gate:** for each kernel, either bit-exact output at degree 1, or a Deferred-conversions
  row plus an `UNTESTED.md` entry plus a disabled CTest.
- **Perf gate:** `python3 tools/bench_compare.py --baseline <pre-Phase-0 ref>` shows the
  `matmul_shared` win and no regression among converted kernels.
- **Expected win:** ≤ 2,688 cycles of `matmul_shared_cc`'s 15,656 (17%), *bounded above* by
  however much of that serialization is currently hidden behind the dual-port write path and
  the concurrent tensor stream. Phase 0's counters let us predict this before Phase 4 lands
  — do not promise the full 17% until then.

### Phase 5 — Enforcement

Promote the Phase-0 violation check to a hard fault: new `EBREAK` cause alongside the §2.6
divergence causes, issue-time check in the functional model, panic + drain through the
existing `trigger_functional` path.

- **Gate:** a deliberately misaligned-base negative test faults with the right cause and
  drains cleanly; full regression green across converted kernels.

### Phase 6 — Consolidation, docs, commit

`consolidation-reviewer` over the whole range. Doc obligations below. Note that
`AGENTS.md`'s project blurb currently describes the GPT-2 prefill/decode chain as complete —
if any of that chain is disabled under § Deferred conversions, that blurb must say so.

---

## Phase 2 fallout — options (decision required)

Phase 2 proved the recommended layout infeasible. The remaining paths, with what each buys:

| # | Option | Streamer contract | Staging | Cost |
|---|---|---|---|---|
| 1 | **Stop after Phase 5.** Keep the shipping layout; keep the modelled contract; promote the check to a hard fault. Treat degree-8 staging as a separate perf item. | Already clean, now enforced | unchanged (degree 8) | none — Phases 3–4 dropped |
| 2 | **Relax B staging to degree 2.** Theory says C2 becomes satisfiable once a B group spans ≤4 quads instead of 8. Whether a concrete layout exists that also keeps the stream quad well-defined is **unproven** — the natural 64-B-row construction makes the stream quad sweep and re-collides. | would hold if realizable | A degree 1, B degree 2 | more Phase-2 design, may still fail |
| 3 | **Change the pairing, not the layout.** The obstruction comes from 4 warps sharing one A tile while consuming all 8 B tiles. A different warp→(band, n_block) mapping changes which pairs occur. | possible | possible | re-derives the cooperative decomposition and its `AI_eff = 42.7` |
| 4 | **Widen the stream** (the deferred follow-on). More words/cycle changes the per-cycle bank set entirely and re-opens the space. | re-derived | re-derived | large; re-derives §4.6.1 timing constants |

**Recommendation: option 1.** It banks everything this effort has actually established — the
contract is written, modelled, tested, and about to be enforced — without trading a
correctness property for a partial perf win. The staging conflict is real (2,688 cycles in
`matmul_shared_cc`) but it is the kind of cost the hardware is built to absorb, and it is
now measured rather than invisible. Options 2–4 are worth their own effort, with option 3
the most likely to succeed if the staging win is judged worth re-deriving the tile
decomposition for.

*(What actually happened: a variant of option 1 was taken and then extended. Phases A–C
below replaced Phases 3–5 as written.)*

---

## Phases A–C — the staging-buffer continuation (2026-07-25)

The infeasibility proof above holds only for the **direct-streaming** design it modelled.
Phase A changed that design, which re-opened the layout question Phase 2 had closed.

### Phase A — operand staging buffer (commit `3d3e75d`)

The array is no longer fed directly from the scratchpad: an SM-global staging buffer sits
between them, filled with aligned full-width 128-B bank-row reads, **A and B fetched on
separate cycles**. Fill conflicts are structurally impossible; a tile start gates on both
operands resident; steady-state cadence unchanged. Full result in the commit message.

### Phase B — contract collapse (commit `ecf16cf`)

Under the buffer, C2 is **vacuous** (separate fetch cycles) and C3 is **structural**
(aligned bank-row fills). The operand contract collapsed to the single C1 bank-row-alignment
rule, enforced as `PANIC_TENSOR_OPERAND_ALIGN` (cause `0xA`). This is what Phase 5's
enforcement became. Full result in the commit message.

### Phase C — intra-tile XOR row swizzle: staging degree 8 → 1 — COMPLETE (2026-07-25)

With C2 vacuous, the obstruction in § Phase 2 fallout dissolved: a swizzle that standalone
costs 37.5% C2 violations is now free. The shipped design (spec §2.2):

```
chunk_in_tile(r, T) = (r & 8) | ((r & 7) ^ (T & 7)) ≡ r ^ T,    T = (tile_base >> 8) & 7
```

Logical tile row `r` is stored at that 16-B chunk; `TMMA` un-permutes on read (`T` from the
operand base alone — one 3-bit extract; buffer-readout XOR, off the fill path). The tile
stays contiguous, so Phase A's two-bank-row fill is untouched. For 256-B-aligned tiles the
swizzled address is self-keying: `addr ^ ((addr >> 4) & 0x70)` (`gpu_tile_swz` in `gpu.h`) —
which meant **host-side tile packers needed no change at all**: the flat-copy staging sites
(`copy_tile256` et al.) fold the XOR into the destination with one hoisted key, and
`weight_tile_packer.h` blobs stay plainly row-major. (The original sketch had the host
pre-swizzle keyed on the destination slot; the self-keyed identity made that unnecessary.)

`matmul_shared`'s regions were regrouped so one staging pass's 8 tiles occupy one contiguous
2,048-B group (`T` = 0..7): A `parity·8192 + band·4096 + mrg·2048 + kt·256` (`kt = h·4 +
kt4`), B `parity·8192 + kt·2048 + (nb·2+half)·256`. Same sizes, pure reordering; the
decoupled parity ping-pong and cross-tile continuity phase carry over with three constant
changes (K-half term `<<4`, mrg stride 2048, `b_off = nb<<9`).

**Results (all 35 bench outputs verified, 23 workload benches pass, ctest 116/116 including
the real GPT-2 prefill bit-exact argmax-262 and 32-step decode-trace oracles):**

- `matmul_shared_cc`: staging **degree 8 → 1** (`shared_mem_conflict_histogram` all 384
  passes in the degree-1 bucket; `shared_mem_bank_conflicts` 2,688 → **0**).
- `attention_head_cc`: 544 → **352** conflict cycles (the P-repack passes went degree 4 → 1
  under the swizzle; the remaining 352 are the degree-2 Q/K/V staging word-pair patterns,
  which touch one tile per pass and are untouched by design).
- **Cycles: the win was already hidden.** `matmul_shared_cc` 22,374 → 22,596 (+1.0%),
  suite-wide deltas −0.6%..+2.8% (`mlp_forward_cc` worst), GPT-2 prefill +0.21%, decode
  +0.31%. Exactly the plan's risk #3: the 2,688 serialization cycles drained on the
  write ports concurrently with the tensor stream, so eliminating them buys ~nothing at
  today's shapes, while the swizzle's extra address ops (+527 issued instructions in
  `matmul_shared_cc`) cost ~1%. **The value of Phase C is the hardware-plausibility
  property** — staging no longer depends on the write path absorbing 8-deep serialization —
  not a cycle win. The unconverted-grouping `.S` references pay more (+5.3% `matmul.S`,
  whose per-store swizzle adds 2 instructions ×16 stores/round).
- **Known limitation (recorded, not hidden):** `mm_stage_a_half` (ragged K-tail,
  `K % 128 == 64`) improves only **degree 4 → 2** — its 64-B half-line passes touch 4 tiles
  × 2 rows whose swizzled chunks share 4 quads. The narrow-B path (`num_warps < 4`) stays
  at its pre-existing degree 2. Documented in the kernel header and asserted exactly (not
  merely bounded) by the checker.
- `tools/tensor_layout_check.py` rewritten for the current reality: validates the shipping
  grouped+swizzled layout (degree 1 full-line, degree 2 tail, C1 alignment, conflict-free
  fills, per-tile bijection) with the **pre-swizzle layout's measured degree-8 staging as
  the model-drift negative control**. The Phase-2 C2/C3 stream model is gone from the tool
  (the contract it modelled no longer exists); the Phase-2 infeasibility finding remains
  recorded above and in the tool's header.
- `.div.s` spill profile **byte-identical** to pre-change (same 38 arena ops at the same
  labels): the hot round loop stays spill-free; `REQUIRE_SPILL_INTERLEAVE` builds clean.
- Every tensor kernel converted in the same change — C (`matmul_shared`, `gemv`,
  `fused_linear_activation`, `mlp_forward`, `attention_head`) and `.S` references
  (`matmul_shared.S`, `matmul.S`, `gemv.S`, `fla.S`); `attention_decode` uses no tensor ops
  and needed nothing. **No deferred conversions; § Deferred conversions stays empty.**

Docs: spec §2.2 (the swizzle is ISA), §4.6.1 (fill unaffected; readout un-permutation),
`kernel_cc_programming_model.md` (the kernel-author rule + `gpu_tile_swz`),
`perf_sim_arch.md` (`isa::tensor_tile_row_addr`, functional-model TMMA reads), `AGENTS.md`
(checker blurb). No trace/perf-counter surface changed.

## Documentation obligations (trigger table)

| Change | Doc |
|---|---|
| Operand layout contract, deleted bank guarantee, new fault cause, streamer address generation | `resources/gpu_architectural_spec.md` (§2.2, §4.6.1, §5.7, §7.1, §10) |
| `TensorUnit` gains an address/bank model; `TensorOp` gains fields | `resources/perf_sim_arch.md` |
| New `Stats` counters + histogram; new panic cause | `resources/trace_and_perf_counters.md` |
| **Tile layout is a kernel-author-facing rule** | `resources/kernel_cc_programming_model.md` |
| New checker tool | `AGENTS.md` Project Structure + Key References |
| Deferred kernel conversions | `UNTESTED.md` + § Deferred conversions above |
| Any disabled bench / changed capability claim | `AGENTS.md` blurb, `README.md` |

## Risks

1. **Silent corruption in Phase 3 is the top risk**, not kernel breakage. A stale-layout
   kernel computes wrong numbers rather than faulting. § Breakage discipline exists solely to
   contain this; its rule 4 (nothing runs unvalidated) is the load-bearing one.
2. **Phase 3's blast radius.** The tile layout is ISA-visible and the GPT-2 prefill/decode
   chain depends on it through `matmul_shared`. Mitigation: prefill last-token logits
   (bit-exact, argmax 262) and the 32-step decode trace are the strongest end-to-end oracles
   in the repo — if `matmul_shared` converts correctly they still pass, and if it doesn't
   they fail loudly.
3. **The win may be smaller than 17%.** Staging `SHST` drains on the write ports concurrently
   with the tensor stream, so some of the 2,688 cycles are already hidden. Phase 0 quantifies
   this before we commit.
4. **Register pressure in `matmul_shared`.** The kernel sits at the RV32 allocatable budget
   and builds with `REQUIRE_SPILL_INTERLEAVE`. The new staging math is *simpler* (one shift
   vs three), so this should improve — but the `.div.s` hot-path spill check stays a Phase-3
   gate.
5. **Deferred kernels accumulate.** If Phase 4 defers most of the suite, the project carries a
   long-lived split between conforming and non-conforming kernels. Acceptable per scope, but
   § Deferred conversions must stay current or it becomes the stale-doc bug the project
   forbids.

## Explicit non-goals

- **Widening the array feed rate.** Staying at 16 B/cyc per stream. The chosen layout is
  deliberately compatible with a later widening (one-quad-per-tile generalizes to more
  quads), but that is a separate effort with its own re-derivation of §4.6.1's pinned timing
  constants and the matmul round cadence.
- **Any guarantee about which banks an operand occupies.** Abandoned by decision.
- **Fixing `SHLD` starvation under the streamer's read-port monopoly** (§5.7 / §10's async
  global→SMEM writes). Unexercised today; out of scope.
- **Bank modeling for `TMEMLD`'s 32-word burst** beyond the C1 alignment check — it reads all
  32 banks by construction and is already spec'd as full-bandwidth.
- **Converting every kernel.** Explicitly permitted to defer; see § Deferred conversions.
