# Plan: SFU Rework — A Programmable Piecewise-Linear Function Evaluator

## Context

The current "SFU" is the `TLOOKUP` instruction (spec §2.3): a raw read from a 1024×32-bit
host-loaded BRAM, dual-ported for 2 lanes/cycle, 17-cycle warp latency. Everything else is
software: the kernel computes the table index (clamp, shift, split), issues **two** `TLOOKUP`s
(base entry + next entry), and interpolates with `SUB/MUL/SRA/ADD` — roughly **8–10 instructions
and two 17-cycle TLOOKUP-unit occupancies per evaluated element**, spread across the ALU, MUL,
and TLOOKUP units. Accuracy is capped by the 8-bit direct index into each 256-entry sub-table,
and every function's range reduction (exp's integer/fraction split, rsqrt's normalization) is
more software on top.

The target workload is full-INT8 LLM inference. The tensor core sustains 256 MAC/cyc; the
nonlinear ops between matmuls must not become the serial bottleneck, and the function set must
actually cover a modern transformer. This plan enumerates that function set, then designs a
reworked SFU around it with the FPGA mapping reasoned through first, per the project's
"model the hardware that gets synthesized" discipline. A total rework of the current unit is
in scope and is what this plan proposes.

Out of scope (adjacent gaps, noted for honesty):
- **Cross-lane reductions** (softmax max/sum, norm variance sums) — today these go through
  shared memory. A warp-reduce instruction is a separate future proposal; nothing here blocks
  it. **Amdahl expectation:** with the per-element nonlinearity cost dropping ~5×, the SMEM
  reduction becomes the dominant serial cost of a softmax row, so the §8 Phase-F end-to-end
  softmax bench will show a smaller gain than the instruction-count reduction implies — that
  is expected, not a regression, and it is the quantitative case for sequencing the
  warp-reduce proposal next.
- **Fused requantization** (`(x*M)>>s` with round/clamp) — MUL/ALU territory, not SFU.
- The Python accuracy model itself — Phase A below names it and its outputs, nothing more.

## 1. Special functions needed for INT8 LLM inference

Walking a modern decoder-only transformer (LLaMA/Qwen/Mistral-class, plus GPT-2-era coverage):

| # | Function | Used by | Input character | Priority |
|---|----------|---------|-----------------|----------|
| 1 | **exp** (as `EXP2`) | Softmax numerator `exp(x − max)`; computed as `2^(x·log2e)` so range reduction is a binary int/frac split | Fixed-point, `x−max ≤ 0`, useful domain ≈ `[−16, 0]` after log2e scaling | P0 |
| 2 | **reciprocal** (`RECIP`) | Softmax denominator `1/Σexp`; general rescale-by-sum | Wide unsigned (INT32 accumulator), huge dynamic range | P0 |
| 3 | **rsqrt** (`RSQRT`) | RMSNorm `x·rsqrt(mean(x²)+ε)`; LayerNorm `1/√(var+ε)` | Wide unsigned (INT32 sum-of-squares), huge dynamic range | P0 |
| 4 | **SiLU** | SwiGLU FFN gate (LLaMA/Qwen/Mistral) `SiLU(x)·y` | Moderate fixed-point, saturates outside ≈ `[−8, 8]` | P0 |
| 5 | **GELU** | GPT/BERT-family FFN | Same as SiLU | P0 |
| 6 | **sigmoid** | Gating variants (GLU, gated attention), building block | Same, saturates outside ≈ `[−8, 8]` | P1 |
| 7 | **tanh** | GELU-tanh approximation, occasional gates, logit soft-capping (Gemma-style `tanh(x/c)·c`) | Same | P1 |
| 8 | **sin / cos** | RoPE rotary embeddings `sin(mθᵢ), cos(mθᵢ)` | Phase; range reduction is free if phase is in "turns" (mod 1 = bit mask) | P1 (see §6, host-precompute is the v1 default) |
| 9 | **log2** | Log-probs / perplexity eval, Gumbel sampling | Wide unsigned | P2 |
| 10 | **raw table read** | Legacy `TLOOKUP` semantics: arbitrary user tables, existing tests | n/a | keep |

Non-needs, checked and dismissed: temperature scaling (a multiply on logits before softmax),
ALiBi (linear bias, ALU), ReLU / ReLU² / clamping (ALU/MUL), erf standalone (only appears inside
GELU), softplus (not in modern inference paths), division beyond reciprocal-multiply (the
iterative divide unit already exists for exact integer division).

**Key observation:** every entry above is a single-variable, smooth (or piecewise-smooth)
function whose INT8-grade evaluation decomposes into the same three steps:
**range-reduce → look up a linear segment → denormalize**. That means one shared evaluator
datapath with per-function *configuration*, not per-function hardware. Adding a function later
(a new activation fad, a new gate) is a new table image + descriptor — **zero RTL change**.

## 2. Proposed architecture: unified PWL evaluator

One SFU instruction: `SFU rd, rs1, imm12` with `imm12[3:0]` = function ID selecting one of 16
host-loaded **function descriptors**. Datapath per lane:

```
        ┌────────────┐   ┌──────────────┐   ┌───────────────────┐   ┌──────────────┐
 rs1 ──▶│ PRE:        │──▶│ segment BRAM │──▶│ DSP: base+slope·f │──▶│ POST:        │──▶ rd
        │ clamp/CLZ/  │   │ (base,slope) │   │ (one DSP48)       │   │ shift/negate/│
        │ split/abs   │   │              │   │                   │   │ fixup/sat    │
        └────────────┘   └──────────────┘   └───────────────────┘   └──────────────┘
         exponent e / integer part i / sign ──────────────────────────────▲ (sideband)
```

### 2.1 PRE — range reduction (per-descriptor mode)

- **CLAMP** — saturate input to `[lo, hi]`, take top `log2(segments)` bits as segment index,
  rest as intra-segment fraction `f`. For the sigmoid family (`[−8, 8]`-ish domains).
  A descriptor **overflow-mode bit** selects what happens beyond the clamp: **flat**
  (bounded functions — tanh/sigmoid — hold the boundary value) or **linear**, where the
  *unclamped* `|x|` **is substituted for the interpolant, bypassing the table read**; the
  symmetry fixup then applies as usual, yielding `y = x` above +8 and `y = 0` below −8 for
  the GLU family — both correct limits. The substitution must use the unclamped `|x|`
  (already on the sideband): clamp-into-table followed by the `−|x|` fixup would produce
  `f(8) − |x| ≈ −(|x|−8)` on the folded negative branch, which is catastrophically wrong.
- **EXP_SPLIT** — split fixed-point input into integer part `i` (→ sideband) and fraction
  `f ∈ [0,1)` (→ table). For `EXP2`: table holds `2^f`, POST shifts by `i`.
- **CLZ_NORM** — count leading zeros, normalize mantissa `m` into `[1,2)` (shift amount `e` →
  sideband). For `RECIP` (table holds `1/m`) and `LOG2` (table holds `log2 m`, POST adds `e`).
- **CLZ_NORM_EVEN** — force the normalization shift even so `m ∈ [1,4)`; then
  `rsqrt(m·2^{2k}) = table(m)·2^{−k}` and POST shifts by exactly `e/2` — **no odd/even
  correction multiply**, the classic rsqrt headache dissolved by widening the table domain.
- **WRAP** — mask the phase to one turn (free), fold by quarter-wave symmetry (two muxes + a
  conditional negate). For `SIN`/`COS` (cos = sin phase-shifted by ¼ turn in PRE).
- **RAW** — bypass everything: `addr = rs1 + imm12`, entry returned verbatim. Legacy `TLOOKUP`.

Symmetry folding (also PRE, on the sign): **ODD** (`f(−x) = −f(x)`: tanh, sin), and **GLU**
(`f(−x) = f(x) − x`, which *both* GELU and SiLU satisfy exactly since `σ(x)+σ(−x)=1` and
`Φ(x)+Φ(−x)=1`) — fold to `|x|`, POST applies the identity. Each halves the stored domain,
i.e. doubles effective resolution for free. All of this is LUT logic: a CLZ, a barrel shifter,
comparators, muxes.

### 2.2 Segment table — the BRAM

- Entries are **(base, slope) pairs packed in one 32-bit word** (16b base, 16b slope), so the
  interpolation needs **one read**, not two, and slope precomputation moves to table generation.
- Default **1024 entries × 32b = one RAMB36 in true-dual-port mode** → 2 lanes/cycle, exactly
  the current TLOOKUP BRAM footprint and port discipline. Host-loaded via the existing 32-bit
  DMA path, **unchanged in width and mechanism**.
- Budget — **table images are per-workload**, not a fixed universal layout. Descriptors bind
  function IDs to whatever regions the loaded image defines, and no real workload needs all
  nine functions resident: a LLaMA-class image (EXP2NEG/RECIP/RSQRT/SILU at 128 segments each,
  SIN and LOG2 at 64) uses 640 entries leaving **384 spare for RAW/user tables**; a GPT-class
  image (GELU+TANH instead of SILU+SIN) uses 704. The all-nine bringup image fills 1024
  exactly and has no RAW room — it is a test artifact, not the deployment story. This is also
  the §5 fallback lever: segment reallocation happens per-image at tablegen time.
  `lookup_table_entries` stays parameterizable for bigger mixes.
- The 16 **function descriptors** (~32b each: PRE mode, symmetry, overflow mode, input
  Q-format, output Q-format, clamp bounds code, table base, log2 segments, POST mode) live in
  LUTRAM, written by the same DMA stream: the host image is 1040 words, **words [0..1023] are
  the table BRAM and words [1024..1039] route to the descriptor LUTRAM** — beyond the table
  address space, a pure decode question that shrinks nothing. One loading mechanism, one host
  artifact (tables + descriptors generated together by the tablegen tool).

### 2.3 Interpolate — the DSP

`result = base + slope × f` is precisely one **DSP48 `P = C + A×B`** per lane: `f` (≤16b
unsigned) × slope (16b signed) + base (aligned into the 48-bit post-adder). Fully pipelined,
one result/cycle/lane. **Alignment is a fixed convention, not a per-descriptor shift**: slope
is stored in base-LSBs-per-segment, `f` is left-aligned to Q0.16 (zero-padded LSBs when the
PRE mode yields fewer fraction bits), and the datapath computes
`(base << 16) + slope·f16 + 2^15) >> 16` — the rounding half OR'd into the zero low bits of
`base << 16`, a free operand fold. Tablegen guarantees the slope scaling; no alignment field
exists in the descriptor. (This fixed-shift form is provably bit-identical to the variable-FW
form in the accuracy model, since `⌊a/b⌋ = ⌊2^k a / 2^k b⌋`.) This 32b-entry ↔ single-DSP pairing is the canonical FPGA function-
evaluator idiom and is the reason for the 16/16 entry split. (Fallback if the accuracy model
demands it: 36b entries — 18b/18b, still one DSP, still one BRAM36 — at the cost of a packing
step in the host image. Not expected to be needed; see §5.)

### 2.4 POST — denormalize

Barrel shift by the sideband (`>> i` for EXP2NEG, `>> e` for RECIP, `>> e/2` for RSQRT),
integer add of `e` for LOG2, conditional negate (ODD), conditional `− |x|` fixup (GLU),
saturate to the descriptor's output format. LUT logic, one stage.

One additional POST mode, **NORM_PACK**: skip the barrel shift and pack
`rd = (e << 16) | mantissa` instead (the exponent is already on the sideband — this is pure
wiring, the cheapest mode in the unit). It exists because a fixed-point output *format*
destroys precision the *table* delivered whenever the shift is deep: a Q0.31 reciprocal of a
sum `s ≈ 2^e` retains only `31 − e` significant bits — ~4 bits for a flat 4K-row softmax
denominator — and since every element of a softmax row shares that reciprocal, the loss is a
**row-wide scale error** (measured: up to 3.1%) that per-element and KL metrics cannot see.
`RECIP_NORM` (same table region as `RECIP`, one descriptor) returns mantissa + exponent and
the consumer applies the shift after its multiply, preserving the full ~16-bit relative
precision at any input magnitude (measured: ≤ 3e-5).

### 2.5 Per-function configuration (LOCKED by the Phase-A accuracy model —
see `warmly-saturating-otter-accuracy.md` for the numbers and rationale)

| Fn ID | PRE | Table domain | Segs | Input fmt | Output fmt |
|-------|-----|--------------|------|-----------|------------|
| 0 `RAW` | bypass | n/a | n/a | address | raw 32b |
| 1 `EXP2NEG` (`y=2^-u`) | EXP_SPLIT on unsigned `u=−x` | `2^-f`, `f∈[0,1)` | 128 | **u16 U5.11**, domain `[0,32)` | Q0.16 `>> i` (rounds; underflows to true 0) |
| 2 `RECIP` | CLZ_NORM (+ODD for signed) | `1/m`, `m∈[1,2)` | 128 | U/S 32 (`≥1`) | Q0.31 (only `31−e` significant bits — `RECIP_NORM` is the standard softmax-epilog path: captured real attention rows have mid-octave sums ~⅓ of the time, up to 5% row-scale error on this fixed format) |
| 3 `RSQRT` | CLZ_NORM_EVEN | `m^{−½}`, `m∈[1,4)` as two **per-octave** 64-seg halves, selected by the mantissa MSB (`[1,2)` at `h=1/64`, `[2,4)` at `h=1/32`) | 128 | U32 (`≥1`) | Q0.31 |
| 11 `RECIP_NORM` | CLZ_NORM (same table region as `RECIP`) | `1/m`, `m∈[1,2)` | 0 (shared) | U32 (`≥1`) | `(e<<16) \| mant` Q0.16 — full relative precision at any magnitude |
| 4 `SILU` | CLAMP ±8, GLU fold, **linear overflow** (`y=x` above +8) | `[0,8)` | 128 | S Q4.11 | S Q4.11 |
| 5 `GELU` | CLAMP ±8, GLU fold, linear overflow | `[0,8)` | 128 | S Q4.11 | S Q4.11 |
| 6 `SIGMOID` | CLAMP ±8, fold `1−y`, flat overflow | `[0,8)` | 128 | S Q4.11 | Q0.15 |
| 7 `TANH` | CLAMP ±8, ODD fold, flat overflow | `[0,8)` | 128 | S Q4.11 | S Q1.14 |
| 8 `LOG2` | CLZ_NORM | `log2 m`, `m∈[1,2)` | 64 | U32 | U Q5.16 |
| 9/10 `SIN`/`COS` | WRAP + quarter fold | `[0,¼)` turn | 64 | Q0.16 turns | S Q1.14 |

Datapath consequences from Phase A and its review: the EXP_SPLIT PRE mode operates on an
**unsigned magnitude** (a signed clamp at the domain edge fabricates tail
probability mass — measured, see accuracy doc finding 1); CLAMP-mode
descriptors carry an **overflow-mode bit** (flat, vs linear which substitutes the unclamped
`|x|` for the interpolant — see §2.1) because SiLU/GELU approach `x`, not a constant, above
the clamp; and RECIP exists in both fixed-point and NORM_PACK flavors (§2.4).

Two caveats for kernel authors: **output formats are placement, not precision claims** —
with 16-bit table entries everything downstream carries ~16 significant bits at best, and a
"Q0.31" reciprocal of a large input carries far fewer (§2.4). And Q0.16 cannot represent 1.0
exactly: `EXP2NEG(0)`, `RECIP(1)`, `RSQRT(1)` all saturate to `65535` (−1.5e-5, negligible,
but the golden model encodes the saturation explicitly so RTL matches bit-for-bit).

Input formats are per-descriptor, so "wider fixed-point inputs" falls out naturally: the
sigmoid family takes S16-grade fixed point (post-requant activations), while RECIP/RSQRT take
**raw INT32 accumulators** — no pre-scaling software, CLZ normalization absorbs the full
dynamic range with constant *relative* error, which is exactly what norm denominators need.

### 2.6 Worked kernel flows (function-set validation)

- **Softmax row:** max-reduce (ALU+SMEM) → `x−max`, requant ×log2e (MUL/ALU) → `EXP2` →
  sum-reduce → `RECIP(sum)` → per-element multiply, requant to INT8. One SFU op per element
  plus one per row; today this is 2 TLOOKUPs + ~8 ALU/MUL ops per element *plus* a divide or
  long reciprocal sequence per row.
- **RMSNorm:** sum of squares (MUL/tensor) → `RSQRT(sum)` directly on the INT32 accumulator →
  broadcast multiply, requant. The ε-add is one ALU op pre-SFU.
- **SwiGLU FFN:** gate matmul → requant → `SILU` (one op/element) → multiply with up-projection
  → requant → down matmul.
- **RoPE:** either host-precomputed sin/cos vectors streamed from DRAM (v1 default, §6) or
  `SIN`/`COS` on `m·θᵢ` computed in Q0.16 turns (one MUL + free mask).

## 3. Throughput and lane count

Elementwise-nonlinearity work per token is small relative to matmul: for a SwiGLU FFN,
SiLU evals = `d_ffn` vs `3·d·d_ffn` MACs, so at 2 SFU lanes/cycle vs 256 MAC/cycle the SFU
costs `128/(3d)` of the matmul time — **~4% at d = 1024**. Softmax exp is similarly dominated
by the `QKᵀ`/`PV` matmuls. So:

- **Default `num_sfu_lanes = 2`** (one TDP BRAM36, two DSPs) — same occupancy shape as today,
  ~5× fewer instructions per element, and the ALU/MUL slots freed matter as much as SFU
  throughput itself.
- **Parameterizable** like `num_multiply_lanes`: each +2 lanes = one more BRAM36 replica + two
  DSPs (tables are read-only at runtime, replication is trivial). 4 lanes ≈ 9-cycle issue if a
  workload ever proves SFU-bound.
- Warp latency: `ceil(32/lanes)` issue + pipeline drain ≈ **16 + 5 = 21 cycles** at 2 lanes
  (vs 17 today for a *single raw read* — but one SFU op replaces two TLOOKUPs plus the software
  sequence, so per-element latency and occupancy both drop well over 2×).

## 4. FPGA mapping summary

Pipeline (per lane pair, ~5 stages, all standard timing-friendly structures):

| Stage | Work | Resource |
|-------|------|----------|
| S0 | descriptor read (LUTRAM), PRE: clamp/CLZ/split/fold | LUTs (CLZ + barrel shift + compare) |
| S1 | BRAM address presented | RAMB36 port |
| S2 | BRAM data out (registered) | RAMB36 |
| S3 | DSP multiply (M register) | DSP48 ×1/lane |
| S4 | DSP post-add (P register) + POST shift/negate/fixup/saturate | DSP48 + LUTs |

Budget at 2 lanes: **1× RAMB36 + 2× DSP48 + O(500) LUTs + 16×32b LUTRAM ×2** — comparable to
today's TLOOKUP unit plus two DSPs. No associative structures, no multi-ported RAMs, no
data-dependent latency; every stage registers forward. Sideband (`e`/`i`/sign/`|x|`) rides
alongside the BRAM/DSP pipeline in fabric registers. The GLU fixup (`− |x|`) needs `|x|`
carried to S4 — a 16-bit sideband register chain, cheap.

Rejected alternatives, for the record:
- **CORDIC** — multiplier-free but long-latency, one algorithm per function family, and we have
  DSPs to spare; wrong trade on an FPGA with a DSP-rich fabric.
- **Piecewise-quadratic** — 2 DSPs/lane and wider entries; only warranted if Phase A shows PWL
  failing an accuracy target, which the §5 estimates make very unlikely at INT8. Held as the
  designed-in fallback (descriptor mode bit reserved).
- **Pure-software integer algorithms** (I-BERT-style i-exp/i-sqrt) — zero hardware but
  20–50 instructions/element; exactly the underbaked status quo, worse.
- **Dedicated per-function units** — resource multiplication for functions that share 90% of
  their datapath; the descriptor RAM is the right generalization.

## 5. Accuracy headroom (back-of-envelope; Phase A verifies bit-exactly)

PWL max error ≈ `h²·max|f″|/8` over segment width `h`:

| Function | Domain, 128 segs | max\|f″\| | Max abs error | vs INT8 LSB (≈8e-3) |
|----------|------------------|-----------|---------------|---------------------|
| `2^f` on `[0,1)` | h = 1/128 | 0.96 | ~7e-6 | ~1000× margin |
| `1/m` on `[1,2)` | h = 1/128 | 2.0 | ~1.5e-5 rel | ~500× |
| `m^{−½}` on `[1,4)` | h = 3/128 | 0.75 | ~5e-5 | ~150× |
| tanh on `[0,8]`, 64 segs | h = 1/8 | 0.77 | ~1.5e-3 | ~5× |

Conclusion: 32-bit (16/16) entries and 64–128 segments clear INT8 requirements with margin;
16-bit slope/base quantization (~3e-5 granularity) — not segment count — will be the binding
constraint, which is what the Python model must confirm. If a function comes up short, the
first lever is segment reallocation within the 1024-entry budget, then 36b entries, then PWQ.

## 6. Decision points (recommendations in bold)

1. **Lanes:** **default 2, parameterize as `num_sfu_lanes`** (§3).
2. **Entry format:** **32b = 16b base + 16b slope**, keeping the host DMA image plain 32-bit
   words; 36b is the designed fallback if Phase A objects.
3. **Legacy `TLOOKUP`:** **keep**, as function ID 0 / RAW mode under the same unit — existing
   tests and arbitrary user tables keep working; migration is additive.
4. **Encoding:** **stay in `custom-1`: `funct3 = 0` remains raw `TLOOKUP`; `funct3 = 1` is
   `SFU rd, rs1, imm12` with `imm12[3:0]` = function ID**, upper imm bits reserved-zero.
   Alternative (rejected): overload imm ranges on funct3 = 0 — fragile, aliases with real
   offsets.
5. **RoPE:** **host-precomputed sin/cos vectors in v1**; `SIN`/`COS` descriptors + tables are
   reserved and cost zero extra hardware (WRAP/fold modes exist for them), so a kernel can opt
   in whenever the bandwidth trade favors it.
6. **Descriptor loading:** **reserved tail of the table DMA image** (single load mechanism, one
   generated artifact); CSR-based descriptor writes are the fallback if the DMA-window decode
   proves awkward.
7. **Unit naming:** rename `TLookupUnit` → `SfuUnit` (`ExecUnit::SFU`), with `TLOOKUP` decoding
   to it — worth doing in the rework since the spec's Phase-1 exclusion line "SFU replaced by
   lookup tables" is being retired.

## 7. Timing-model integration sketch (post-plan work, listed for shape only)

The structural shape of `TLookupUnit` survives intact: single busy slot, fixed occupancy,
single-entry writeback buffer, same scheduler discipline. Changes are parametric, not
architectural — which is the point of designing the hardware first:

- Occupancy becomes runtime `ceil(WARP_SIZE / num_sfu_lanes) + SFU_PIPE_DEPTH`, entering the
  scheduler's `unit_busy_[]` countdown the same way `MULTIPLY`'s runtime spacing does (§4.3).
- Decode: new `funct3 = 1` row in `custom-1`; functional model gains the bit-exact evaluator
  (shared with / generated against the Python model).
- Stats/trace: `tlookup_stats` generalizes to per-function-ID counters (trigger:
  `trace_and_perf_counters.md`).
- Spec §2.3 rewritten in place; §4.3/§4.6 unit tables, §9.2, and the §10 exclusion row updated.

## 8. Phasing

- **A — Accuracy model (Python).** `tools/sfu_tablegen.py`: bit-exact evaluator + table/
  descriptor image generator + error sweeps (per-function max/RMS error vs fp64 over workload-
  shaped input distributions; softmax-KL and per-layer SQNR proxies). Locks formats, segment
  counts, entry width. This tool then *is* the host-side table generator — the model and the
  production artifact are the same code, so they cannot drift.
- **B — Spec + ISA.** Rewrite §2.3 as above; encoding, descriptor field layout, unit tables.
- **C — Functional model.** Evaluator in `functional_model.cpp`, validated bit-for-bit against A.
- **D — Timing model.** `SfuUnit` per §7; scheduler/decoder/stats plumbing; targeted Catch2
  tests (occupancy, busy spacing, x0 guard, writeback-stall hold — mirror the existing
  TLOOKUP tests).
- **E — kernel_cc.** `gpu_exp2/gpu_recip/gpu_rsqrt/gpu_silu/gpu_gelu/...` intrinsics in
  `gpu.h`; softmax + RMSNorm synthetic kernels as the demonstration benches.
- **F — Validation.** Regression + `bench_compare.py` A/B; before/after instruction-count and
  cycle numbers for the softmax/RMSNorm benches feed the spec's §9.2 rewrite.
