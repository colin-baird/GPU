# Design study: hiding the fused-epilog work — warp specialization vs TMEMST

**Status: STUDY COMPLETE (2026-07-24). Decision requested — both remaining
options are hardware changes or major rewrites; no code change made here.**

Follow-up to `keenly-fusing-swift.md`, which fused the GPT-2 requant/GELU/
residual epilogs into `matmul_shared`'s writeback (prefill 58.81M → 54.30M
fixed / 61.83M → 55.65M dramsim3) and found the wall: **TMEMRD's
auto-interlock (spec §4.8, ineligible while the warp's outstanding-tensor
counter is nonzero) forbids a warp from overlapping its epilog readback with
its own TMMA streaming**, so the fused epilog still serializes at tile
boundaries with the array idle. This study quantifies the two escape paths
with fresh measurements and recommends one.

## 1. The prize, measured exactly (real weights, 8 warps, fixed)

Per-layer fused stages vs their plain-matmul core and the per-stage epilog
instruction stream (`GPT2_STAGE_CYCLES=1` on the real run; plain numbers from
`matmul_shared_cc_bench --json` at the real shapes):

| stage | fused cyc | plain matmul cyc (issued, idle slots) | epilog instr | epilog fits idle? |
|---|---|---|---|---|
| qkv (64x2304x768) | 611,338 | 487,626 (342,822 / 136,344) | 124,088 | YES |
| proj (64x768x768) | 283,965 | 165,192 (115,591 / 46,702) | 114,151 | NO (+67k) |
| fc1 (64x3072x768) | 1,097,416 | 651,747 (456,438 / 184,049) | 437,335 | NO (+253k) |
| fc2 (64x768x3072) | 733,924 | 615,680 (431,812 / 173,251) | 114,153 | YES |

Unit occupancies all fit under the matmul duration (fc1 epilog: MUL 224k,
SFU 129k, both < 652k), so **the binding resource under perfect overlap is
the single-issue front end, per stage**. Perfect-overlap floor =
max(plain-matmul cycles, plain-issued + epilog instructions):

| stage | floor | save vs today |
|---|---|---|
| qkv | 487,626 (array-bound) | 123,712 |
| proj | 229,742 (ISSUE-bound) | 54,223 |
| fc1 | 893,773 (ISSUE-bound) | 203,643 |
| fc2 | 615,680 (array-bound) | 118,244 |

**Ideal-overlap prize ≈ 500k/layer ≈ 6.0M cycles → prefill 54.30M → ~48.3M
(fixed), a further 1.12×; 1.22× cumulative over the pre-fusion baseline.**
Realistically ~5–5.5M (scheduling imperfection). proj and especially fc1 are
capped by issue bandwidth, NOT by the interlock — no overlap mechanism can
beat 894k on fc1 with a 1-wide issue stage.

## 2. Option A — warp specialization (software only): DOMINATED, rejected

Design: split the 8 warps into 4 compute (double-buffered TMEM: 4 × 32 rows
× 2 phases = 256 rows exactly) + 4 epilog warps whose tensor counters stay 0
(TMEMRD issues freely; they read producer regions via TMEMBASE literal arms,
which exist for every multiple of 32). All 8 warps share cooperative staging;
epilog warps drain phase P of tile t during tile t+1's rounds; barrier counts
match because both roles execute the same per-round skeleton.

Measured feasibility inputs:
- 4 warps alone sustain **185–188 MAC/cyc (vs 232 at 8)** on the real shapes
  — the 32×128 tile at m_bands=1 doubles rounds while per-round staging
  stays constant. With 8-warp staging help the compute side improves, but the
  MT16-at-8-warps measurement (**155 MAC/cyc** at M=64 shapes, same 32×128
  tile) brackets how staging/issue-bound the halved-tile geometry gets.
  Optimistic estimate ~200 MAC/cyc → qkv 488k→~565k, fc2 616k→~715k where
  array-bound.
- The issue floors of §1 are GLOBAL (one issue port, whoever's warp it is) —
  Option A obeys the same proj/fc1 caps.

Net: per-layer ≈ 230k + 894k + 565k + 715k ≈ 2.40M vs today's 2.73M —
**saves only ~4M total**, while carrying the highest software risk in the
repo: a structural rewrite of the register-fragile `matmul_shared` (dual-role
code paths near the 2048-instr IMEM limit, barrier-count symmetry, TMEM
ping-pong addressing) and a 42.7 → 25.6 AI drop (more DRAM traffic on the
honest backend). Strictly worse than Option B on every axis except "no
hardware change". **Rejected.**

## 3. Option B — TMEMST (hardware assist): RECOMMENDED, with scope caveats

**ISA:** `TMEMST rs1, imm12` — TMEM row (tmem_base-relative imm12, wrap-once
-then-clamp like every TMEM op) burst-copied to SMEM at byte address rs1.
Clean encoding slot: custom-3 `funct3 0x3` (store-shaped opcode space next to
SHST; currently reserved-illegal), the exact dual of TMEMLD (custom-2 0x3).

**Semantics that make it work with zero new sync machinery:** TMEMST issues
into the orchestrator FIFO (program-ordered with TMMA/TMEMZ/TMEMLD) and
counts in the warp's outstanding counter. The software pattern is then:

```
round loop of tile t+1 (first round issued)     ; array streaming
TMEMST x32 of tile t's rows -> SMEM scratch      ; queued BEHIND tile t's
                                                 ;   final batch, BEFORE
                                                 ;   later t+1 batches
...
gpu_twait_group(k) in the existing round cadence ; retires the TMEMSTs
SHLD + requant + store from SMEM scratch         ; NO interlock — plain SMEM
                                                 ;   reads overlap streaming
```

The existing `twait_group` thresholds already order this correctly; no new
barrier or flag machinery.

**§3b — Why the SMEM bounce is load-bearing (vs relaxing the TMEMRD
interlock / "better barriers").** The obvious-looking alternative — read
TMEM straight into registers by relaxing TMEMRD's counter==0 gate to a
TWAIT-style threshold (or a `TMEMRD.NC` variant ordered by an explicit
TWAIT) — fails on TMEM **capacity**, not on synchronization. A register-
direct epilog consumes tile t's rows gradually across tile t+1's rounds, so
those rows must stay VALID all that time → tile t and t+1 need disjoint TMEM
→ ping-pong → half-size tiles. That geometry is measured: the 32×128 tile
runs at **155 MAC/cyc vs 232** (MT16-at-8-warps on the real shapes, +49% on
qkv) because rounds double against constant per-round staging — a penalty
LARGER than the entire epilog prize (+239k vs +124k on qkv). TMEMST avoids
the ping-pong entirely because the copy-out happens IN FIFO ORDER at full
geometry: the warp queues `[tile-t final TMMAs][TMEMST ×32][TMEMZ ×32]
[tile-t+1 round-0 TMMAs]` and the orchestrator retires them in sequence —
each row is drained to SMEM before the TMEMZ that recycles it, while the
SMEM copy has no ordering relationship with TMEM at all and can be consumed
whenever. The bounce through SMEM is not overhead — it is the mechanism
that decouples accumulator lifetime from TMEM occupancy. (Better/subset
BARRIERs don't bear on this either: the hazard is per-warp FIFO ordering
against the warp's own TMEMZ/TMMA stream; no cross-warp sync is involved in
the epilog, since each warp reads only its own sub-tile rows.)

**Hardware requirements (all modest, geometry-rule estimates):**
1. Orchestrator drain engine that services TMEMST **concurrently** with TMMA
   streaming of later FIFO entries (ordering is safe: a TMEMST reads rows
   written by earlier-in-FIFO TMMAs only). TMEM's M10K banks are already
   true-dual-port (per `fpga_resource_budget.md`); a row spans the 32 banks
   one word each, so a burst is ~1–2 cycles/row on the second port —
   negligible array interference. A serial (non-concurrent) implementation
   would instead cost ~2k cycles/tile and eat a third of the prize — the
   concurrency is load-bearing, put it in the spec if adopted.
2. SMEM write-port arbitration for the burst vs SHST (idle-slot stealing is
   plenty: staging writes are ~16 words/warp/round).
3. **SMEM scratch: 4 KB/warp = 32 KB total.** All 32 of a warp's rows must
   be TMEMST-drained before the next tile's TMEMZs (FIFO order, see §3b) and
   are consumed gradually across the next tile's rounds, so the full
   sub-tile must be resident at once — chunking below 32 rows is impossible
   without re-splitting the tile. SMEM is exactly full at 32 KB and banks
   are one-M10K-deep (256 words), so deepening every bank by one block —
   **+32 M10K** — buys exactly +1 KB/bank = **+32 KB**, precisely the
   scratch needed (running audit ≈188→220 of 557, ~40%; worst-case caveat
   ≈314, ~56% — fits). No free carve exists: the would-be-dead B parity at
   tile end is still being read by the in-flight final batch, and the
   continuity parities are taken by cross-tile staging.
4. Functional + timing model, decoder, an intrinsic, spec §2.2/§4.6.1/§7
   edits, divergence-pass op table entry.

**Gain: ~5–6M cycles (54.30M → ~48.5M fixed, 1.12×; 1.21× cumulative).**
Secondary uses: the attention kernel's two TMEM→SMEM copy phases (5a/7a) and
the decode step's readbacks get the same treatment (small, <0.5M).

## 4. The uncomfortable finding: dual-issue is the bigger lever

§1 shows fc1/proj are issue-floor-bound even with a perfect TMEMST. The same
1-wide front end is why attention runs at 0.83 IPC-of-peak and LN at 0.93 —
the entire non-tensor 46% of the run is issue-serialized. First-order stack
(fixed backend, cumulative over the 58.81M pre-fusion baseline):

Per-stage dual-issue floors (new floor = max(instr/2, unit occupancy, array
time); measured unit occupancies in parens):

| stage | today | 2-wide floor | binder after dual-issue |
|---|---|---|---|
| LN (per launch) | 136.3k | ~78k | **4-lane MUL** (51% busy = 70k) |
| attention (per head) | 70.5k | ~44k | reduction/barrier latency chains |
| qkv epilog segment | 124k | ~82k | **MUL** (83k busy) |
| fc1 gelu segment | 446k | ~222k | **MUL** (224k) over SFU (129k) |
| proj resid segment | 119k | ~83k | **MUL** (83k) |
| fc2 resid segment | 118k | ~118k (no gain) | **MUL-bound already** (121k) |

| configuration | prefill est. | cumulative |
|---|---|---|
| today (fused + MT16 lm_head) | 54.30M (measured) | 1.083× |
| + TMEMST alone | ~48.5M | ~1.21× |
| + dual-issue alone (no TMEMST) | ~46.4M | ~1.27× |
| + both | ~40.3M | ~1.46× |

(The dual-issue-alone number is lower than a naive instr/2 estimate because
the 4-lane MUL becomes the binding resource in LN and the resid epilogs the
moment issue stops being the wall — the old "wider MUL" pause-point-#2 lever
re-enters immediately AFTER a dual-issue front end. A second scheduler port
also multiplies decode, where 95% of the step is matmul-shaped work with the
same epilog/issue structure.)

## 5. Recommendation

1. **Do not build warp specialization** — dominated on gain, risk, and AI.
2. **Adopt TMEMST** if a hardware change is acceptable: small, spec-clean,
   the concurrency requirement stated above, +32 M10K, ~1.21× cumulative.
   It also permanently retires the pause-point-#1 question.
3. **Evaluate a dual-issue front end alongside it** — it is the larger and
   more general lever (attention, LN, decode all benefit) and changes the
   TMEMST payoff arithmetic (together ~1.5× cumulative). If only ONE
   hardware change is on the table, dual-issue delivers more than TMEMST.
4. Software-only ceiling is exhausted: without hardware, the remaining moves
   are algorithmic (attention softmax restructure) — different study.
