# Plan: Kill the Round-Loop Arena Reloads, Then Full-Line A Staging — Closing the Stage-2 Gate Misses

**Follow-up to** `boldly-rebasing-heron.md` (see its STATUS block). Scoped replacement for
that plan's Stage 3. **Rewritten 2026-07-21 after the final-pass audit refuted this
document's first diagnosis** — the original version attributed the DRAM excess to A-stream
half-line re-fetch and would have failed its own acceptance gates. The corrected mechanism
and the two-step attack are below; the history is kept deliberately, as a caution about
confounded isolation experiments.

## Problem — the corrected mechanism (audit-verified)

Stage 2's 64×128 re-tile left the prefill (128×768×768, DRAMSim3) at cycles 443,045 /
MAC/cyc 170.4 / DRAM 4.41 MB / AI 17.1 — passing the cycle and (barely, layout-sensitively)
the MAC/cyc lines, missing DRAM (≤4.2) and AI (≥18).

**The A stream is clean.** Each hot-path A pass loads two 64-B row segments, each inside
one 128-B line: exactly 2 lines/pass, 64 A lines/round — precisely the `w_A=2` model. The
coalescer issues one request per unique line; nothing can inflate an A pass.

**The excess is spill-arena reloads in the executed round loop.** The final assembly
(`..._kernel_matmul_shared_kernel.div.s`) shows **7 tp-relative arena loads per warp per
round** — `lw 0/128(tp)` and `lw 384/512/640/768/896(tp)` — round-loop-invariant lane
swizzle bases that the Stage-2 fix loop *hoisted into interleaved stack slots*. Each slot
is its own 128-B line, and the 4 KB / 32-set direct-mapped L1 is swept by the ~128-line
staging working set every round, so these reloads miss essentially every time:
7 × 8 warps ≈ **56 excess DRAM lines/round** — the measured ~58.

Read ledger for the prefill (measured 30,612 reads / 3,864 writes = 4.41 MB):

```
staging streams (A 64 + B 64) × 144 rounds   18,432 lines   2.36 MB
arena reloads   ~56 × 144                     ~8,064 lines   1.03 MB   ← the defect
C write-allocate reads                         3,072 lines   0.39 MB
per-tile reloads / frame / misc               ~1,044 lines   0.13 MB
C write-through + arena/frame stores           3,864 lines   0.49 MB
```

**How the first diagnosis went wrong (kept for the record):** the isolation experiment
compared nw=8 vs nw=4 and saw the excess halve, concluding "scales only with A passes."
But A passes, warp count, and per-warp arena reloads all halve together between those two
configs — the experiment could only rule out B. The "half-line partner re-fetched after
eviction" story described the *modeled* `w_A=2` cost, not the excess on top of it. The
fix-loop's own report claimed the hot loop was spill-free; it had checked `(sp)` accesses
but the interleave pass had rewritten the survivors to `(tp)`.

## Fix 1 (primary): eliminate the per-round arena reloads

The 7 reloaded values are derivable from `lane_id`/`warp_id` CSRs and loop-invariant
geometry. Recompute them at each use (or each round) instead of loading them: a CSR read
plus 2–4 ALU ops per value per round is a few thousand cheap, fully-pipelined instructions
per run, versus ~8,064 warp-stalling DRAM misses. This *inverts* the fix-loop's
hoist-to-memory decision — that hoist was correct reasoning at register level (the
allocator is at equilibrium; pinning more registers measurably increased spills) but a
pessimization at memory level once the slots' miss rate is ~100%. Recomputation spends
neither a register (values are consumed immediately) nor a memory slot.

Expected: DRAM 4.41 → **≈ 3.4 MB**, AI ≈ 22, K-sweep slope 183 → ≈ 128 lines/round, and
a cycle reduction of whatever fraction of the ~8k misses was not hidden (each is a
serialized round-entry stall today).

## Fix 2 (secondary, gated on Fix 1's re-measurement): full-line A staging, `w_A → 1`

Stage A in full 128-B lines (128 K-cols) once per *two* compute rounds; B keeps per-round
cadence. Removes the modeled A waste: −32 lines/round → **≈ 2.8 MB, AI ≈ 27**, slope ≈ 96.
Constraints discovered in Stage 2 still bind:

1. **SMEM becomes exactly full** (A 8,192 + B 8,192 per parity, ×2 = 32,768 B): zero slack.
   Note this forecloses any spill-to-SMEM alternative for Fix 1 — do Fix 1 first and
   register-free, as specified above.
2. **Decoupled parities**: A flips per 128-col super-strip, B per round; the single
   `cur = stride - cur` ping-pong dies. No second barrier per round (it would give back
   the `twait_stall ≈ 0` win).
3. **K = 64 minimum shape**: keep a K_s=64 fallback path for `K % 128 != 0` (5 KB IMEM
   headroom available) or tighten the constraint — needs a decision at implementation.
4. **Allocator equilibrium**: the cadence change must not add live state to the round loop.
5. **Do not disturb**: line-wide B fetch, 2×4 grid / 32×32 sub-tiles / TMEMBASE bases,
   census invariants (TMEMZ 32 / TMEMRD 32 / TMEMBASE 8), `REQUIRE_SPILL_INTERLEAVE`.

## Acceptance gates (DRAMSim3 prefill; baseline = Stage-2 final: 445,501 cyc / 4.41 MB / 17.1 / 169.5)

After Fix 1 (checkpoint — re-measure and re-confirm Fix 2 is still worth it):

| Metric | Target | Fail if |
|---|---|---|
| DRAM bytes | ≤ 3.5 MB | > 3.9 MB |
| K-sweep slope (one tile, K=384…768) | ≤ 135 lines/round | > 150 |
| Executed round loop `(tp)` loads | 0 | any |
| Cycles | ≤ 440,000 | > 450,000 |

After Fix 2 (plan complete):

| Metric | Target | Fail if |
|---|---|---|
| DRAM bytes | **≤ 3.0 MB** | > 3.4 MB |
| AI | **≥ 24** | < 21 |
| Cycles | **≤ 430,000** | > 450,000 |
| MAC/cyc | **≥ 175** | < 170 |
| K-sweep slope | **≤ 105** | > 120 |
| Census / spill bails / scatter | invariants, 0, 0 | any |

Plus, at each step: 67/67 regression, bit-exact at all supported shapes, cycle-identical
on the other 14 benches, A/B via `bench_compare.py` (delete `tools/.bench_history.db`
first).

## Out of scope

- SMEM 64 KB / TMEM 512 rows — only if still memory-bound after both fixes (predicted: no).
- `TWAIT imm>0` (`wait_group`) — next after this; re-measure array idle first.
- MSHRs 4 → 16 — expected to stay retired.
- Spill-interleave-pass changes (e.g., L1-bypass for arena lines) — a plausible alternative
  to Fix 1 but a toolchain/memory-system change; revisit only if recomputation proves
  insufficient.
