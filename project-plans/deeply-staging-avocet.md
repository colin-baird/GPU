# Overlap operand staging with compute: one more pipeline stage in the matmul round loop (`deeply-staging-avocet`)

> **Status: handoff doc, not a fleshed-out plan.** The diagnosis is measured and
> settled; the design work is not started. A new agent should treat § Diagnosis
> as established fact, § The proposed change as a *hypothesis with a correctness
> obligation*, and § Open questions as the first thing to resolve.

**Thesis.** The GPT-2 decode matmul (`matmul_shared_mt16`, 87.5% of the DDR3
batch-1 decode step) runs its operand fetcher in bursts separated by dead time,
because every round of the K-loop fully drains the copy engine before the
all-warp visibility barrier. Removing that serialization — enqueue round r+2's
descriptors *before* waiting on r+1, via the `gpu_cp_wait_group` idiom
`gpu.h` already documents — should take the kernel from 13,570,567 cycles to
approximately **8.82 M, a 1.54× win** on the dominant kernel of the decode step,
with no scratchpad growth and no ISA change.

## Diagnosis (measured 2026-08-02; full record in `resources/project_status.md`)

The fetcher's problem is **burstiness**, and three other candidates are ruled
out. `copy_inflight_histogram` on the real kernel is sharply bimodal — **41% of
cycles with nothing in flight, 34% at the full budget of 8** — where an isolated
copy-engine probe at the same stride and budget (`tests/copy_bw_cc`) is 5% idle
/ 58% full. Mean occupancy *while non-zero* is 6.43 in the kernel vs ~6.9 in the
probe: while it runs, the kernel's fetcher is nearly as saturated as a fetcher
with nothing else to do. Essentially the whole deficit is the dead time —
`11.12 / (1 − 0.41) = 18.8 B/cyc` lands at the probe's supply ceiling.

Exonerated, so do not spend effort here:

- **Access pattern.** Descriptors are 16 rows × 128 contiguous bytes at stride
  `k` (A) or `n` (B) — 768–3072 B at decode shapes. The probe reaches 17.65
  B/cyc (83% of peak) on that exact geometry. Strided-ness costs ~4 points.
- **Stores.** Reads lose 3.0% at a 4.9% write share; the kernel's own share is
  5.7%. A ~50/50 mix *raises* total bandwidth to 91.9% of peak vs 86.6% for
  pure reads — DRAM handles the mix better than a pure read stream.
- **Outstanding-read depth.** Saturation is at 2–4 lines; the default budget is
  8. Beyond saturation extra depth is neutral at best and negative at mid
  strides (stride 2048 loses 11% going 4 → 16).

**Ceiling, derived statically.** Array floor is 16 cycles/`TMMA` × 482,688 =
7,723,008 cycles; the same launches read 312.6 B/`TMMA`. Keeping the array 100%
fed therefore needs 19.54 B/cyc against a measured achievable 17.1 — **full
occupancy is arithmetically impossible on this DRAM**. The reachable target is a
100%-busy fetcher:

| | cycles | array occupancy |
|---|---|---|
| Today (DDR3, bursty) | 13,570,567 | 63.4% |
| **Target: fetcher 100% busy** | **~8,824,410** | **87.5%** |
| Fixed-latency backend (measured) | 8,719,471 | 93.6% |
| Array floor (infinite bandwidth) | 7,723,008 | 100% |

The target sits **within 1.2% of the fixed-latency schedule** — that schedule
demands 17.31 B/cyc and DDR3 supplies ~17.1. Succeeding here makes the DDR3
penalty on this kernel essentially vanish; there is nothing beyond it, so this
plan's own success criterion is "approach the fixed-latency cycle count", not
"beat it".

Do not attempt to fix this by changing the tile geometry — both directions are
worse. Shrinking `N_t` 128 → 64 doubles A traffic per `TMMA` (bytes/MAC scales
as `1/M_t + 1/N_t`), pushing the requirement to ~23 B/cyc, *above* the 21.3
B/cyc DRAM peak. Growing `M_t` 16 → 32 drops the requirement to ~10 B/cyc but
doubles the `TMMA` count for the same useful work at decode's M, giving a 15.4 M
array floor — worse than the 8.8 M target.

## The structure today

`kernel_cc/examples/matmul_shared_kernel.c`, engine-staging build. Per round of
the K-loop:

```
BARRIER_drain        (gpu_twait_group + __syncthreads: frees the parity)
stage r+1            (mm_stage_a_auto / mm_stage_b -> gpu_cp_async descriptors)
MM_STAGE_WAIT()      == gpu_cp_wait()   <-- FULL drain to threshold 0
BARRIER_vis          (__syncthreads: promotes "landed" to an all-warp fact)
issue r+1's TMMAs
```

The engine bursts through the round's descriptors, drains to empty, then idles
until the next round's `BARRIER_drain`. Under the fixed backend the burst is
short enough to hide; at 47-cycle DRAM latency it sits on the critical path
between the two barriers. This also matches the warp-side stall growth measured
fixed → DDR3: `CPWAIT` 2,575,756 → 11,546,609 warp-cycles and `BARRIER`
4,179,629 → 11,031,866, while scoreboard RAW/WAW stays flat at +10%.

## The proposed change

Increase the software-pipeline depth by one stage so the engine always has
queued work:

```
BARRIER_drain              (as today: frees the parity batch r read)
enqueue r+2's descriptors  (moved EARLIER — was next iteration's "stage")
gpu_cp_wait_group(D)       (D = r+2's descriptor count; releases once r+1 landed)
BARRIER_vis
issue r+1's TMMAs
```

**Why two parities should suffice** (this is the load-bearing claim and it is
*not* yet proven): the parity r+2 writes is the one batch r read, freed by the
`TWAIT`/`BARRIER_drain` the loop already performs; r+1 lands in the other
parity, which is what batch r+1 then reads. And because fetch time per round
exceeds array time per round (19.54 > 17.1 B/cyc means the *engine* is the
bottleneck, not the array), the engine never catches up and so never drains to
zero. The 32 KB scratchpad — exactly full at 2 parities × 8 KB × 2 operands — is
therefore **not** the blocker. An earlier note in `project_status.md` claimed a
third parity was needed; that claim was retracted, do not re-derive from it.

## Open questions — resolve these first

1. **Parity index bookkeeping.** The present full drain is what makes the
   current parity algebra provably correct. Moving the enqueue ahead of the wait
   changes *which fact each barrier promotes*. Re-derive the WAR and RAW
   arguments in the kernel's own terms (the long "WHY A PER-WARP WAIT PLUS TWO
   BARRIERS PER ROUND" comment is the thing to update, not to work around) before
   writing code.
2. **Does A need the same treatment?** A is staged once per *two* rounds (the
   128-K-column super-strip), so it already carries two rounds of lookahead; B
   is 64 of the 80 lines per round. Overlapping B alone may capture most of the
   win at a fraction of the risk. Worth measuring as a first arm.
3. **`gpu_cp_wait_group`'s literal-immediate constraint.** The threshold is a
   compile-time literal (`"i"` constraint). Confirm the descriptor count per
   round is a compile-time constant on every arm — it depends on `n_grp` /
   `nw`, which are runtime-ish in the cooperative staging helpers.
4. **Interaction with `MM_WARP_SPEC`.** The warp-specialized build has its own
   `gpu_cp_wait()` (around line 1376). Decide whether this plan targets the
   default build only, or both.
5. **The last round.** The K-loop's final round has no r+2 to enqueue; the
   existing peel may need extending.

## How to validate

- **Correctness is fully gated already** — this is a scheduling change with a
  bit-exact contract. `matmul_shared_cc_bench` (all shapes/warp counts), then
  the GPT-2 chain: `gpt2_prefill_cc`, `gpt2_decode_step_real`,
  `gpt2_decode_batch_real_a`/`_b`. A parity-algebra error shows up as a wrong
  answer, not as a slowdown.
- **The measurement that decides it:** `GPU_SIM_MIX_DUMP=1` on
  `gpt2_decode_step_cc_bench --memory-backend=dramsim3`, then read
  `copy_inflight_histogram` bin 0 for the matmul launches. Success is bin 0
  falling from 41% toward the probe's ~5%, with matmul cycles approaching
  8.8 M. `resources/trace_and_perf_counters.md` documents the dump fields.
- **Reference for "what saturated looks like":** `tests/copy_bw_cc` with
  `--stride=2048 --copy-engine-inflight=8` gives the steady-state occupancy
  distribution to compare against.
- Watch `cpwait_stall_cycles` and the per-warp `warp_stall_barrier` sum — both
  should fall sharply; if `CPWAIT` falls but `BARRIER` does not, the drain moved
  but the round is still serialized.

## Caveats

- All figures are the **batch-1** decode step. At B=16 the matmul is 50.7% of
  the step rather than 87.5%, so the same fix is worth proportionally less
  there; re-measure rather than assuming.
- The 17.1 B/cyc supply figure is for this stride and this ~5.7% write share,
  measured with a single issuing warp in `tests/copy_bw_cc`. Multi-warp
  interleaving against the L1's own miss stream was not characterized.
- Prefill is not the target: it demands under a third of the DDR3 ceiling and
  its fixed → DDR3 penalty is only +16%.
