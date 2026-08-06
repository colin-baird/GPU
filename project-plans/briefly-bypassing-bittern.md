# Sim experiment: write-around (no-write-allocate) store misses (`briefly-bypassing-bittern`)

**Status: EXPERIMENT COMPLETE — verdict ADOPT (user, 2026-08-06). The
adoption campaign is `neatly-detouring-dunlin.md`, which ratifies the
ordering question as a backend-model fix (option b below) and supersedes
`thinly-streaming-tern.md` Part B with Part B′. This document is the
evidence record.**

## Context (self-contained)

The L1 is write-through + write-allocate (spec §5.3): today a store miss
allocates an MSHR, fetches the line, installs it, merges the store's bytes,
and pushes the write-through. The write-allocate path is why store misses
consume MSHRs and why the **write-ack pin** (§5.3.1 reason 2, §5.3.2) exists:
the written line is held resident until its external write ack so a later
load can never miss-fetch stale memory (§5.4's store→load hole).

The proposal under test: the external bus (Avalon f2h_sdram, §5.6.1) has
per-byte write masks, and the port guarantees same-address ordering between
requests submitted in order. So a store miss does not need the line at all —
its bytes can go straight to memory under byte enables (**write-around**),
and the store→load hole closes **at the port** (order the read submission
behind overlapping queued writes) instead of **by residency** (the pin).
Byteenable is free at the DRAM level (DDR3 DM pins, no ECC on the DE-10, no
read-modify-write, no bandwidth beyond the beats already occupied).

If adopted, this deletes the write-ack pin, the `max_outstanding_writes`
accounting, and (in RTL) the entire ack-synthesis/pairing apparatus. The
open question is purely performance, and it cuts both ways:

- **Risk:** losing write-allocate means a first-touch store line is not
  installed, so store-then-load-soon patterns (the register spill arena is
  the canonical case) pay a full miss where today they hit.
- **Win:** store-only output lines (e.g. GEMM output tiles) stop polluting
  the cache, and store misses stop consuming MSHRs, improving load MLP
  wherever `MSHR_FULL` binds.

The sign of the net effect is empirical. This experiment measures it.

## The policy, precisely (implement exactly this)

Add a boolean config knob `l1_write_allocate` (default **true** = today's
behavior; the experiment arm sets it false). With it **false**:

1. **Store miss, no matching MSHR** (the same-line scan §5.3.1 already
   performs at allocation finds nothing): **no MSHR allocation, no external
   read, no tag install, no pin.** The store's line request completes at the
   line port with the standard store charge (it occupies the shared
   beat-serialized port for the normal `WARP_SIZE / line_port_beat_lanes`
   beats — a compose-only pass; model the simple hardware: same charge as a
   store hit), and enqueues one write-buffer entry carrying the store's
   masked bytes. `WRITE_BUFFER_FULL` backpressure applies exactly as for a
   store hit (retry path unchanged). Timing-wise a write-buffer entry is
   unchanged (one entry per store line request, drains as one burst);
   the masked-byte content is a functional non-event since the timing model
   is data-free and `FlatMemory` applies stores immediately.
2. **Store miss with a matching MSHR** (a fill for that line is in flight):
   **unchanged** — allocate a secondary, chain in order, merge at drain,
   write-through at drain. This guard rail is mandatory: without it, a
   write-around racing an in-flight fill leaves the installed line stale
   (fill data was read from memory before the store's write).
3. **Store hit: unchanged** (array update + write-through enqueue).
4. **Read-ordering screen (replaces the pin's §5.4 role):** an external
   *read* submission whose line address matches **any** entry still in the
   write buffer is ineligible for submission that cycle — the matching
   write(s) drain first; the read submits after. Non-matching reads keep
   today's read-before-write priority (§5.3.2). Model the simple hardware:
   a per-entry line-address equality against the (4-deep) buffer, nothing
   smarter. Past submission the port's same-address ordering covers it —
   no ack involvement.
5. **Write-ack pins are gone:** no per-set write-ack pinning, no
   `max_outstanding_writes` cap or its enqueue backpressure, no fill
   deferral for write-ack reasons. (**Chain pins are untouched.**) Writes
   leave the buffer at submit and are done as far as the cache is
   concerned; kernel-completion durability is out of scope here (the
   existing completion sequencing is not modeled by this experiment's
   deltas).

With the knob **true**, every code path must be byte-identical to today —
the full regression suite and benchmark sweep are the proof.

## Correctness gates (hard, before any measurement)

- Full regression green with `l1_write_allocate = true`, and every benchmark
  in `tests/run_workload_benchmarks.sh` byte-identical to the pre-change
  tree (this is a behavior-preserving refactor plus a dormant switch).
- Full regression green with `l1_write_allocate = false`: all functional
  goldens (including the bit-exact GPT-2 suites) must still pass —
  the policy changes cycles, never values. A value mismatch is a bug in the
  implementation, not a finding about the policy.

## Instrumentation (add; see `resources/trace_and_perf_counters.md` triggers)

- `Stats` counters: write-around store-miss count; read-submission hold
  cycles due to the ordering screen; and keep the existing hit/miss, LINE_PINNED,
  `MSHR_FULL`, `WRITE_BUFFER_FULL`, and gather-buffer stall counters
  reportable per bench — the A/B analysis reads them.

## Measurement

Same-tree A/B toggling the knob (not a git-ref comparison): run the full
canonical sweep `bash ./tests/run_workload_benchmarks.sh --build-dir build`
under each setting and diff the `RESULT`/`SUMMARY` lines. If
`tools/bench_compare.py` is used anywhere, clear `tools/.bench_history.db`
first (dirty-tree collision hazard). Report, per bench:

- Cycle delta (%) with the flagships called out
  (`gpt2_prefill_cc`, `gpt2_decode_gen_cc`, `gpt2_decode_batch_cc`).
- L1 hit-rate delta, `MSHR_FULL` and `LINE_PINNED` stall deltas,
  write-around miss counts, screen hold cycles.
- A specific look at spill-heavy benches (any bench with nonzero spill
  traffic — identify via the existing spill instrumentation): these are the
  predicted regression case; call them out even if the aggregate is flat.

## Deliverable

A structured report: per-bench table, the counter story explaining *why*
each mover moved, and a recommendation (adopt / reject / adopt-with-caveats).
No spec edits, no RTL edits, no doc rewrites beyond the mandatory
`perf_sim_arch.md` / `trace_and_perf_counters.md` entries for touched files
and new counters. The policy knob and instrumentation are intended to land
(committed, default-true) regardless of verdict; the adoption decision on
the policy itself is the user's, made on this report.

## Escalation

- Any functional golden mismatch under either knob setting: stop and report.
- Any ambiguity about ordering semantics the spec doesn't settle (e.g. a
  case where the screen and chain behavior seem to conflict): flag it with
  the scenario spelled out — do not pick an interpretation silently.

---

# Results

Implemented as specified, behind `SimConfig::l1_write_allocate` (default `true`),
env-seeded by `GPU_SIM_L1_WRITE_ALLOCATE` so a whole sweep runs under either
policy with no per-bench wiring.

## Correctness gates

| Gate | Result |
|---|---|
| Full regression, knob **true** (`check`, 562 tests) | **green** |
| Canonical sweep, knob **true**, vs pre-change tree (`2f55f2f`) | **byte-identical** `RESULT`/`SUMMARY` (25/25) |
| Full regression, knob **false** (bare `ctest`, 564 incl. `real_long`) | 563/564 — every functional golden passes, including `gpt2_generate_real_long` (real GPT-2, 200-token prompt, 100 greedy steps, logit-verified), `gpt2_prefill_real_ref_t200/t288`, and both bit-exact GPT-2 suites |
| Canonical sweep, knob **false**, DRAMSim3 | 23/25 — `gpt2_decode_gen_cc` and `gpt2_decode_batch_cc` hang (see *The deadlock*) |
| Canonical sweep, knob **false**, fixed backend | 25/25 |

The one regression-suite failure under the knob is
`test_integration` / "completion waits for write-through drain", which asserts
`external_memory_reads == 1` for a single store — i.e. it pins fetch-on-store-miss,
the definition of write-allocate. Expected, not a defect.

**No value mismatches anywhere under either setting.** The policy changed cycles,
never values, exactly as predicted.

## The deadlock (escalation — an ordering-semantics decision is owed)

Under write-around, `gpt2_decode_gen_cc` / `gpt2_decode_batch_cc` wedge on the
DRAMSim3 backend at ~400 k cycles with the L1 write buffer full and
`next_request_stall` permanently asserted. Root cause, confirmed by
instrumentation:

1. Write-around lets a store's line reach the external port **without the line
   ever being resident**. Once that write leaves the L1's 4-deep write buffer,
   the §step-4 screen no longer covers it.
2. A later load of the same line then misses and submits an external **read
   while the write is still un-acked at the port**. Counted directly:
   `gpt2_prefill_cc` submits **43** such reads under write-around and **0**
   under write-allocate — the write-ack pin makes this structurally impossible,
   because the written line stays resident, so a same-line load hits instead of
   missing.
3. DRAMSim3's controller enforces its own R→W dependency
   (`controller.cc:ScheduleTransaction`): if the head of a **full** write buffer
   targets an address with an outstanding read, it sets `write_draining_ = 0`
   and breaks — and because the "buffer full" test re-arms write-draining on
   every call, the read queue is never serviced either. Both queues starve
   permanently.

So the plan's premise — *"past submission the port's same-address ordering
covers it"* — is correct for the RTL target (Avalon orders same-address requests
on one port) but is **not modelled** by the simulator's DRAM backend, and
write-around is the first policy that can generate the request pattern at all.

**The decision owed:** the screen as specified covers only the L1 write buffer.
Closing the hole at the model boundary needs one of:

- **(a) Extend the screen to un-acked writes** — screen reads against a list of
  outstanding write-through line addresses, not just buffered ones. Keeps the
  expensive deletion (no residency lock, no `LINE_PINNED`, no fill deferral, no
  per-set pin vector) but retains the write-ack channel and a small
  outstanding-write CAM. A real policy change from what this plan specifies.
- **(b) Treat it as a DRAMSim3 model artifact** and fix the backend to honour the
  same-address ordering the architecture assumes, leaving the cache policy
  exactly as specified.
- **(c) Accept it** and scope write-around to configurations that cannot saturate
  the DRAM controller's write queue.

I did not pick one. The numbers below are measured with the policy exactly as
the plan specifies; the two decode flagships are reported on the fixed-latency
backend, which has no such artifact.

## Per-bench cycles — DRAMSim3 (DE-10 DDR3-800, the canonical backend)

| bench | write-allocate | write-around | delta | L1 hit% (a→b) | ext reads (a→b) | MSHR-stall cyc (a→b) | write-around misses | screen holds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **gpt2_prefill_cc** | 1,032,204 | 1,003,671 | **−2.76%** | 62.8→49.5 | 20,255→13,758 | 83,513→8,214 | 12,126 | 0 |
| gpt2_decode_gen_cc | — | *hang* | — | | | | | |
| gpt2_decode_batch_cc | — | *hang* | — | | | | | |
| embedding_gather_cc | 30,498 | 23,201 | **−23.93%** | 68.9→61.4 | 1,740→119 | 9,986→323 | 2,048 | 0 |
| matmul_shared_cc | 20,626 | 15,911 | **−22.86%** | 7.1→4.9 | 1,365→654 | 9,733→868 | 734 | 0 |
| attn_ctx_epilog_cc | 12,860 | 12,075 | −6.10% | 65.8→54.5 | 409→288 | 1,956→211 | 264 | 0 |
| mlp_forward_cc | 32,623 | 31,054 | −4.81% | 11.9→5.9 | 877→609 | 3,996→667 | 332 | 3 |
| gpt2_prefill (LN) layernorm_full_cc | 140,979 | 138,836 | −1.52% | 59.6→51.4 | 3,913→2,903 | 4,126→495 | 1,816 | 0 |
| softmax_causal_cc | 261,270 | 258,015 | −1.25% | 73.8→59.8 | 1,970→1,360 | 9,310→1,565 | 1,680 | 0 |
| attention_head_cc | 78,136 | 77,231 | −1.16% | 76.6→69.6 | 799→598 | 4,046→557 | 444 | 0 |
| resid_add16_cc | 86,044 | 85,129 | −1.06% | 30.1→38.6 | 3,357→1,313 | 1,347→0 | 1,632 | 0 |
| softmax_row_cc | 2,544 | 2,502 | −1.65% | 64.5→64.8 | 84→20 | 0→0 | 64 | 0 |
| fused_linear_activation_cc | 3,885 | 3,866 | −0.49% | 18.9→18.9 | 266→258 | 49→49 | 8 | 0 |
| requant_epilog_cc | 568,328 | 567,010 | −0.23% | 23.8→8.1 | 27,561→25,959 | 7,793→1,394 | 7,899 | 0 |
| gemv_cc | 6,723 | 6,716 | −0.10% | 19.1→19.1 | 524→516 | 96→94 | 8 | 0 |
| layernorm_lite_cc | 12,018 | 12,009 | −0.07% | 75.4→53.3 | 256→128 | 17→17 | 512 | 0 |
| rmsnorm_cc | 14,838 | 14,843 | +0.03% | 72.7→35.2 | 32→16 | 7→0 | 64 | 0 |
| **softmax_cc** | 16,248 | 16,471 | **+1.37%** | 54.7→41.4 | 114→50 | 212→7 | 96 | 0 |
| *(ref)* matmul / matmul_shared | 26,109 | 24,326 | −6.83% | 52.8→62.5 | 966→256 | 5,140→704 | 512 | 0 |
| *(ref)* embedding_gather | 29,609 | 22,856 | −22.81% | 69.6→61.4 | 1,705→119 | 9,431→316 | 2,048 | 0 |
| *(ref)* gemv / fused_linear / softmax_row / layernorm_lite | | | −0.24% … −0.94% | | | | | |

## Per-bench cycles — fixed-latency backend (isolates the effect from DRAM bandwidth)

| bench | write-allocate | write-around | delta |
|---|---:|---:|---:|
| **gpt2_prefill_cc** | 983,041 | 984,964 | +0.20% |
| **gpt2_decode_gen_cc** | 1,838,139 | 1,879,398 | **+2.24%** |
| **gpt2_decode_batch_cc** | 3,277,121 | 3,346,881 | **+2.13%** |
| embedding_gather_cc | 24,051 | 22,965 | −4.52% |
| matmul_shared_cc | 13,640 | 13,356 | −2.08% |
| attn_ctx_epilog_cc | 11,674 | 11,881 | +1.77% |
| softmax_cc | 16,116 | 16,254 | +0.86% |
| attention_head_cc | 76,273 | 76,434 | +0.21% |
| everything else | | | −1.8% … +0.12% |

## The counter story

**Why the movers moved.** The mechanism is uniform and is *not* cache locality —
it is read traffic and MSHR occupancy:

- **Every bench loses hit rate**, exactly as the risk predicted (prefill
  62.8%→49.5%, requant_epilog 23.8%→8.1%): output lines are no longer installed,
  so store hits become store misses (prefill store hits 7,406→3,098, store misses
  7,818→12,126) and some loads that used to hit now miss (load misses 7,654→8,844).
- **External reads collapse** (prefill −32%, embedding_gather −93%,
  matmul_shared_cc −52%): the write-allocate fetch of a line that is only ever
  written is pure waste, and it is a large share of all read traffic.
- **MSHR-full stalls collapse with it** (prefill −90%, matmul_shared_cc −91%,
  softmax_causal −83%): store misses no longer consume MSHRs, so load MLP goes up
  wherever `MSHR_FULL` was binding.
- **`LINE_PINNED` disappears**: the write-ack pin stall counter goes to 0 by
  construction (prefill 2,250→0, requant_epilog 501→0). Chain pins are untouched.
- **External *writes* are unchanged everywhere** (prefill 15,224 both arms) —
  one write-through per store line request either way, as designed.
- **The read-ordering screen costs nothing**: `read_screen_hold_cycles` is 0 on
  every bench except `mlp_forward_cc` (3). The predicted store→load-soon
  interlock essentially never fires, because the write buffer drains long before
  the reload arrives.
- **The new pressure point is the write buffer.** Under write-allocate a store
  miss enqueues its write-through only when its fill returns, spreading the
  traffic over the fetch latency; under write-around it enqueues immediately, so
  the 4-deep write buffer becomes the hot resource (prefill
  `write_buffer_stall_cycles` 0→8,600). On DRAMSim3 this is more than repaid; on
  the fixed backend, which models no DRAM bandwidth, it is the dominant term and
  the sign flips.

**That contrast is the whole verdict.** The win is a *memory-bandwidth and
MSHR-occupancy* win, not a locality win. Where the DRAM is the constraint
(DRAMSim3, the real DE-10 target) write-around is a clear net positive; where it
is not (fixed backend) the lost write-allocate hits and the write-buffer
pressure make it slightly negative.

## Spill-heavy benches (the predicted regression case)

Spill traffic measured as `(tp)`-relative accesses in the generated
`*.spill.s` (the per-lane spill arena):

| bench | spill refs | DRAMSim3 delta | fixed delta |
|---|---:|---:|---:|
| gpt2_prefill_cc | 629 | −2.76% | +0.20% |
| attention_decode (gpt2_decode_*) | 504 | *hang* | **+2.24% / +2.13%** |
| matmul_shared_cc | 366 | −22.86% | −2.08% |
| attention_head_cc | 120 | −1.16% | +0.21% |
| requant_epilog_cc | 56 | −0.23% | +0.10% |
| layernorm_full_cc | 32 | −1.52% | +0.07% |
| resid_add16_cc | 24 | −1.06% | −0.46% |
| softmax_cc | 8 | **+1.37%** | +0.86% |
| gemv_cc | 0 | −0.10% | +0.19% |

The predicted spill regression **is real but small, and only visible once DRAM
bandwidth is taken out of the picture**: the two heaviest-spill benches
(`gpt2_decode_*`, 504 refs) are the worst two entries on the fixed backend at
+2.2%, and `gpt2_prefill_cc` (629 refs) is the only other flagship that goes
positive there. On DRAMSim3 the MSHR relief buries it everywhere it can be
measured. `softmax_cc` — the one DRAMSim3 regression — is the opposite profile:
almost no spill traffic and almost no MSHR pressure to win back (212 stall
cycles), so it pays the lost-hit-rate cost with nothing to offset it.

## Recommendation: **adopt with caveats** — but do not close the RTL plan yet

> Revised after measuring the warp-specialized matmul shapes and the real-mode
> chain — see *Matmul execution shapes* below. On the shipping matmul the policy
> is close to a wash (−0.28%) and the whole real chain is −1.05%; the −18…−23%
> figures in the sweep are synthetic shapes whose output tiles are never
> revisited. The caveats stand, and caveat 3 (write-buffer depth) is now the
> highest-value follow-up rather than a nicety.
>
> Superseded again by the depth sweep at the end of this document: the store
> queue is **not** a lever (all 112,651 real-chain stall cycles removed is worth
> 0.09%), so caveat 3 is discharged as a measured negative. The decode flagship
> is now measured on DRAMSim3 at **−6.05%**, leaving the ordering question as
> the only open gate.

The performance case is affirmative on the backend that represents the real
target: −2.76% on the prefill flagship, −23% / −23% / −7% / −6% / −5% on the
memory-bound kernels, one +1.37% regression, and the deletion of the write-ack
pin, the `max_outstanding_writes` accounting and the whole ack-pairing apparatus
comes free with it. The screen that replaces the pin costs ~0 cycles.

Three caveats gate adoption:

1. **The ordering question above must be settled first.** The policy as written
   is not deadlock-free against the simulator's DRAM model, and the reason is a
   request pattern (same-line read submitted behind an un-acked write) that
   write-allocate structurally forbade. Whether that needs an architectural
   answer (option a) or only a model fix (option b) is a real decision, not a
   detail — it decides whether the write-ack channel survives at all in RTL.
2. **The two decode flagships are unmeasured on DRAMSim3**, and they are the
   heaviest-spill workloads in the suite and the only ones that regress
   materially on the fixed backend. They are the entries most likely to move the
   verdict, and they are exactly the ones the deadlock hid.
3. ~~**The write buffer becomes the new hot resource**~~ — *discharged.* The
   depth sweep (below) shows the store queue is off the critical path under both
   policies: eliminating every write-buffer stall is worth 0.09% on the real
   chain. Keep `write_buffer_depth = 4`.

The knob and instrumentation land committed and default-`true` regardless, per
the plan.

## Matmul execution shapes (the canonical sweep runs only the data-parallel one)

`run_workload_benchmarks.sh` invokes `matmul_shared_cc_bench` with no flags, so
the sweep's `matmul_shared_cc` entry is the **data-parallel** kernel; the
warp-specialized shapes (`--wspec` = `matmul_gemm.c`, `--narrow` =
`matmul_narrow.c`, `--mt16`) each need their own ELF and are not in it.
Measured separately, DRAMSim3, command lines mirroring the CTest arms:

| shape | write-allocate | write-around | delta | ext reads (a→b) | MSHR-stall cyc | write-buffer stall | copy-engine wait |
|---|---:|---:|---:|---:|---:|---:|---:|
| data-parallel, w8 | 20,626 | 15,911 | **−22.86%** | 1,365→654 | 9,733→868 | 0→1,107 | 3,702→3,382 |
| `--wspec` w8 (64×256×192) | 18,790 | 15,474 | **−17.65%** | 1,151→512 | 7,523→**0** | 0→546 | 2,949→2,764 |
| `--wspec` w8 workload (64×1024×256) | 94,046 | 84,962 | **−9.66%** | 5,378→3,200 | 25,794→**0** | 0→2,763 | 21,302→19,259 |
| `--narrow` w4 lm_head (16×2304×768) | 140,770 | 133,038 | **−5.49%** | 16,882→15,620 | 18,881→**0** | 0→770 | 108,878→106,859 |
| `--mt16` w8 (32×256×192) | 16,275 | 13,170 | **−19.08%** | 1,208→786 | 7,019→812 | 0→874 | 4,700→5,136 |

Same shapes on the fixed backend: −2.08% / −1.22% / −0.27% / −0.56% / −2.98%.

**Why they move.** One number explains the whole column — avoided line fetches
per store miss:

| shape | store misses | ext-read drop | drop / store miss | write-allocate fetch as a share of all reads |
|---|---:|---:|---:|---:|
| data-parallel w8 | 735 | 711 | 0.97 | 52.1% |
| `--wspec` w8 | 643 | 639 | 0.99 | 55.5% |
| `--wspec` workload | 2,178 | 2,178 | **1.00** | 40.5% |
| `--narrow` lm_head | 1,228 | 1,262 | 1.03 | **7.5%** |
| `--mt16` w8 | 448 | 422 | 0.94 | 34.9% |

1. **The GEMM output tile is store-only, so write-allocate's fetch is 100%
   waste.** The ratio is 1.00 — every store miss cost exactly one whole 128-byte
   line read that was then completely overwritten. In the synthetic shapes store
   hits are 0.1–7% of all stores, i.e. an output line is essentially never
   revisited, so the fetched line buys nothing before it is evicted.
2. **The L1 hit rate barely moves, unlike the elementwise kernels.** `--wspec`
   w8 goes 45→44 hits; the workload shape 373→375; `--narrow` lm_head *improves*
   (838→880 hits, load misses 102→68). A good matmul keeps its working set in
   SMEM via the copy engine, so the L1 has almost no reuse to lose (baseline hit
   rate 5.5–13.9%) — and on the narrow shape write-around is a net locality
   *gain*, because store-only output lines stop evicting live data from the
   direct-mapped L1. The plan's headline risk simply does not apply here.
3. **MSHR-full stalls go to exactly zero on all three warp-specialized shapes.**
   With only 4 MSHRs, output-store misses were monopolizing the file against the
   copy engine's weight streams and the epilog fleet's loads. Taking store misses
   out of the MSHR file entirely removes `MSHR_FULL` as a constraint.
4. **The second-order win is the tensor feeder.** `copy_mem_wait_cycles` falls
   on every shape (workload 21,302→19,259) — freed read bandwidth and MSHR slots
   get weight tiles to the array sooner, which is what actually converts into
   cycles for a tensor-bound kernel.

**Why the win shrinks as the kernel gets better.** The benefit is proportional
to the share of external read traffic that is write-allocate fetch of store-only
output. That share falls as the shape improves: 52–55% for the small
data-parallel and `--wspec` shapes, 40% for the big `--wspec` workload, and only
**7.5%** for the `--narrow` lm_head shape — where the copy engine's weight
streaming (108,878 of 140,770 cycles of `copy_mem_wait`) does most of the
reading, and the copy engine is untouched by this policy. The better and larger
the GEMM, the more of its runtime is tensor-array and copy-engine time that
write-around cannot address, so −22.9% collapses toward −5.5%.

It is still a win on every shape, and it is never a locality loss on any of them.

### Real-mode prefill — the shipping warp-specialized chain

The synthetic shapes above are not representative. `gpt2_prefill_cc` only
selects the `*_wspec_*` matmul ELFs in `--real --num-warps=8` (the synth chain
the canonical sweep runs keeps the data-parallel builds), so the number that
actually speaks for the shipping matmul is this one — real GPT-2 124M weights,
`--prompt-len=64`, DRAMSim3:

| | write-allocate | write-around | delta |
|---|---:|---:|---:|
| whole chain | 46,119,849 | 45,637,598 | **−1.05%** |
| wspec matmul launches only | 28,003,069 | 27,925,202 | **−0.28%** |

Bit-exact under both arms: 0 logit mismatches of 50,257, argmax 262 (` the`).

Counters over the wspec matmul launches:

| counter | write-allocate | write-around |
|---|---:|---:|
| store hits / store misses | 137,024 / 109,312 | 62,324 / 184,012 |
| **load** hits / load misses | 113,343 / 69,825 | **120,156 / 63,012** |
| external reads | 1,165,161 | 1,055,337 (−9.4%) |
| external writes | 246,336 | 246,336 (0%) |
| MSHR-full stall cycles | 208,186 | **1,948** (−99%) |
| write-ack pin stall cycles | 80,999 | **0** |
| write-buffer stall cycles | 514 | **9,962** |

Three things change relative to the synthetic shapes, and they nearly cancel:

- **At real tile sizes the output line *is* revisited** — 56% of stores were
  hits under write-allocate, against 0.1–7% in the synthetic shapes. So
  write-allocate is no longer fetching purely wasted lines, and the external-read
  saving falls to −9.4% (the copy engine's weight streaming, untouched by this
  policy, is most of the read traffic at this scale).
- **Load locality nevertheless improves** — load hits +6.0%, load misses −9.8%.
  The store-only output lines were evicting load-side data from the direct-mapped
  L1; not installing them is a net locality *gain* even though the aggregate hit
  rate falls (the aggregate falls only because store hits are reclassified as
  write-around misses, which cost the same cycles).
- **The write buffer becomes the binding resource.** 514 → 9,962 stall cycles on
  the matmul launches, 514 → 112,651 chain-wide. This is what eats the win: a
  99% reduction in `MSHR_FULL` plus a 6% load-hit gain nets out to −0.28%
  because the pressure moved from the MSHR file to the 4-deep write buffer.

**Revised reading.** On the *shipping* matmul the policy is close to a wash
(−0.28%), not the −18% to −23% the synthetic shapes show. The synthetic shapes
overstate it because their output tiles are never revisited and their read
traffic is dominated by L1 misses rather than copy-engine streaming. The
whole-chain −1.05% comes mostly from the non-matmul stages.

This makes the write-buffer depth sweep (caveat 3) the highest-value follow-up
rather than a nicety: the win is currently being converted almost one-for-one
into write-buffer stalls, and a deeper buffer is where the −0.28% would go.

## Store-queue depth sweep

`write_buffer_depth` is now env-seeded (`GPU_SIM_WRITE_BUFFER_DEPTH`, default 4)
so it reaches the self-contained benches. The two bounds `validate()` ties to it
— `max_outstanding_writes` and `dramsim3_request_fifo_depth` — are derived from
it in `SimConfig`, so a swept depth stays self-consistent; at stock settings both
derivations reproduce today's literals exactly (32 and 64).

Depths 1–64, both policies, DRAMSim3. Cycles relative to depth 4:

| bench | policy | d1 | d2 | **d4** | d8 | d16 | d32 | d64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gpt2_prefill_cc | alloc | −0.03% | +0.05% | — | −0.02% | −0.02% | −0.02% | −0.02% |
| gpt2_prefill_cc | around | +0.03% | −0.03% | — | +0.01% | −0.15% | +0.06% | +0.06% |
| matmul wspec workload | alloc | −0.02% | 0 | — | 0 | 0 | 0 | 0 |
| matmul wspec workload | around | +0.03% | −0.18% | — | +0.20% | +0.04% | +0.22% | +0.22% |
| matmul narrow lm_head | around | +0.08% | −0.02% | — | +0.11% | +0.10% | +0.10% | +0.10% |
| matmul data-parallel | around | +0.11% | +0.04% | — | +0.47% | −0.09% | +0.40% | +0.40% |
| requant_epilog_cc | around | −0.10% | −0.19% | — | +0.04% | −0.17% | −0.17% | −0.17% |
| resid_add16_cc | around | −0.07% | +0.12% | — | −0.02% | −0.19% | −0.19% | −0.19% |
| layernorm_full_cc | around | −0.12% | +0.06% | — | +0.18% | +0.06% | +0.06% | +0.06% |
| softmax_cc | around | −0.07% | 0 | — | 0 | 0 | 0 | 0 |
| **embedding_gather_cc** | alloc | **+3.51%** | −1.34% | — | −0.63% | +0.03% | +0.03% | +0.03% |
| **embedding_gather_cc** | around | **+15.88%** | +0.70% | — | −0.66% | −0.66% | −0.66% | −0.66% |

**The depth does essentially nothing, and this is a measured negative.** Past
depth 2, no bench moves more than ±0.7% under either policy, and the movements
are non-monotonic — noise around the DRAM model, not a trend. Under
write-allocate the depth is irrelevant outright (`write_buffer_stall_cycles` is
already ~0 at depth 4). The single real effect is that **depth 1 is bad** for
store-burst kernels (`embedding_gather_cc` +15.9% under write-around); depth 2
already recovers it.

### The write buffer is not on the critical path

The counter responds exactly as it should and the cycles do not follow it:

| `matmul wspec workload`, write-around | d1 | d2 | d4 | d8 | d16 | d32 |
|---|---:|---:|---:|---:|---:|---:|
| `write_buffer_stall_cycles` | 4,370 | 3,092 | 2,763 | 2,281 | 1,281 | **0** |
| total cycles | 84,984 | 84,811 | 84,962 | 85,133 | 84,997 | **85,150** |

Every write-buffer stall is eliminated by depth 32 and the run gets 0.2%
*slower*. Same result on the real-mode chain, which is the decisive one:

| real-mode prefill, write-around | write-buffer stalls (chain) | total cycles |
|---|---:|---:|
| depth 4 | 112,651 | 45,637,598 |
| depth 32 | **0** | 45,597,236 (**−0.088%**) |

Removing all 112,651 stall cycles from the real chain is worth 0.09%.

**This corrects the earlier reading in this document.** The claim that
write-around's win was being "converted almost one-for-one into write-buffer
stalls" was wrong: it inferred causation from a counter that grew. Write-buffer
stalls are *covered* — when the store path backs up, other warps issue and the
tensor array and copy engine keep running, which is design principle 4 working
as intended. The real-mode wspec matmul result (−0.28%) is not a write-buffer
artifact; that shape is tensor-array and copy-engine bound, so L1-side
improvements simply do not convert there.

**Recommendation: keep `write_buffer_depth = 4`.** Depth 2 would serve these
workloads, and 4 is already free margin; 8 and beyond is area for nothing. A
deeper store queue is not a lever on this machine under either policy.

### The decode flagship, measured at last

The deadlock turns out to be **non-monotonic in depth** — `gpt2_decode_gen_cc`
under write-around hangs at depth 4, passes at 8, hangs at 16, passes at 32 and
64. That is a race (does DRAMSim3's write buffer happen to be full at the moment
a same-line read is pending?), not a capacity problem, so it cannot be sized
away — which strengthens the case that the ordering question needs a real answer
rather than a depth workaround.

It does, however, finally give the decode flagship a DRAMSim3 number, at the
depths where the race does not fire:

| `gpt2_decode_gen_cc`, DRAMSim3 | write-allocate | write-around | delta |
|---|---:|---:|---:|
| depth 8 | 2,070,579 | 1,945,424 | **−6.05%** |
| depth 32 | 2,070,579 | 1,952,491 | **−5.70%** |

So the decode flagship is a **6% win** on the canonical backend, not the +2.2%
regression the fixed backend suggested. That was the largest remaining unknown
in the verdict, and it moves in write-around's favour.
