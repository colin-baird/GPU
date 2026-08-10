# L1 data-array banking study — 4 banks, 8-lane single-bank port (`abundant-enchanting-rocket`)

## Context

The L1 lane↔line network is the dominant ALM cost of the L1 cluster (~9.6K ALM composed:
each beat's 8 lanes can gather/scatter arbitrary bytes of the full 128-byte line). The
proposal: split the data array into **4 banks of 32 bytes (8 words) each** and narrow the
datapath so each cycle serves **up to 8 lanes of arbitrary gather/scatter against a single
bank**. Peak service stays 8 lanes/cycle, achieved only when 8 lanes land in one bank. The
32 M10K blocks are already 100% depth-filled, so this is purely an ALM play; **this study
measures the perf cost on the target workloads in the perf sim**. It is expected to be a
cost, not a win — the question is how big, for the area saved. Adoption (and any RTL fit
probe of the actual ALM saving) is a user decision afterward.

User decisions already taken:
1. **Bank mapping parameterized, both measured**: `quarter` (bank = addr bits [6:5],
   contiguous 32B quarters) and `interleaved` (bank = addr bits [3:2], word-interleaved).
2. **Packing is per line request** — coalescer's minimum-line-request flow untouched; each
   accepted line request serializes over its bank groups on the shared port. No cross-line
   packing.
3. **Floored packing charge** (corrected by the user 2026-08-09, superseding the earlier
   "full minimum packing" answer): a port op (hit extract, store compose, write-around
   compose, secondary drain) charges **max(4, Σ_b ⌈active-lanes-in-bank / 8⌉)** beats.
   The unconditional 4-beat whole-warp crossing is the FLOOR — 4 beats is achievable only
   when the request packs into full 8-lane single-bank beats, and there is no
   population-dependent early exit (a 1-lane drain still costs 4, exactly as today) — so
   banking can only ever ADD beats (fragmentation, up to 7). Fills: fixed 4 beats (whole
   line, 8 words/bank-cycle). The banked model is therefore never faster than the
   unconditional model; the study measures pure downside.
4. **Knob defaults OFF; OFF is bit-identical** to today's unconditional
   `WARP_SIZE / line_port_beat_lanes`-beat charge (curlew regression anchor).

Since only one bank is served per cycle, *concentration is cheap and spreading is
expensive* — the opposite polarity from SMEM banking. That makes the mapping choice an
empirical question (quarter packs unit-stride contiguously; interleaved concentrates
strided patterns).

## Model design

**Knobs** (`sim/include/gpu_sim/config.h`, `sim/src/config.cpp`, following the env-seeded
pattern of `write_buffer_depth_env_default` / `smem_banks_env_default`):
- `bool l1_banked_line_port = l1_banked_line_port_env_default();` — env
  `GPU_SIM_L1_BANKED_LINE_PORT`, default **false**.
- `std::string l1_bank_map = l1_bank_map_env_default();` — env `GPU_SIM_L1_BANK_MAP` in
  {`quarter`, `interleaved`}, default `quarter`; string in SimConfig (precedent:
  `memory_backend`), parsed to `enum class L1BankMap` at TimingModel construction.
- Bank count is **not** a knob: constants `kL1LineBanks = 4`, `kL1BankPortLanes = 8`.
- `validate()`: map-string membership; `l1_banked_line_port ⇒ line_port_beat_lanes == 8`
  (the banked port is definitionally 8-lane, and it makes `line_port_beats_per_op_ == 4`
  exactly the fixed fill charge).
- Wire into `from_json` + `apply_cli_overrides` (bool + string sections, not
  `numeric_fields[]`).

**Cost function** — pure, shared by charge and stats (home: beside `unique_line_count` in
`sim/include/gpu_sim/timing/coalescing_unit.h` / `.cpp`, the established classifier home;
SMEM analog `bank_conflict_degree`):

```cpp
uint32_t l1_bank_group_beat_count(const std::array<uint32_t, WARP_SIZE>& addresses,
                                  uint32_t lane_mask, L1BankMap bank_map);
// bank = quarter ? (a >> 5) & 3 : (a >> 2) & 3;  per-bank lane counts;
// return Σ_b ceil(counts[b] / 8);   // in [1, 7] for a nonempty mask
```
Lanes are naturally aligned (misalignment is a fatal `PANIC_MISALIGNED`), so a lane never
straddles a bank. Broadcast duplicates count per lane (the port moves a value per lane).

## Plumbing

Convention carrying the bit-identity argument: **cost 0 = "unbanked"**. The coalescer
emits the raw packing only when ON; every cache-side consumer charges via
`resolve_port_beats(cost) { return max(line_port_beats_per_op_, cost); }` — the
unconditional beats are the floor in every mode (max(4, 0) = 4 keeps OFF bit-identical),
and a banked grant is consequently always multi-beat, so the single-beat immediate-apply
branch stays exclusive to the degenerate one-beat configuration.
**No `L1Cache` constructor change** (the knob lives in config + coalescer; the cache is
driven by costs carried on commands/MSHR entries) — all cache-API additions are defaulted
trailing params, so the five shared cache-test fixtures compile unchanged.

- `cache.h`: `LoadCommand` / `StoreCommand` gain `uint8_t port_beat_cost = 0;`
  `set_next_load_cmd` / `set_next_store_cmd` / `process_load` / `process_store` gain a
  defaulted trailing `uint8_t port_beat_cost = 0`. `grant_line_port_gather` /
  `grant_line_port_scatter` gain a **mandatory** `uint32_t beats` (each of the six grant
  sites states its charge explicitly).
- `cache.cpp`: grants write `beats - 1` into the existing countdown (`beats == 1` takes the
  existing immediate-apply branch); `advance_line_port` / `line_port_free` / FILL >
  secondary > HIT ordering / `line_port_busy_cycles` (one per beat) all **unchanged**.
  Six sites: load hit (~:211), store hit (~:331), write-around (~:367) pass
  `resolve_port_beats(port_beat_cost)`; `complete_fill` (~:493) passes
  `line_port_beats_per_op_` (fixed fill); secondary drains (~:638, ~:672) pass
  `resolve_port_beats(entry.port_beat_cost)`. Miss paths copy the cmd's cost into the MSHR
  entry at allocation (load ~:263-273, store secondary ~:405-413).
- `mshr.h`: `MSHREntry` gains `uint8_t port_beat_cost = 0;` (captured at allocation,
  charged at drain; do **not** populate the dead `mem_addresses` field). No new registered
  state anywhere — the field rides the existing `Reg<std::vector<MSHREntry>>`.
- `coalescing_unit.h/.cpp`: ctor gains defaulted trailing
  `bool l1_banked_line_port = false, L1BankMap l1_bank_map = L1BankMap::QUARTER` (existing
  test constructions compile unchanged, get OFF). **Step 3** (staging — the one place
  per-lane addresses and the elected match group coexist): compute
  `port_beat_cost = l1_bank_group_beat_count(entry.trace.mem_addresses, match, map)` when
  ON, else 0; pass with the cmd. Re-staging of a held cmd is safe: cost is a pure function
  of (addresses, match) and `residual_mask_` advances only on accept. **Step 1** (accept):
  record the unconditional would-cost stats exactly once per accepted line request, under
  **both** mappings (SMEM precedent: counters unconditional, the knob changes only the
  charge).
- `timing_model.cpp` (~:249): pass the knob + parsed map to CoalescingUnit. Cache
  construction unchanged.
- `stats.h/.cpp`: `uint64_t l1_bank_beats_quarter, l1_bank_beats_interleaved;`
  `std::array<uint64_t, 8> l1_bank_beats_histogram_{quarter,interleaved}{};` (index
  cost−1; today's charge is 4, so mass below index 3 = sparse savings, above =
  fragmentation). Text + JSON print beside the `line_port_*` block, histograms rendered
  like `unique_lines_histogram`. Comment the primary-miss caveat: a primary's extraction
  actually rides its fixed-4 fill, so for primaries these are datapath would-cost, not a
  levied charge.
- `tools/bench_compare.py`: add `line_port_busy_cycles`, `l1_bank_beats_quarter`,
  `l1_bank_beats_interleaved` to `SUMMARY_METRICS` (informational; Phase B uses the
  same-tree sweep protocol, not bench_compare).

**Bit-identity at OFF**: every non-fill grant resolves cost 0 to
`line_port_beats_per_op_` (byte-for-byte the old constant, including the degenerate
`line_port_beat_lanes = 32` branch); fills charge the constant explicitly; secondaries
default to 0; the occupancy machinery is untouched code; stats additions read pure state.
Enforced by the **unmodified** pre-existing suites (`test_line_port_beats.cpp`,
`test_coalescing.cpp`, `test_cache*.cpp`, `test_reference_memory_traces.cpp`) plus the
Phase A zero-delta sweep.

## Phases and gates

**Phase A — model + knobs + counters (default OFF), targeted tests.**
- New `sim/tests/test_l1_bank_cost.cpp`: pure-function cases (1-lane = 1; 8 lanes one bank
  = 1; dense 32 = 4 both maps; 8 consecutive words = 1 quarter / 4 interleaved; 16B stride
  = 4 quarter / 1 interleaved; 7-beat worst case at populations 9/9/9/5; broadcast) +
  config validate cases (bad map string; ON with `line_port_beat_lanes != 8` rejected).
- ON occupancy tests appended to `test_line_port_beats.cpp` reusing `CoalPortFixture`:
  variable-beat hit occupancy, 1-beat back-to-back regrant cadence, fill stays 4 beats
  with a 1-lane primary, 1-lane secondary drain charges 1 beat (captured at allocation),
  FILL > drain > cmd under mixed beat counts, quarter/interleaved discrimination pair,
  held-cmd re-stage charges the same beats.
- **Gates (hard):** full build; `cmake --build build --target check` green with
  pre-existing tests unmodified; same-tree canonical sweep
  (`bash ./tests/run_workload_benchmarks.sh --build-dir build`, env unset) byte-identical
  RESULT/SUMMARY vs pre-change. Commit at end of Phase A (docs in the same commit).
- Docs now: `trace_and_perf_counters.md` (new counter block, unconditional-recording +
  env-seeding paragraphs mirroring the SMEM ones; amend the `WAIT_L1_LINE_PORT` /
  `line_port_busy_cycles` "4 beats" phrasing); `perf_sim_arch.md` (coalescer computes port
  beat cost at staging; cache charges carried costs); `UNTESTED.md` for any claim not
  unit-covered; this plan doc as evidence record. Deferred to adoption: spec §5.2/§5.3
  rewrite, `timing_reference_traces.md` re-derivation, `project_status.md` verdict +
  flagship footnote, `fpga_resource_budget.md` pending-requirement block.

**Phase B — measurement (same-tree env A/B, bittern protocol).** Three configs of the full
25-entry sweep: env unset (OFF) / `GPU_SIM_L1_BANKED_LINE_PORT=1` with
`GPU_SIM_L1_BANK_MAP=quarter` / `=interleaved`. DRAMSim3 default backend. Flagships
`gpt2_prefill_cc`, `gpt2_decode_gen_cc`, `gpt2_decode_batch_cc` (decompose the batch
bench's prefill+steps, not its whole-process `cycles` — standing caveat);
`embedding_gather_cc` is the scatter discriminator (+20.2% under curlew). Counter story
per bench: `line_port_busy_cycles` delta, `l1_bank_beats_*` totals + histograms (free from
the OFF run — unconditional), `line_port_wait_*`, `unique_lines_histogram`. If
bench_compare is used at all, clear `tools/.bench_history.db` first. If the two mappings'
would-cost totals don't diverge anywhere on the suite, add one small kernel_cc stress
kernel (consecutive-8-word loop, 16B-strided loop, scattered-gather loop) as measurement
collateral, not a gate.

**Phase C — report + user decision.** Per-bench table (OFF / quarter / interleaved cycles,
deltas), counter story, recommendation. **No predetermined threshold — adopt/reject is the
user's call.** On adoption: the deferred doc ladder above + test-author dispatch on the
timing claims + RTL follow-on (fit probe of the narrowed one-bank-slice network). On
rejection: measured-negative verdict in the register; knob, counters, and Phase A tests
are kept (free at OFF).

## Falsifiable timing claims (for the adoption-phase test-author dispatch)

1. OFF is cycle-for-cycle bit-identical at every `line_port_beat_lanes`
   (`resolve_port_beats`, Step 3 emitting 0).
2. ON: hit/compose/write-around ops occupy exactly max(4, Σ_b ⌈n_b/8⌉) consecutive
   cycles (`l1_bank_group_beat_count` + `resolve_port_beats`, grant sites 1–3).
3. Floor: any sub-floor packing (1 lane, 8 lanes one bank, dense balanced 32) charges
   exactly the unconditional 4 beats — no population early exit; fragmentation charges
   its packing, bounded by 7.
4. Fill exception: every fill = exactly 4 beats regardless of lane population or chain
   length (`complete_fill` + validate clause).
5. Secondary cost is captured at allocation (`MSHREntry::port_beat_cost`), not recomputed
   at drain; each chain entry pays its own grant.
6. FILL > secondary drain > cmd holds on contended regrants under mixed beat counts
   (unchanged `evaluate()` ordering).
7. Regrant legal the cycle after any final beat; k-beat ops sustain one per k cycles
   (k ≥ 4 whenever the network is beat-serialized — the floor forbids shorter grants).
8. Mapping selectivity above the floor: the 9/9/9/5 quarter-spread full warp charges 7
   under quarter and the floor 4 under interleaved (same addresses); the raw packings
   (8 consecutive words = 1 quarter / 4 interleaved, 16B stride = 4 / 1) surface in the
   packing histograms even where the charge floors them.
9. Raw-packing counters record exactly once per accepted line request in every mode
   (re-stages record nothing); the knob changes only the charge.
10. Single op in flight preserved in all modes — one `line_port_op_` / countdown;
    timing_discipline per-boundary row 11 unchanged.

## Risks / watch items

- If review forces an `L1Cache` ctor param after all, all five shared fixtures must be
  edited (consider extracting the `cache_fixture.h` the standing caveat asks for).
- Assert histogram bounds (`1 ≤ beats ≤ 7`) before indexing `[beats - 1]`.
- Tick order (`cache.evaluate` before `coalescing.evaluate`) is load-bearing for
  `next_cmd_ready()`; nothing here changes it.
- No new Reg state; no per-bank countdown array — one op in flight, variable count only.
- First implementation step: delete the agent-generated draft
  `project-plans/abundant-enchanting-rocket-agent-ab313fc46abde204d.md` (its content is
  folded into this plan).

## Verification

1. Phase A gates: build; `cmake --build build --target check` (all pre-existing tests
   unmodified and green); same-tree sweep byte-identical at OFF.
2. New targeted tests green (`test_l1_bank_cost.cpp`, ON sections of
   `test_line_port_beats.cpp`).
3. Phase B: three-config sweep completes with all benches PASS in every config (the charge
   model must never change results, only cycles); deltas + counter story reported.

---

## Phase B results (2026-08-09, floored charge)

> An earlier Phase B pass measured the uncorrected "full minimum packing" model (no
> 4-beat floor, sparse requests as cheap as 1 beat) and showed large artificial WINS
> (embedding_gather −39%). The user corrected the model — 4 beats is the minimum, achieved
> only when the request packs into 4 full beats — and Phase B was re-run on the floored
> charge. The numbers below are the valid record; the uncorrected pass is retained only in
> git history.

Protocol: same tree, same build, canonical 25-entry sweep
(`bash ./tests/run_workload_benchmarks.sh --build-dir build`, DRAMSim3 default) under
three env configurations. All 25 benches PASS in all three configs. OFF sweep
byte-identical to the pre-change tree.

### Result: zero cost, suite-wide

**Every one of the 25 benches is cycle-identical to the unconditional model under BOTH
mappings.** No delta table is needed: dQ% = dI% = +0.00 on all 25 rows, flagships
included.

The packing histograms explain why. Across the 18 sweep entries that emit full-stats
JSON (37,633 accepted line requests total, including both scatter-heavy
`embedding_gather` variants, both matmul families, attention, layernorm, softmax and the
epilogs), **zero requests pack above 4 beats under either mapping** — every request's
floored charge is exactly the unconditional 4. Dense unit-stride packs 8/8/8/8; strided
patterns concentrate (interleaved) or spread evenly in multiples of 8 (quarter); scattered
requests are sparse (1–2 lanes) and sit far below the floor. The >4 fragmentation shapes
(uneven 9/9/9/5-style spreads) do not occur in any target workload.

Sub-floor packing mass — what an early-exit sequencer *would* recover, reported by the
unconditional counters but deliberately not charged: e.g. `embedding_gather_cc` packs
3,328 of 5,608 requests at 1 beat (quarter) / 5,600 (interleaved); `matmul` (.S) packs
1,536 of 2,048 below 4 under quarter. This headroom is real but outside this study's
contract (the floor is a hardware-simplicity decision: no population-dependent early
exit).

### Reading

1. **The area play is cycle-free on the target workloads.** The banked structure's
   serialization penalty never engages: max packing observed anywhere is exactly 4.
2. **Mapping choice is perf-indifferent on this evidence** — both mappings floor
   everywhere. The choice falls to RTL considerations (quarter groups 8 adjacent word
   blocks per bank slice and streams fills naturally; interleaved has more sub-floor
   concentration headroom if an early-exit sequencer is ever entertained).
3. If a future kernel does fragment, the charge is bounded at 7 beats/request and the
   always-on `l1_bank_beats_histogram_*` counters will show mass above index 3 in any
   run, banked or not — the exposure is permanently monitored for free.

## Phase C — user decision pending

Adopt / reject is the user's call. The cycles evidence says the 4-bank / 8-lane
single-bank datapath costs nothing on the current suite; the remaining evidence for
adoption is the RTL side — a fit probe of the narrowed one-bank-slice network against the
~9.6K-ALM full-line network (the verdict register requires pricing by fit, not estimate).
On adopt: spec §5.2/§5.3.1 rewrite, `timing_reference_traces.md` re-derivation,
`project_status.md` verdict + flagship footnote, `fpga_resource_budget.md`
pending-requirement block, test-author dispatch on the enumerated claims, RTL fit probe.
On reject: measured verdict in the register; knob, counters, and Phase A tests are kept
(free at OFF).

---

## Follow-up: fixed-phase beat formation (2026-08-09)

Question (user): how often does the simplest beat order — lanes 0–7 first, 8–15 second,
16–23, 24–31 — suffice without repacking, and what does it cost to FORCE serialization
when it doesn't? Purpose: avoid the dynamic beat-packing hardware (arbitrary 8-lane
single-bank group election) entirely, accepting multiple beats per phase for
non-unit-stride patterns.

Model: `l1_bank_packing = "phased"` (env `GPU_SIM_L1_BANK_PACKING`; default `dynamic`).
Charge = Σ over the four fixed lane phases of max(1, distinct banks touched by the
phase's active lanes) — a multi-bank phase serializes one beat per touched bank (each
beat's lanes are the phase's subset in that bank, always ≤8 lanes / 1 bank); empty and
single-bank phases cost their one beat (no early exit — the fixed walk is the point), so
the 4-beat floor is preserved. Range [4, 16]. `l1_fixed_phase_beat_count()` is the pure
classifier, recorded unconditionally under both mappings
(`l1_fixed_phase_beats_*` / `l1_fixed_phase_histogram_*`, histogram indexed beats−4 so
index 0 = "no repacking needed anywhere").

### Repacking frequency (unconditional counters, quarter mapping)

| bench | requests | need repacking | extra beats | worst request |
|---|---|---|---|---|
| 15 of 18 measurable benches | 26,393 | **0.0%** | 0 | 4 |
| `attention_head_cc` | 3,432 | 14.9% | 1,024 | 6 |
| `embedding_gather` / `_cc` (each) | 5,608 | 38.2% | 2,144 | 5 |
| **suite total** | **37,633** | **12.8%** | 5,312 (+3.5% over floor) | 6 |

Under the interleaved mapping the fixed order is hopeless — 68.1% of requests need
repacking and unit-stride phases span all four banks (16 beats/request, the worst case):
**the phased scheme requires the quarter mapping.**

### Perf impact (canonical sweep, phased vs OFF)

Phased + quarter: 21 of 25 benches exactly 0.00%. Movers: `embedding_gather_cc` +8.72% /
`.S` +8.82%, `attention_head_cc` +1.08%, `gpt2_prefill_cc` +0.24%, `gpt2_decode_gen_cc`
+0.43%, `gpt2_decode_batch_cc` +0.23% (whole-process). Phased + interleaved (for the
record): +12–37% broadly — ruled out.

### Reading

1. **The simple fixed order is optimal for every dense kernel** under the quarter
   mapping: unit-stride phases coincide exactly with 32-byte quarters, so 0% of requests
   in 15 of 18 benches need any repacking.
2. **Forcing serialization where it fails costs ~0.2–0.4% on the flagships** — the
   repacking hardware's entire cycle value on this suite is `embedding_gather`'s +8.7%
   and `attention_head`'s +1.1%. Scattered requests mostly pay +1 beat (a 1–2-lane
   request whose lanes straddle two quarters within one phase: 5 beats vs the floor 4).
3. **Dropping the dynamic packer therefore costs almost nothing** on the target
   workloads, and it removes exactly the hardware the banked datapath study was worried
   about: the beat-group election/crossbar. The RTL shape becomes a fixed 4-phase walk
   with a per-phase bank-serial extension — the sequencer is a counter plus a 4-bit
   bank-presence popcount per phase.
4. Both experiment knobs remain, so the adoption decision can pick any of: unconditional
   (today), banked+dynamic, banked+phased — all measured, all free at OFF.

---

## Follow-up: per-request front-end blocking sensitivity (AGEN sweep, 2026-08-09)

Question (user): how sensitive is performance to the number of blocking cycles a fully
coalesced memory request costs at the front end? Synthesized by sweeping the AGEN
cadence: `num_ldst_units` ∈ {32, 16, 8, 4, 2} → `ceil(32/n)` = {1, 2, 4, 8, 16} blocking
cycles per warp memory op (the LSU front end holds exactly one op through address
generation; SMEM ops share the same AGU and move with it). New env seed
`GPU_SIM_NUM_LDST_UNITS` (default 8, bit-identical — OFF sweep byte-identical re-verified).

### Cycle delta vs the 4-cycle baseline (canonical sweep, DRAMSim3)

| bench | 1 cyc | 2 cyc | **4 cyc (base)** | 8 cyc | 16 cyc |
|---|---|---|---|---|---|
| `gpt2_prefill_cc` | −2.8% | −2.3% | 0 | +13.1% | +61.5% |
| `gpt2_decode_gen_cc` | −2.8% | −2.6% | 0 | +12.8% | +55.4% |
| `gpt2_decode_batch_cc` | −2.6% | −2.5% | 0 | +12.8% | +57.3% |
| `gemv_cc` (most sensitive) | −21.2% | −19.7% | 0 | +83.1% | +267.9% |
| `fused_linear_activation_cc` | −21.1% | −20.6% | 0 | +74.1% | +233.6% |
| `rmsnorm_cc` / `softmax_cc` | −11.8 / −10.6% | −8.0 / −6.9% | 0 | +43.1 / +38.9% | +150.7 / +134.4% |
| `embedding_gather_cc` (least) | −0.0% | +0.0% | 0 | −0.7% | −0.5% |
| `resid_add16_cc` / `requant_epilog_cc` | ~0% | ~0% | 0 | +1.1 / +3.9% | +3.4 / +19.6% |

### Reading

1. **The knee sits at the architectural 4-cycle point.** The flagships recover only
   2.3–2.8% from an infinitely fast front end (1 cycle), but pay ~13% at 8 cycles and
   ~55–62% at 16: the current cadence is on the flat side of the curve with roughly one
   doubling of margin.
2. **Sensitivity is bimodal across kernels.** Streaming low-arithmetic kernels
   (`gemv`, `fused_linear_activation`, `rmsnorm`, `softmax`) are front-end
   bandwidth-bound — up to −21% headroom at 1 cycle and near-linear degradation beyond
   4. Miss-path-bound (`embedding_gather`) and compute/epilog-bound kernels are flat to
   16 cycles.
3. **Relevance to the banking campaign:** the 8-cycle column is the bound on a design
   that took 8 blocking cycles on EVERY request; a scheme that only occasionally exceeds
   4 (banked+phased: 12.8% of requests, mostly 5 beats) sits far inside it — consistent
   with the ~0.2–0.4% flagship cost measured for phased-quarter.
4. The ~2.5% flagship headroom at 1–2 cycles is a real (if modest) lever: a warp-wide or
   16-lane AGEN would buy it, at the cost of a wider adder bank in `lsu_agen` (current
   RTL is the 8-lane two-stage walk, occupancy BEATS+1).

### Fine sweep: every blocking-cycle value 4–8 (n = 8, 7, 6, 5, 4)

| bench | 5 cyc | 6 cyc | 7 cyc | 8 cyc |
|---|---|---|---|---|
| `gpt2_prefill_cc` | −1.9% | +1.2% | +8.5% | +13.1% |
| `gpt2_decode_gen_cc` | −1.1% | +0.2% | +7.4% | +12.8% |
| `gpt2_decode_batch_cc` | −1.2% | +0.4% | +7.8% | +12.8% |
| `gemv_cc` | +19.2% | +40.1% | +60.5% | +83.1% |
| `fused_linear_activation_cc` | +14.3% | +34.3% | +50.1% | +74.1% |
| `softmax_cc` / `rmsnorm_cc` | **−10.6 / −11.2%** | +0.1 / +1.8% | +25.8 / +29.5% | +38.9 / +43.1% |
| `layernorm_full_cc` / `softmax_causal_cc` | −2.5 / −2.9% | +2.2 / −0.3% | +8.5 / +10.7% | +14.8 / +15.5% |
| `embedding_gather_cc` | −0.3% | +0.4% | −0.7% | −0.7% |

Two findings the coarse {1,2,4,8,16} sweep hid:

1. **The flagship knee is between 6 and 7 cycles, not at 4.** Through 6 blocking cycles
   the flagships hold within ±1.2% of baseline; the cost only materializes at 7 (+7–8%)
   and 8 (+13%). At the whole-model level there are ~2 cycles of free per-request
   blocking margin above the current cadence.
2. **A 5-cycle cadence is faster than 4 on several kernels — a resonance effect.**
   `softmax_cc` −10.6% and `rmsnorm_cc` −11.2% at 5 cycles (essentially their 1-cycle
   values), prefill −1.9%, `layernorm_full` −2.5%. At 4 cycles the AGEN cadence sits in
   lockstep with the 4-beat line port (and the AGEN⇄port alignment the config comment
   calls deliberate), and on these kernels the lockstep is destructive — warps arrive at
   the port in phase and collide systematically; +1 cycle de-synchronizes them.
   `matmul` (.S) shows the mirror image (7 cyc +4.3% but 8 cyc +1.8%). The
   genuinely bandwidth-bound kernels (`gemv`, `fused_linear_activation`) are monotone
   ~linear (+14–19% per added cycle) with no resonance.

Implication for the banking work: even a banked scheme that pushed the TYPICAL request
to 5–6 blocking cycles would cost the flagships ≤ ~1% (though gemv-class kernels pay
double digits per cycle); and cadence-alignment between AGEN and the port is a live
second-order effect worth checking in any future front-end/port retiming.
