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
3. **Full minimum packing**: a port op (hit extract, store compose, write-around compose,
   secondary drain) charges **Σ_b ⌈active-lanes-in-bank / 8⌉** beats (range [1,7] for 32
   lanes; a 1-lane drain = 1 beat). **Fills are the exception: fixed 4 beats** (whole line,
   8 words/bank-cycle).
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

Convention carrying the bit-identity argument: **cost 0 = "unbanked default charge"**. The
coalescer emits nonzero cost only when ON; every cache-side consumer resolves 0 via a new
helper `resolve_port_beats(cost) { return cost == 0 ? line_port_beats_per_op_ : cost; }`.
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
2. ON: hit/compose/write-around ops occupy exactly Σ_b ⌈n_b/8⌉ consecutive cycles
   (`l1_bank_group_beat_count`, grant sites 1–3).
3. Peak/floor: 8 lanes one bank = 1 beat; 1 lane = 1 beat; dense balanced 32 = 4; bounds
   [1,7].
4. Fill exception: every fill = exactly 4 beats regardless of lane population or chain
   length (`complete_fill` + validate clause).
5. Secondary cost is captured at allocation (`MSHREntry::port_beat_cost`), not recomputed
   at drain; each chain entry pays its own grant.
6. FILL > secondary drain > cmd holds on contended regrants under mixed beat counts
   (unchanged `evaluate()` ordering).
7. Regrant legal the cycle after any final beat; k-beat ops sustain one per k cycles,
   including k=1 back-to-back.
8. Mapping selectivity: 8 consecutive words = 1 quarter / 4 interleaved; 16B stride = 4
   quarter / 1 interleaved.
9. Would-cost counters record exactly once per accepted line request in every mode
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

## Phase B results (2026-08-09)

Protocol: same tree, same build, canonical 25-entry sweep
(`bash ./tests/run_workload_benchmarks.sh --build-dir build`, DRAMSim3 default) under three
env configurations. All 25 benches PASS in all three configs (the charge model changes only
cycles, never results). OFF sweep byte-identical to the pre-change tree.

### Per-bench cycles (benches that moved; all others exactly 0.00% under both mappings)

| bench | OFF | quarter | Δq% | interleaved | Δi% |
|---|---|---|---|---|---|
| `embedding_gather_cc` | 23,201 | 14,038 | **−39.49** | 14,007 | **−39.63** |
| `embedding_gather` (.S) | 22,856 | 13,817 | −39.55 | 13,761 | −39.79 |
| `attention_head_cc` | 77,231 | 76,639 | −0.77 | 76,514 | −0.93 |
| `gpt2_prefill_cc` | 1,004,412 | 1,000,905 | −0.35 | 1,001,508 | −0.29 |
| `gpt2_decode_gen_cc` | 1,947,990 | 1,941,136 | −0.35 | 1,941,742 | −0.32 |
| `gpt2_decode_batch_cc` (whole-process) | 3,478,617 | 3,471,704 | −0.20 | 3,472,504 | −0.18 |
| `matmul` (.S) | 24,326 | 24,611 | **+1.17** | 24,326 | +0.00 |
| `matmul_shared` (.S) | 24,326 | 24,611 | +1.17 | 24,326 | +0.00 |

17 of 25 benches are exactly unchanged under both mappings (dense unit-stride or
SMEM-dominant traffic: every line request packs to the same 4 beats the unconditional
charge levies).

### Counter story (direct `--json` runs of the two movers)

`embedding_gather_cc` (OFF / quarter / interleaved): the port is the bottleneck at OFF —
`line_port_busy_cycles` 22,432 of 22,965 total cycles (~98% occupancy),
`line_port_wait_cmd_cycles` 16,639. The would-cost histograms (recorded identically in all
three runs) show why banking relieves it: of 5,608 line requests, quarter packs 3,328 at
1 beat + 2,272 at 2 beats (7,904 total vs 22,432 charged at OFF), interleaved packs 5,600
at 1 beat (5,632 total). Charged busy drops to 8,229 / 5,965 and `wait_cmd` collapses to
2,492 / 232. Hits/misses and `total_line_requests` essentially unchanged — this is pure
port-occupancy relief on sparse (1–2-lane) line requests.

`matmul` (.S): the one regression, and it is NOT fragmentation. Quarter's histogram is 512
@ 1 + 1,024 @ 2 + 512 @ 4 = 4,608 beats — FEWER than the 8,192 the unconditional charge
levies — and `wait_cmd` drops 2,769 → 448, yet cycles rise +1.17%: a second-order
scheduling interaction (earlier port release shifts gather/writeback timing), not port
pressure. Interleaved packs every request at exactly 4 beats, giving a byte-identical run
to OFF — an internal consistency check of the charge plumbing.

### Reading

1. The feared fragmentation cost (Σ⌈n_b/8⌉ > 4) is essentially ABSENT on this suite: no
   bench shows histogram mass above 4 beats except 8 requests in `embedding_gather_cc`
   and 512 quarter-mapped requests in `matmul` — and the latter still nets fewer beats
   than the unconditional charge.
2. The population-dependent minimum packing (the early-exit the unconditional model
   deliberately lacked) dominates the outcome: sparse requests are common enough that the
   banked model is a small net perf WIN against the shipped 4-beat model, not a cost —
   `embedding_gather` recovers more than the +20.2% the curlew beat-serialization cost it.
3. Mapping choice: interleaved ≥ quarter on every mover (it concentrates strided patterns
   into fewer bank groups), and it eliminates the one regression. If adopted, interleaved
   is the better default on this evidence; quarter's advantage would be RTL-side fill/
   bank-slice adjacency, not cycles.
4. The flagships move −0.2%..−0.35% — negligible; the adoption case rests on the RTL area
   claim (narrowing the ~9.6K-ALM full-line network to one bank slice), which this study
   deliberately does not measure and which the verdict register warns must be priced by a
   fit probe, not an estimate.

## Phase C — user decision pending

Adopt / reject / adopt-with-mapping is the user's call. On adopt: spec §5.2/§5.3.1
rewrite, `timing_reference_traces.md` re-derivation, `project_status.md` verdict +
flagship footnote, `fpga_resource_budget.md` pending-requirement block, test-author
dispatch on the ten enumerated claims, RTL fit probe of the one-bank-slice network.
