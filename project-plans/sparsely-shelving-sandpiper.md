# RAM-backing the MSHR metadata and the write queue (`sparsely-shelving-sandpiper`)

**Status: EXECUTED 2026-08-09 — all three decision points resolved by the
user as recommended and all phases complete. P28 confirmed 1:1 inference
mapping (32 MLABs exact, +0.451); both conversions landed schedule-free with
zero test-expectation changes; refits ALL PASS — P20 130 MLABs / −2,883 ALM
/ +0.461 (improved), P17 58 / −1,353 / +0.532, P23 188 / −4,389, P27 188 /
−4,826 (LSU 52% → 41% of device). Recovery beat the 3–3.5K estimate; the
capture-rank-absorption nuance and the mlab_bits trim diagnosis are recorded
in the wrapper header and probe prose.**

**Thesis.** The routed composed-LSU fit puts the memory system at ≈30.1K ALM
(~72% of device), and its two largest recoverable line items are wide-shallow
flop structures: `l1_mshr`'s metadata plane (4 × 1,299 b, two wide read muxes
— 4,361 ALM for the whole file) and `lsu_mem_if`'s WRITE_Q (`fifo_reg`
4 × ~1,185 b with a head-compacting shift — 2,043 ALM). Both are the worst
possible M10K shape (⌈width/40⌉ ≈ 30+ blocks for a handful of rows) and the
natural **MLAB** shape (32×20 LUTRAM, ~half the device's LABs are
MLAB-capable ≈ 2,095 available, ~190 needed). This campaign lands the
project's pre-named recovery lever — the MLAB primitive wrapper — and
converts both structures, **schedule-free**: async LUTRAM reads keep every
published cycle exactly where it is, so no divergence rows, no TB pin moves,
no sim impact. Estimated net recovery ≈ 3–3.5K ALM (memory system → ~27K;
the SM's paper total ~106% → ~98–99% of device), plus ~10K flops deleted.
Geometry estimates — the refits are the verdict.

## The new primitive: `rtl/prim/prim_ram_mlab` (the load-bearing deliverable)

Simple-dual-port LUTRAM: 1 synchronous write port, 1 **asynchronous**
(unregistered) read port, parameterized WIDTH/DEPTH, mapped to MLABs. Ships
rule 2's four artifacts in one changeset:
1. Behavioral model (async read = continuous assignment off the array).
2. Quartus mapping — `altdpram` instantiation or the MLAB inference
   template with `ramstyle = "MLAB"`; whichever the P16 lesson's test (does
   24.1std actually map it 1:1?) confirms. The inference-vs-explicit
   decision replays P16's discipline: if the template fragments, the
   explicit form is the pre-declared fallback.
3. Standalone fit assertion (**P28**, `rtl/synth/probes/ram_mlab/`) pinning
   MLAB count = ⌈WIDTH/20⌉ at a representative shape, 0 M10K / 0 DSP.
4. Semantics sourced from the Cyclone V handbook, never assumed: write-clock
   discipline, async-read timing, power-up state, and above all
   **same-address read-during-write** — expected UNDEFINED and kept
   unreachable by consumer contract (both consumers below can guarantee it
   structurally; stated as an input contract, the `prim_ram_sdp_be` idiom).
   Ambiguities flagged, not resolved.

## Conversion A — `l1_mshr` metadata plane

`meta_q` (4 × 1,299 b flops) and its two wide read paths become **two
replicated MLAB banks** (one per read consumer — the entry-read port and the
always-published drain-candidate record; LUTRAM's standard dual-read idiom,
~65 MLABs each). Writes: the single allocate, driven to both banks. Reads:
`erd_*` reads bank 0 at the allocate-registered index (async read + the
existing output register keeps the N→N+1 schedule exactly); `drain_meta_q`
reads bank 1 continuously at the registered candidate index. Same-address
RDW is structurally unreachable (an allocate targets a free entry; both
readers read live entries). The file's management logic (valid/chain/
candidate/receipt) is untouched. Schedule: **identical**; the P20-pinned
timelines and the smoke TB's expectations do not move.

## Conversion B — `lsu_mem_if` WRITE_Q

The `fifo_reg` payload becomes a 4-deep MLAB ring (~60 MLABs) under the
existing head-hold discipline: write at tail on record completion, async
read at the head pointer feeding the beat presenter, pop advances the
pointer. The compose/staging slot (where the array's taps merge
byte-enable-qualified) stays in flops — it is the merge surface and is not
queue storage. The read-ordering screen is untouched: the line addresses it
compares move to (or stay in) a narrow flop sideband, exactly as today's
"address vector beside the payload" split already works. Same-address RDW
unreachable (head ≠ tail whenever non-empty; full ⇒ stall). Schedule:
**identical** — `wr_req_stall`, the beat presenter's cadence, and §5.4's
ordering close unchanged.

## What it costs

- **A new wrapper** (4 artifacts + P28 + `fpga_resource_budget.md` entries —
  MLABs surface as ALMs-used-as-memory, so the budget story is an ALM-ledger
  note, not a new M10K row).
- **Collateral re-derivation on a SETTLED unit.** `lsu_mem_if` carries the
  full authored ladder (directed suites, two SVA pairs, 16 mutation arms,
  drift guards, L2 replay, L3 lockstep). A storage swap with identical
  schedules should leave expectations untouched, but the mutant copies must
  be regenerated, any arm whose target clause names the `fifo_reg` shape
  re-derived, and the whole 600+-test sweep re-run — the 2026-08-08
  realignment-pass precedent. `l1_mshr` is smoke-only (window open): cheap.
- **Refits:** P28 (new wrapper), P20 (MSHR), P17 (transport), P23 and P27
  (both compositions) — resource equalities re-pinned (M10K counts
  unchanged; the win shows in ALM), timing gates unchanged (unit zero
  floors; cluster informational).

## Phases

1. `prim_ram_mlab` wrapper + P28 probe (implement/opus; the mapping
   question settled by the P28 fit before anything consumes the wrapper).
2. Conversion A + B (implement/opus, one agent — both are consumers of the
   same new contract), TB/collateral re-derivation, full sweep.
3. Refits P20/P17/P23/P27, harvest, budget + status + arch updates,
   consolidation review, commit.

## Decision Points (user)

1. **Ship the MLAB wrapper?** It is a new `rtl/prim/` primitive with the
   full four-artifact obligation and P16-class mapping risk (recommended —
   it is the named recovery lever, and both conversions plus future staging
   buffers consume it).
2. **MSHR dual-read by replication** (2 banks, ~130 MLABs, schedule-free —
   recommended) vs a shared single bank (fewer MLABs, but the two readers
   must be time-multiplexed: a schedule change on settled timelines).
3. **WRITE_Q as MLAB ring** (drop-in, schedule-free — recommended) vs
   beat-shaped M10K FIFO (the addr-FIFO pattern: ~8 M10K and slightly more
   ALM recovered, but it reshapes the record push/pop and reopens more of
   the settled transport collateral).
