# Copy-engine RTL bring-up: the global→SMEM mover as second transport client and second scratchpad writer (`calmly-copying-cormorant`)

**Status: RATIFIED 2026-08-12.** D1: spec defaults kept (squeeze later, parameterized). D2: M10K-first — per-lane line-buffer array + `fifo_ram` command FIFO, ~20 M10K total (user call: the device is ALM-starved and M10K-rich; the budget's ~2 M10K row was capacity arithmetic that ignored port width). D3: second-client face grown on `l1_cluster`. D4: bounded row window at `COPY_MAX_INFLIGHT + 1`, sim realigned at Phase 4. D5: butterfly-expressibility check pulled forward into Phase 0.

> Terminology: this plan deliberately says **copy engine**, not "streamer". The repo
> reserves "streamer" for the tensor SMEM *read* streamer inside `tensor_stage`
> (spec §4.6.1); the asynchronous global→SMEM mover is the **COPY unit / copy
> engine** (spec §2.7, §4.6.2). Both hold SMEM port grants, so the two names must
> stay apart in every doc and module header this plan produces.

## Thesis

The copy engine is the next unit because it is the **second, already-designed-for
client of two contracts that just settled**:

- `lsu_mem_if`'s shared read slot, id space `[NUM_MSHRS, NUM_MSHRS +
  COPY_MAX_INFLIGHT) = [4, 12)`, and the combinational `rd_slot_staged` peek are
  all in the tree, fit-confirmed, and **unexercised** — `UNTESTED.md` carries
  "`rd_slot_staged` has no second client" as an open gap, and `lsu_mem_if.sv`'s
  AMBIGUITY 1 block explicitly defers the two-client wiring to "when the copy
  engine exists".
- `smem_unit`'s engine write edge (`ENG_WRITE_CLIENT`, the `eng_cl_*` client
  group, the `eng_acquire`/`eng_owned_q` grant protocol) is implemented,
  lint-clean in both parameter values, and **TB-driven** — the replay harness
  already preloads the scratchpad through this exact edge.

Building the real driver of both faces now — while the LSU realignment is fresh
and before any further reshape — follows the killdeer sequencing argument: a
settled contract's real producer is cheapest to build while the contract's
rationale is still loaded. It also converts two provisional TB-driven faces into
verified RTL edges, and closes the §5.3.4 two-requester arbitration gap that no
existing gate can exercise.

The sim side is fully settled: `CopyEngine` (sim/src/timing/copy_engine.cpp) has
closed-form unit tests, arbitration/backpressure/memory-path suites, and the
synthetic `copy_engine_smoke` kernel. The functional model, ISA, and spec are
final. This is a pure RTL translation with one sim-side prerequisite (boundary
capture, Phase 0).

## Boundary contracts

### Downstream — exists, closed

**External memory transport (spec §5.3.4, timing_discipline row 24).** The engine
is an id-range client of the L1-owned port: it stages a 128 B-aligned line read
with id `NUM_MSHRS + slot` only on cycles the cache leaves the shared read slot
free; it pops response-metadata heads whose id falls in its range (the L1 skips
them); it captures the four 256-bit fill beats for its ids into its line
buffers; **a read's completion receipt is its last beat**. RTL counterparts:
`lsu_pkg.sv` (`MAX_READ_IDS = 12`, `MEM_ID_W = 4`), `lsu_mem_if.sv` (`rd_req_*`,
`rd_resp_*`, `fill_beat_*`, `rd_slot_staged`), and the id screens in `l1_mshr` /
`l1_fill_skid` that already pass copy-range traffic by untouched.

Structural gap: the transport's client face is **internal to `l1_cluster`** —
today only `mem_rd_slot_staged` is exported. Phase 2 must add the second-client
face and the priority mux (decision D3), honouring AMBIGUITY 1: RTL's
`rd_slot_staged` is post-flop (reports the claim *this* cycle), so the engine's
yield decision is combinational, one cycle earlier than the sim's pre-flop peek,
in the cluster that muxes the two clients onto the slot wires.

**Scratchpad write port (spec §5.7, row 25).** Registered grant `eng_owned_q`
held by the engine + combinational backward `eng_acquire`, ORed by `smem_unit`
into its store-pop gate; absolute priority over `SHST`, same-cycle tie to the
engine; the engine reads `eng_wr_port_busy_q` first so an in-flight `SHST`
bank-conflict serialization always drains — the engine never truncates one.
Payload form (default, `ENG_WRITE_CLIENT = 1`): one presentation = 16 × 42-bit
`{valid, row[8:0], data[31:0]}` records in source-slot order + 4-bit butterfly
`mode`/`value`, landing on the bank ports **2 cycles later** (`WNET_LAT`), one
conflict-free bank-row group (64 B at 16 banks) per port-owned cycle. The
engine's write enable is *not* re-gated inside `smem_unit` — exclusivity is an
input contract (an SVA obligation at settle). Single-port fallback ordering:
streamer > engine > SIMT.

### Upstream — provisional, TB-driven

These faces belong to units that do not exist in RTL yet; the unit TB honours
their producer contracts, and each is flagged provisional in the module header:

- **Dispatch accept (row 7):** the pull-model descriptor accept — warp id, `G`,
  `D`, `S`, packed `{L, R, mode}` — snapshot at accept; legality already
  guaranteed by the issue-stage `PANIC_COPY_DESC` gate, so the RTL engine
  assumes legal descriptors.
- **Scheduler occupancy gate (row 25c):** exported committed
  `fifo_size`/`fifo_pushes` counts (the `WAIT_COPY_FIFO_FULL` inputs).
- **Completion decrement (row 26):** a registered one-per-cycle per-warp
  decrement pulse, fired when a descriptor's **last SMEM write commits**,
  strictly in FIFO arrival order.
- **Writeback-stall freeze (row 16):** a `stall` input applied at the **top of
  evaluate** — the engine is the one unit whose freeze must gate its response
  pop and read-request staging, not just its commit (`wr_en && !stall`).

## The unit

`rtl/core/copy_engine.sv` (+ `copy_pkg.sv` if constants warrant), mirroring the
sim's single-stage boundary. Internals:

1. **Command FIFO** — depth `copy_fifo_depth` (16) of ~130-bit descriptor
   records `{warp, G, D, S, L, R, mode}` (~131 b: 3+32+32+32+16+12+4; `D` kept
   full-width — the clamp-tolerant OOB drop is a per-group compare, not a
   stored-width trim). Form (D2): `fifo_ram` at this width ⇒ ⌈131/40⌉ =
   **4 M10K**, ~zero fabric; `fifo_reg` (~2,100 FFs) rejected at 92% device
   ALM.
2. **Row walker / AGU** — head-descriptor row stepping (`base += S` per row —
   incremental adders only, **no DSPs**; the device is at 112/112), covering
   line-read issue (≤1/cycle, only when `rd_slot_staged` is low and a line slot
   is free), pipelined across rows, **no residency check / no line reuse** (a
   spec-pinned performance property, reproduced not fixed). The sim's unbounded
   row deque becomes a **bounded circular row window** — see D4.
3. **Line-buffer file** — `COPY_MAX_INFLIGHT` (8) × 128 B, beat-written (256 b,
   id+index tagged, single-cycle guaranteed-accept) and group-read (512 b = one
   bank-row group at 16 banks). Geometry (D2): **16 × `prim_ram_sdp
   #(WIDTH 32, DEPTH 16)` = 16 M10K**, one wrapper per word lane — the
   `l1_bank_array` precedent. Entry address `{slot[2:0], group[0]}`; a fill
   beat writes 8 lanes (even beats → lanes 0–7, odd → 8–15, plain word writes,
   no byte enables); a group read hits all 16 lanes for 512 b in one cycle,
   sustaining the §5.7 one-group-per-port-owned-cycle contract. M10K SDP tops
   out at ×40, so *any* single-cycle 512-bit read face costs ≥ 13 blocks
   regardless of organization; per-lane's 16 buys formatter alignment for +3.
   Depth 16 of the native 256 (~6% block utilization) is the accepted trade on
   this M10K-rich / ALM-starved device. No cross-port RDW hazard by
   construction: a slot is group-read only after its last beat landed
   (row-complete gate) — an SVA obligation at settle.
4. **SMEM write formatter** — turns one 512-bit group + its destination address
   into the 16-record client presentation plus butterfly `mode`/`value`. LINEAR
   is a rotation by `(D>>2) & 15`; TILE is the §2.2 self-keyed XOR swizzle
   (`isa::copy_tile_dest_addr()` is the normative closed form — shifts and XORs,
   no multiplies). Whether both patterns are expressible as a single
   `(mode, value)` per presentation is verified **first**, on paper + a
   directed check, before the client form is committed — see D5.
5. **Grant/completion FSM** — request the port only when the front row is fully
   landed; hold across back-to-back ready rows; release when no row is ready;
   fire the completion pulse on the last group of the last row.

Pre-sketched timing remedies (named now, built only if a fit round demands
them): register the formatter output rank (one extra cycle of engine-internal
latency, invisible to the grant protocol — the engine self-serializes by
grant, but it must then account `WNET_LAT + 1`); band the 672-bit record bus
enable cone the way `fifo_reg`'s `EN_REPL` does; split AGU line/group adders.

## Composition

- **`l1_cluster` second-client face (D3):** grow ports `copy_rd_req_valid/addr/slot`
  (muxed onto the transport's read slot under strict cache priority,
  combinational, per AMBIGUITY 1), copy-range response-metadata head + pop, and
  fill-beat broadcast (beats are id-tagged; the engine snoops its range,
  `l1_fill_skid` keeps screening as today). `lsu_cluster` passes the face
  through. This changes two CLOSED fits' port lists — P23/P27 are re-fit in
  Phase 3 with resources pinned unchanged.
- **New composed node** `copy_mem_smem_cluster` (name at implementation):
  copy engine + `lsu_cluster` + `smem_unit`, the copy path end to end. The TB
  drives the accept face and the SIMT/L1 faces, models external memory with the
  shared `avalon_slave.h`, and checks descriptor bytes land in the bank arrays —
  the flat-memory-smoke pattern that caught two corruption bugs in the L1
  campaign, run under seed sweep in both X modes.

## Resource and timing posture

The budget row's old ~2 M10K was capacity arithmetic; port width is the real
cost driver (M10K SDP ≤ ×40), and the ratified D2 geometry prices at
**~20 M10K, 0 DSP** (16 line-buffer lanes + 4 FIFO) — negligible against the
device's ≈557 blocks with ~171 committed in the built clusters. MLAB was
considered and rejected: a 512-bit face costs ~26+ MLABs, each occupying a LAB
of fabric the 92%-ALM design cannot spare. ALM adder: formatter + AGU + FSM,
low thousands; the two watch cones, pre-registered for P30's `expected.json`,
are the **row-offset word rotator** (source words straddle two buffer entries
whenever `(G + r·S) mod 128 ≠ 0`; a one-entry hold register + 0–15-word rotate
over 512 b, intrinsic to the formatter under any storage geometry) and the
672-bit record-bus enable cone. **0 DSPs is a hard design rule.** The budget
row moves estimate → fit-confirmed at P30 harvest. Timing: 150 MHz hard gate
for the standalone probe (leaf-unit policy); composed-node timing informational
(cluster policy, P10/P12/P23/P27 precedent).

Perf context carried, not re-litigated: outstanding-read depth is measured
saturated at 2–4 (depth 8 carries margin, not bandwidth); flat-copy kernels are
a measured negative. Neither changes the spec defaults this plan implements
(see D1).

## Registered-divergence candidates (small-divergence policy)

| # | Sim | RTL | Disposition |
|---|-----|-----|-------------|
| C1 | `rd_slot_staged` peek is pre-flop (blocks same evaluate) | Post-flop; engine yields combinationally one cycle earlier at the mux | Expected benign; verify in Phase 4 realignment; spec AMBIGUITY 1 note updated. Phase 2 wiring note: the cluster taps the cache's combinational STAGING term (`ms_alloc_valid && !ms_alloc_merge`) as the yield, giving the RTL peek the same information at the same time as the sim's pre-flop peek — likely a zero-content divergence; confirm (don't assume) at Phase 4 |
| C2 | Line arrives whole at response pop (no beats modeled) | Four 256-bit beats; row-complete = last beat of last line | Should be cycle-equivalent (sim's receipt *is* the last beat); confirm, else register |
| C3 | Row window is an unbounded deque | Bounded circular window (walker stalls when full) | Bound chosen in D4; sim realigned to the same bound at convergence |
| C4 | Write presentation reaches banks same evaluate | `WNET_LAT = 2` (+1 if the formatter rank is added) behind the client edge | Engine self-serializes by grant, so cadence is unchanged; completion timing shift, if any, registered. Covers BOTH consumers of the last-presentation event: `comp_valid_q` and `busy_q` (the §6.5 drain predicate) — each falls 2 cycles before the row is physically in the banks |

| C5 | Line-buffer slot freed at the response pop (buffers carry no data, so 8 outstanding *reads* sustain) | Slot held until its row is WRITTEN (buffers carry real bytes), so 8 *resident* lines sustain | Registered at Phase 1 landing; physically forced; realign the sim's slot lifetime at Phase 4 |
| C7 | A row's first buffer read primes the cycle the row becomes ready (buffers carry no data) | Prime keys off the COMMITTED row-ready, one cycle later — the transport presents a read's metadata head and its LAST fill beat on the same cycle, so the beat's write must commit before the first entry read (else same-address RDW returns stale data) | +1 cycle per row on the acquire path. Found by the composed flat-memory smoke as a real corruption (see Test-Yield Log 2026-08-12); remedy if a workload ever needs the cycle back: lane-wise write-to-read bypass. Realign at Phase 4 |
| C6 | Back-to-back ready rows write with no gap | A row following a ready row inside one grant window pays a 2-cycle formatter re-prime bubble (free on a cold acquire) | Registered at Phase 1; remedy pre-named (prime the next row on the current row's last presentation); DRAM-bound in practice — realign or remedy at Phase 4 |

Every divergence lands in this ledger when found; the sim realigns **once**, at
Phase 4, never incrementally.

**Spec gap — RESOLVED 2026-08-12 (user decision): option (a), the legality
bound.** Spec §2.7.2 gains the rule "a row's covering-line count must not
exceed `copy_engine_max_inflight`" (`L ≤ 900` at defaults; parameter-scaled),
violation = `PANIC_COPY_DESC` at issue like the other shape rules. The spec
text and the sim functional-model/issue-gate check land at Phase 4 alongside
the realignment (one sim-change point); until then the unit header carries the
bound as the documented input contract. Original statement of the gap, for the
record: holding a
row's covering-line buffers until the row is written whole (the C5 lifetime,
which is also the no-RDW argument) bounds legal row length at
`L ≤ 900` bytes — `⌈(offset + L)/128⌉ ≤ COPY_MAX_INFLIGHT`, worst word-aligned
offset 124 — while spec §2.7.1
allows `L` up to 65,535; a longer row wedges the walker (slots free only at
row-write, the row writes only when fully landed). The timing model never hits
this because its line buffers carry no data. Options: (a) spec legality bound
(reject at issue with `PANIC_COPY_DESC`, the cheap and honest fix — real
kernels stage rows ≤ ~512 B); (b) sub-row chunking in the walker (arbitrary
`L`, bounded buffers, write-cadence divergence to realign); (c) group streaming
before row-complete (weakens the no-RDW-by-construction argument). The unit
header carries the bound as an unguarded input contract until the call lands.

## Phases

**Phase 0 — sim-side boundary capture + doc hygiene.** Add
`--copy-boundary-trace` as a **third capture stream** (the tensor stream's
parser is pinned; new record kinds there would break every existing replay).
Records: `OP_ACCEPT` (descriptor at accept), `LINE_ISSUE` (with `row_seq`, so
memory-trace ids correlate back to (descriptor, row, line) — the AGU is the
highest-value cross-check and currently has no capture at either boundary),
SMEM grant/write events (acquire/release/group, the highest-divergence-risk
edge), `COMPLETION`, and `STALL` (COPY is a frozen unit; logical/real join with
the real-cycle memory stream goes through this stream's STALL records — pinned
in the schema *before* the emitter is written). `CopyEngine::set_boundary_trace()`,
schema section in `trace_and_perf_counters.md` §4, golden dump committed.
Also in Phase 0: the **D5 expressibility check** (paper derivation + a directed
check against the existing `smem_unit` TB collateral and `smem_routed_bank()` —
LINEAR rotation and the TILE XOR swizzle expressed as `(mode, value)` per
presentation, or the dedicated-form fallback invoked before any formatter RTL);
and resolve the P14a/P14b harvest-status drift between `rtl_arch.md`
(SYNTH-PENDING) and `UNTESTED.md` (harvested, gate closed) against
`rtl/synth/probes/README.md`. *Gate: sim regression green; capture
byte-identical across runs; D5 verdict recorded.*

**Phase 1 — unit RTL (exploration window OPENS).** `copy_engine.sv` in the
D5-verdict form + storage per D2, smoke TB
`tb_copy_engine` in both `--x-assign` modes (descriptor in → records/handshake
out against hand-computed expectations), `UNTESTED.md` window + SYNTH-PENDING
entries, Test-Yield Log row for the smoke-authoring pass. *Gate: L0 tree-wide;
smoke green in both modes.*

**Phase 2 — composition.** `l1_cluster`/`lsu_cluster` second-client face (D3),
the composed node, end-to-end flat-memory smoke under seed sweep (both modes,
LINEAR + TILE, byte-exact against the functional model's copy loop), plus the
full existing `rtl_` sweep — the L1/LSU TBs re-run against their changed
cluster faces. *Gate: full `rtl_` suite green in both modes.*

**Phase 3 — fit gates.** P30 `copy_engine` standalone: resources exact
(equalities from wrapper sums), 150 MHz hard, `expected.json` prose carrying
the formatter-cone watch item and pre-sketched remedies. P31 composed node:
resource equality = sum of children, timing informational. Re-fit P23/P27:
resources pinned unchanged (the face is wires + one mux). Budget rows →
fit-confirmed; timing rounds fix-or-revert against the pre-sketched remedies
only. *Gate: all harvests ACCEPTED; SYNTH-PENDING cleared.*

**Phase 4 — one-time sim realignment.** Resolve C1–C4 (+ anything the ledger
accrued): confirm or realign, spec RTL-note blocks updated, reference traces
checked, regression green. This is the convergence event that **closes the
exploration window.**

**Phase 5 — closeout.** Docs sweep per both trigger tables (spec §2.7/§4.6.2/
§5.3.4/§5.7 RTL notes; `rtl_arch.md` new files + face changes;
`fpga_resource_budget.md`; `project_status.md` rewrite — probe rows, bring-up
narrative, divergence ledger, Test-Yield Log rows including zero-yield;
`UNTESTED.md`), consolidation review over the full range, commit. Plan →
`archived/`. The **ladder rebuild** (below) is then the logged next work item,
per settle-first — deferred, not diluted.

## Test posture (settle-first)

Window OPEN Phases 1–3: L0 everywhere, smoke TBs, the composed flat-memory
smoke, and the existing suites are the mechanical gates. No directed L1 suites,
SVA, mutation arms, or lockstep models until settle. Owed at settle, enumerated
now so the authoring dispatch is written once against the final shape:

- **In-order per-warp completion** — the spec's explicit RTL obligation with
  *no functional-sim symptom*; directed TB + SVA on the completion stream, plus
  the L2 `COMPLETION` record check.
- **Top-of-evaluate freeze** — stall asserted mid-burst must freeze the
  response pop and read staging, not just commit.
- **Id-range disjointness + inertness** — engine never touches `[0, NUM_MSHRS)`;
  an idle engine perturbs nothing (all-zero counters property).
- **Grant protocol** — exclusivity SVA the `smem_unit` header demands of its
  driver; never-truncate-an-SHST; hold across ready rows; release timing.
- **Neighbor-contract SVAs** (consolidation-review findings) — the transport
  presents a read's metadata head and its LAST fill beat on the SAME cycle
  (the Phase 2 corruption's root contract; assert the presentation timing at
  the transport face so a transport change re-fires loudly), and every
  presentation's valid records must occupy distinct banks (reference model and
  DUT placement both currently overwrite/OR silently on a collision — assert
  bijectivity on both sides). Also from the Phase 2 review: an **SHST-throughput
  ceiling pin** in the settle-time suite — the engine's grant hold has only
  coverage FLOORS today (`grant_over_queue_ > 0`), so a regression that widened
  the per-row idle hold (it blocks the SIMT store pop) would pass silently; and
  the **`comp_valid_q`-during-stall** question — the pulse is deliberately not
  stall-gated (its consumer sits outside the writeback freeze in the sim), but
  a pulse raised the cycle before `stall` asserts presents one cycle into a
  frozen consumer; adjudicate against the sim at L3 lockstep.
- **No-line-reuse traffic** — dense descriptors re-fetch per row (property,
  not bug).
- **AGU correctness** — LINEAR + TILE against `isa::copy_tile_dest_addr()`,
  including the ×-line-straddle covering-read count.
- **L2 replay** at the unit and composed edges from the Phase 0 capture;
  **L3 lockstep** vs the sim `CopyEngine` with storm coverage of backpressure
  (write-port denial, slot exhaustion, stall storms).

Timing claims to enumerate in that dispatch: ≤1 line issue/cycle; ≤1 response
pop/cycle; one group per port-owned cycle; grant acquire/release = 1 cycle
each; completion ≤1/cycle in FIFO order; cache priority on the read slot.

## Decision points

All resolved at ratification (2026-08-12):

- **D1 — depth parameters. RESOLVED: spec defaults** (`copy_fifo_depth = 16`,
  `COPY_MAX_INFLIGHT = 8`; the id space already reserves 12; measured DRAM
  saturation at 2–4 outstanding means depth is margin). RTL fully
  parameterized so a later resource squeeze re-prices with one probe re-run.
- **D2 — storage geometry. RESOLVED: M10K-first.** Line buffers = 16 ×
  `prim_ram_sdp #(32, 16)` per-lane array (16 M10K); command FIFO =
  `fifo_ram` at ~131 b (4 M10K). Rationale: M10K SDP width caps at ×40, so
  the 512-bit group-read face costs ≥ 13 blocks under any organization —
  the old ~2 M10K budget row was capacity-only arithmetic. The device is
  M10K-rich (~171 of ≈557 committed) and ALM-starved (92%), so MLAB (a LAB
  of fabric per block) and `fifo_reg` (~2,100 FFs) are both rejected.
- **D3 — mux placement. RESOLVED:** second-client face grown on `l1_cluster`
  (transport stays internal, mirrors "the L1 owns the port").
- **D4 — row-window bound. RESOLVED:** `COPY_MAX_INFLIGHT + 1` rows, walker
  stalls when full; sim realigned to the same bound in Phase 4 (C3).
- **D5 — client vs dedicated write form. RESOLVED: verify first, in Phase 0.**
  Confirm LINEAR rotation + TILE swizzle are expressible in the butterfly
  `(mode, value)` control family before any formatter RTL. Fallback (one
  parameter, already implemented and lint-clean in `smem_unit`): the
  dedicated `eng_wr_*` group.

  **Verdict (checked 2026-08-12): CONFIRMED — client form.** The butterfly's
  sole identity setting is `(mode, value) = (0, 0)`; slot order is a packing
  convention, so the engine places each word into the slot equal to its
  destination bank and drives the network at constant identity — all
  permutation lives in the formatter's placement/rotate network, which the
  source-offset extraction requires anyway. Natural-source-order routing is
  NOT in the XOR family (12.5% of LINEAR / 50% of TILE groups covered), so
  placement is mandatory, not an optimization. Exhaustive sweep: 81,722
  groups across both modes and all legal alignments, zero bank collisions,
  whole-descriptor bijectivity holds. Per-record rows are load-bearing
  (LINEAR groups span up to 2 rows, TILE up to 4 — the dedicated form's
  shared-row broadcast could not express this); partial-valid presentations
  are legal and common (minima: 1 valid record LINEAR, 4 TILE). Formatter
  obligations carried to Phase 1: `mode = value = 0` always; slot = dest
  bank; per-word `row = (d >> 6) & 0x1FF`; **valid cleared for `d ≥ 32768`
  (OOB) — the 9-bit row field truncates silently, so an undropped OOB record
  aliases into a live row (highest-severity obligation)**; valid bits never
  X; drive invalid records' row/data to zero for X-mode parity. Risk 1 does
  not fire; `smem_unit_eng_dedicated` stays a lint-only arm. One wording fix
  owed when Phase 1 touches `smem_unit`'s header: its "TILE rows are
  in-family by descriptor legality" line is true only read as
  *conflict-free*, false read as butterfly-*in-family* — reword to
  "conflict-free".

## Non-goals

No `CPWAIT`/scheduler RTL, no scoreboard RTL, no operand-collect face beyond
the TB (those wait for their own units); no L1-coherent engine reads, no line
reuse, no fence, no new instructions (spec v1 exclusions); no change to spec
defaults; no ladder rebuild inside this plan (owed at settle, logged); no
touching the stale P4/P9/P10/P12 re-fits (separately owed).

## Risks

1. **D5 fails** (TILE not expressible per-presentation) → dedicated-port form;
   costs the bank-port mux already fitted in the `smem_unit_eng_dedicated`
   variant, no schedule impact.
2. **Formatter cone misses 150 MHz** → pre-sketched register rank (C4 covers
   the bookkeeping).
3. **P23/P27 re-fit moves** → the face was supposed to be wires + one mux; a
   resource move is an inference finding, fix-or-revert.
4. **Capture schema churn** → schema pinned in Phase 0 against
   `timing_discipline.md` rows 7/24/25/26 before the emitter lands; a boundary
   that can't be expressed as a wire-level record stops the line (forcing-
   function rule).
5. **Worker availability** stalls Phase 3 → phases 0–2 are fully local;
   submit-and-poll, never block.
