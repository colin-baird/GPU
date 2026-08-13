# Copy-engine RTL bring-up: the global→SMEM mover as second transport client and second scratchpad writer (`calmly-copying-cormorant`)

**Status: EXECUTED 2026-08-12/13 — the copy engine is landed, composed, fit-gated and
realigned; sim == RTL as built, the divergence ledger is empty, the exploration window is
CLOSED at convergence, and the full ladder rebuild is the logged next work item.**

Ratified 2026-08-12 and every decision point held through execution. D1: spec defaults kept
(squeeze later, parameterized). D2: M10K-first — per-lane line-buffer array + `fifo_ram`
command FIFO, ~20 M10K total (user call: the device is ALM-starved and M10K-rich; the budget's
~2 M10K row was capacity arithmetic that ignored port width). D3: second-client face grown on
`l1_cluster`. D4: bounded row window at `COPY_MAX_INFLIGHT + 1`, sim realigned at Phase 4. D5:
butterfly-expressibility check pulled forward into Phase 0. Campaign record:

- **Phase 0 — capture + hygiene** (`e7cdba1`): `--copy-boundary-trace` shipped as the third
  capture stream (`OP_ACCEPT` / `LINE_ISSUE` / `SMEM_ACQUIRE` / `SMEM_RELEASE` / `SMEM_WRITE` /
  `COMPLETION` on the engine's logical clock plus real-cycle `STALL`), schema normative in
  `trace_and_perf_counters.md` §4.7, golden committed. **D5 verdict: CONFIRMED, client write
  form** — exhaustive sweep, 81,722 groups over both modes and every legal alignment, zero bank
  collisions; placement turned out to be *mandatory* rather than an optimization (natural source
  order is outside the butterfly's XOR/force family for 12.5% of LINEAR and 50% of TILE groups),
  so the engine drives the network at identity and the formatter does all the permuting. The
  P14a/P14b harvest-status drift was resolved against the probes README.
- **Phase 1 — unit RTL, window OPENS** (`baa46d1`): `copy_engine.sv` at the D2 geometry with the
  smoke TB in both `--x-assign` modes; `UNTESTED.md` window + `SYNTH-PENDING` entries and the
  Test-Yield row landed with it. Consolidation review of the changeset caught two defects
  pre-commit — the documented row-length input-contract bound was off by 3, and
  `row_ready_next` tested the newest row's unissued count where the front row's was meant
  (pessimism only, now pinned by a TB case).
- **Phase 2 — composition** (`063d9ec`): the `l1_cluster` copy-client face (strict-cache-priority
  slot mux, id-range-disjoint response pops, fill-beat broadcast), the `lsu_cluster`
  pass-through, and `copy_mem_smem_cluster`; the end-to-end flat-memory smoke (5 scenarios,
  seed-swept, both modes, 12,715 assertions per mode) **caught a real data-corruption bug
  pre-commit** — the same-cycle metadata/last-beat read-during-write, fixed by priming the
  formatter off the committed row-ready (C7/D6). Full `rtl_` suite 447/447 in both modes.
- **Phase 3 — fit gates** (`5b51896` … `60cb238`): **P30 GATE CLOSED at the user-signed −0.65 ns
  floor** (~140 MHz standalone; raised-effort basis from round 6) — six schedule-invariant
  rounds, **−5.943 → −0.602, ALM −32%**, final **18 M10K / 0 DSP / 0 MLAB / 5,979 ALM / 3,270
  regs**, every round's port trace bit-identical to round 1's; the residual at the floor is the
  SM-level `stall`-broadcast family already deferred at the tensor cluster. **P31 harvested
  ACCEPTED** — 135 M10K exact (18 + 85 + 32, every term fit-measured) / 0 DSP / 164 MLAB /
  29,386 ALM / 36,199 regs, timing informational at −3.687 with the worst family recorded as a
  finding: pre-registered cone (c), the two-client read slot, i.e. §5.3.4's combinational-yield
  contract itself — an integration-phase item beside the stall class. **P23/P27 re-fits
  ACCEPTED**, every hard gate exact (40 M10K / 151 MLAB and 85 M10K / 164 MLAB): the face cost
  no storage, as pre-registered.
- **Phase 4 — one-time sim realignment, window CLOSES** (`0e22216`): every ledger entry
  dispositioned from the RTL as built (table below) — C1/C2/C4 confirmed zero-content, C3/C5/C6/C7
  realigned. Spec: §2.7.2 gained the **row-length legality rule** (a row's covering-line count
  ≤ `copy_engine_max_inflight`, `L ≤ 900` at the defaults, `PANIC_COPY_DESC` at issue; closed
  form = a worst-row probe over `min(R, period)` rows, hoisted to `isa::copy_row_lines`), §4.6.2
  the write-cadence floor and its exceptions, and §5.3.4/§5.6 were reconciled to the same-cycle
  metadata/last-beat contract; `copy_engine_max_inflight` is now required to be a power of two
  (the ring allocator made the radix load-bearing). The rule's **first catch was the shipped
  attention-decode kernel** (2,048 B rows = 16 covering lines against a budget of 8), reshaped
  to R rows of 256 B — byte-for-byte the same copy, outputs bit-exact. The pass also found and
  fixed a **pre-existing panicked-`CPASYNC` dispatch leak** (a faulting descriptor was still
  dispatched and counted after the panic latched — alignment and OOB faults hit the same path —
  wedging the panic drain into its timeout; now issue-consumed per the `EBREAK` idiom).
  Gates: `check` 661/661, workload sweep 25/25, all lints green. Measured cost:
  `matmul_shared_cc` **+1.6%**, GPT-2 flagships **+0.0…+0.2%**, all 14 non-copy benches
  **exactly 0**.
- **Phase 5 — closeout**: this banner plus the `project_status.md` rewrite (bring-up narrative,
  probe rows P30/P31 and the P23/P27 re-fits, flagship re-pins, resource position) and the docs
  sweep across both trigger tables. The **ladder rebuild** is the logged next work item, its
  enumeration in `UNTESTED.md` and § Test posture below.

**Registered divergences — FINAL dispositions.** *Legend, because the labels collide:* this
plan's `C1`–`C7` are divergences and its `D1`–`D5` are decision points, while the shipped RTL
header and `rtl_arch.md` speak a **different** `D1`–`D6` — those are the settled artifact a
reader of the RTL will find, and the map is **not** the identity.

| # | Divergence as registered | Final disposition (Phase 4, `0e22216`) |
|---|---|---|
| **C1 → D1** | `rd_slot_staged` peek pre-flop (sim) vs post-flop (RTL) | **Confirmed zero-content.** The cluster taps the cache's own combinational staging term, so the RTL yield carries the sim's pre-flop information on the same cycle. `lsu_mem_if` AMBIGUITY 1 settled; no sim change |
| **C2 → (no D)** | Line arrives whole at the response pop vs four 256-bit beats | **Confirmed zero-content** — the sim's receipt *is* the last beat. Retired before the RTL header's ledger was written, which is why it has no D number |
| **C3 → D5** | Unbounded row deque vs a bounded row window | **Realigned**: the sim carries the `COPY_MAX_INFLIGHT + 1` window (D4's bound). It binds on neither side, because C5's residency rule keeps every live row holding a buffer. Spec §4.6.2 *Row window* |
| **C4 → D4** | Write presentation reaches the banks `WNET_LAT = 2` behind the client edge | **Confirmed zero-content.** Both `comp_valid_q` and the §6.5 drain predicate fire at the PRESENTATION on both sides, so each calls a descriptor done at the same edge; moving either to the landing would change what `CPWAIT` means, not what the model measures |
| **C5 → D2** | Slot freed at the response pop vs held until its row is WRITTEN | **Realigned**: the budget bounds **resident** lines, not outstanding reads. Spec §4.6.2 *Line buffers* — and the origin of the §2.7.2 row-length legality rule |
| **C6 → D3** | Back-to-back ready rows write with no gap vs a 2-cycle formatter re-prime bubble | **Realigned** (the bubble is modeled; spec §4.6.2 *Write cadence*). The pre-named remedy — prime the next row on the current row's last presentation — was not taken |
| **C7 → D6** | First buffer read primes at the pop vs at the COMMITTED row-ready | **Realigned**, acquire path only: +1 cycle per row (pop+3, not pop+2), free between back-to-back ready rows where C6's bubble already covers it. Found as a real corruption by the composed smoke rather than by reasoning; remedy if a workload ever needs the cycle back is a lane-wise write-to-read bypass on the buffer file |

**What the plan got wrong.** Five things, worth the record because four of them were only
settled by a fit or a gate.

1. **The M10K budget row was capacity arithmetic** — ~2 blocks for 1 KB of line buffers,
   ignoring that an M10K SDP tops out at ×40 and the read face is 512 bits wide. Ratification
   re-priced it at ~20 (16 lanes + 4 FIFO) and the fit landed **18**, the fitter width-packing
   the same-control lanes into 14 blocks. Two width errors in sequence, in opposite directions,
   neither predictable from capacity: the storage estimate class this project keeps re-learning.
2. **"Real kernels stage rows ≤ ~512 B" was false, and it was load-bearing** — it is the
   sentence that made the legality bound (option (a)) look free. The shipped attention-decode
   kernel staged **2,048 B** rows, so the new rule faulted a kernel already in the tree and
   forced a descriptor reshape. The rule survives, and the reshape is byte-for-byte the same
   copy with bit-exact outputs, but the claim that made the choice cheap was simply not checked
   against the corpus before it was made.
3. **The pre-sketched formatter output-rank remedy was refuted by the actual path shape** —
   the binding cone already *terminated* at the record bus, so a rank there would have cut after
   the last gate and bought a `WNET_LAT + 1` divergence for no timing gain. What bound instead
   was the per-record **full-width destination arithmetic**, which the plan never named; the row
   rotate, which it did name and pre-register, never appeared in a violator list.
4. **The timing campaign needed six rounds against the plan's implicit one** ("remedies named
   now, built only if a fit round demands them"). Each round taught something different and none
   of it was in the plan: staging the formatter exposed the staging cycle; splitting the
   datapath exposed the control chain steering into it; registering the predicate exposed the
   predicate's own recurrence; ending the recurrence left fan-out and launch. It closed on a
   signed floor, not at 150 MHz.
5. **The "one-cycle margin" claim adopted mid-campaign was wrong, and it cost a real corruption
   bug.** The transport presents a read's metadata head and its last fill beat on the *same*
   cycle; the unit header claimed a cycle of margin, and the unit TB's transport model was
   written to match the header rather than the transport — so the golden model shared the DUT's
   error and the unit smoke was structurally blind to it. The composed flat-memory smoke under
   seed sweep caught it (3 of 9 seeds), which is the second time that pattern has paid in this
   tree after the L1 campaign, and the second instance of the rule-2 bug class: **a model built
   from the same assumption as the design tests nothing.**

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

The ledger ran to **C1–C7**, and its **final dispositions — with the C→D map onto the
shipped RTL header's own `D1`–`D6` — are the table in the closeout banner at the top of this
file.** Four entries were registered here at ratification (C1–C4), C5 and C6 at the Phase-1
landing, and C7 when the composed flat-memory smoke turned a suspected margin into a measured
corruption. Every divergence landed in the ledger when found; the sim realigned **once**, at
Phase 4, never incrementally — which is what the small-divergence policy asks for, and it held:
three of the seven turned out to be zero-content and were confirmed rather than assumed.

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

**Phase 4 — one-time sim realignment.** Resolve the whole ledger as it stands at
convergence (C1–C4 as registered here, plus C5–C7 as accrued): confirm or realign, spec
RTL-note blocks updated, reference traces checked, regression green. This is the convergence event that **closes the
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
