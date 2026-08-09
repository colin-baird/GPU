# RTL bring-up of the LSU front end: AGEN, coalescer, gather buffers (`keenly-coalescing-killdeer`)

**Status: RATIFIED 2026-08-08 — all four decision points resolved by the user
as recommended: (1) gather buffer file IN scope; (2) block-RAM storage both
places (beat-shaped M10K addr FIFO + byte-enable M10K gather RAM); (3)
`NUM_WARPS = 8` default for units and probes; (4) AGEN emits the shared-memory
push face now, TB-terminated until SMEM integration. EXECUTED 2026-08-08/09:
all five units landed and composed; P24/P25/P26 closed at +1.144 / +1.272 /
+0.144 after a three-round timing campaign (see the probes README and
project_status.md for the round history and the two standing lessons); P27
resources closed at 85 M10K exact / 0 DSP, timing informational per the
composed-cluster posture; the round-3 refit failed to ROUTE at standard
effort/default seed (congestion, not capacity — resources clean at 54% ALM /
85 M10K exact), disposition a pending user call at closeout. The plan's
26-block gather-RAM estimate was refuted by the P26 fit (byte-enabled M10K
packs at ×32 → 32 blocks); end-to-end constants and the divergence ledger are
in project_status.md § RTL Bring-Up Status.**

**Thesis.** The L1 data cache is composed and gated (`l1_cluster`, P23). Its
client face — the registered command slot, `cmd_stall`, the `done/retry`
outcome pulses, and the gather writeback port — is exactly the contract the
coalescing unit was specified against (§5.3.3), so the next rung of the SM is
the three units that stand between dispatch and that face: **address
generation (§5.1), the coalescing unit (§5.2), and the load gather buffer
file (§5.2.1)**. Composing them onto `l1_cluster` produces `lsu_cluster` —
the first DUT that runs the *entire* global-memory datapath: a warp's operand
vector in, Avalon beats out, a 32-lane writeback packet back. That is the
last cluster before the runner RTL backend's memory half becomes real.

**Why now (sequencing argument).** The L1's client contract just settled
(memoryless slot, retry causes, acceptance cadence). Building its one real
producer immediately — while the contract's rationale is fresh and before any
realignment bakes the sim to it — is the cheapest time to discover a
client-side mismatch. The composed flat-memory smoke precedent (P23 caught
two data-corruption bugs no unit TB could see) says the composed rung is
where this pays.

## Boundary contracts

**Downstream (exists, closed):** `l1_cluster`'s client face, verbatim. The
coalescer drives `cmd_*_q` as its own flop outputs, holds them under
`cmd_stall`, re-presents on `cmd_retry_q` (LINE_PINNED / TAG_STALE), and
advances its residual mask only on `cmd_done_q && !cmd_retry_q`. The gather
file consumes `wb_valid_q / wb_data_q / wb_mask_q / wb_tag_q`. `cmd_tag_q`
carries the claiming warp's id (low bits of the 16-bit opaque tag); all other
writeback metadata (dest reg, expected mask) is latched in the gather file at
claim, so the tag stays minimal.

**Upstream (provisional, TB-driven):** the dispatch/operand-collect boundary
does not exist in RTL. AGEN's input face is the sim's `accept(DispatchInput)`
shape as wires: one operation presented registered —
`{op_valid_q, warp_id, dest_reg, is_store, is_shared, size, signed,
active_mask[31:0], base[32][31:0], imm[31:0], stdata[32][31:0]}` — with two
producer-owned contracts the TB (and later the operand collector) honors:
the operand vectors are **held stable while AGEN is busy** (the wide
registers belong upstream; AGEN keeps no copy), and operations are **spaced
by at least the addr-gen latency** (the scheduler's `unit_busy_[LDST]`
countdown, §5.1 — asserted in TB, not enforced in logic). This face is
provisional until operand-collect bring-up and is flagged as such in the
module header.

**Sideways (decision point 4):** shared-memory ops (`SHLD`/`SHST`) share the
AGU in the sim and route to a second FIFO (§5.7 / spec §2.4 pipeline
routing). Proposed: AGEN emits the same beat/meta push face twice, selected
by `is_shared`; the shared face is TB-terminated in this campaign and wired
to the SMEM cluster at integration. Cost is a mux on the push valid — the
alternative (global-only, shared ops illegal) reshapes the AGU later.

## The units

### `lsu_agen` — address generation (§5.1)

Eight 32-bit adders walk the warp in four beats (8 lanes/beat — the standing
AGEN cadence the whole beat-serialized machine is matched to). Beat `k`
computes `base[8k+j] + imm` and pushes one **beat record**
`{8 × addr[31:0], 8 × stdata[31:0]}` (512 b) into the addr FIFO; the **meta
record** `{warp_id, dest_reg, is_store, size, signed, active_mask}` (~44 b)
pushes on the final beat, so a visible meta head *implies* its four beats
are already queued ahead of any later entry's — the coalescer's unload
invariant. AGEN holds no operand copy and no result: it is a sequencer, the
adder bank, and the two push faces (global/shared). Sim-identical 4-cycle
occupancy. Misalignment is architecturally excluded upstream (§5.1 — the
functional model faults at issue); the TB asserts it, the logic assumes it.

### `lsu_addr_fifo` — the decoupling FIFO (§5.1), beat-shaped

The sim's 4-entry FIFO of `{32 addresses, 32 store words, meta}` would be
~8.4 K FF as flops — most of what the write-around campaign just deleted,
spent back on a queue. Proposed shape instead (decision point 2): the wide
payload lives in **block RAM as beats** — `fifo_ram` 16 × 512 b
(4 entries × 4 beats, ≈ 13 M10K) — with a 4-deep `fifo_reg` meta sideband
(~200 FF). Push = AGEN's beat cadence, one beat per cycle, so the FIFO's
write port is exactly the producer's natural width. The coalescer unloads
the head entry's four beats into its working register in four cycles. Depth
stays the architectural 4 (`addr_gen_fifo_depth`); occupancy accounting for
the scheduler's issue gate is meta-FIFO occupancy, exported for later
integration.

### `lsu_coalescer` — leader-election line requests (§5.2)

State: one **working register** (the sim's `current_entry_`: 32 addresses +
32 store words + meta ≈ 2.1 K FF), the **residual mask** seeded from
`active_mask` at pull, and the presentation registers behind the L1's
command pins. Flow per entry:

1. **UNLOAD** — pop 4 beats into the working register (hidden under the
   L1's ≥6-cycle acceptance cadence; single-buffered, no overlap needed).
2. **CLAIM** (loads only) — claim the warp's gather buffer; stall while
   `busy` (§5.2.1's structural hazard, `gather_buffer_stall`).
3. **ELECT/ISSUE loop** — priority-encode the lowest residual lane, mux its
   line address, compare all 32 lanes' line tags against it, present
   `{line_addr, match_mask, tag}`; the per-lane offsets (`addr[6:0]` slices)
   and store data pins are driven **directly from the working register** for
   the whole warp — the L1 reads only masked lanes, so those wide pins never
   change between this warp's requests and no second wide copy exists.
   Advance the residual on `done && !retry`; re-present the same group on
   `retry`. Empty residual → pop meta, next entry.

Stores claim nothing and complete when their last line request retires;
loads complete at the gather buffer. The elect→compare→mask cone terminates
in the presentation registers; if the P25 fit rejects it in one cycle, the
pre-sketched remedy is a registered leader (ELECT cycle, then MATCH/present
cycle) — free under the acceptance cadence. A deeper fallback if the working
register's ~1 K ALM footprint hurts at P27: beat-serial election sweeping
the FIFO RAM in place (eliminates the working register; each round's 4-beat
sweep hides under the same cadence) — named here, not built.

### `lsu_gather_file` — per-warp load gather buffers (§5.2.1)

`NUM_WARPS` buffers; per warp: `busy`, `dest_reg`, `expected_mask` (latched
at claim), `slot_valid[31:0]`, and the 32 × 32 b value row. Value storage
(decision point 2): one `prim_ram_sdp_be` of `NUM_WARPS` × 1,024 b with
per-lane (4-byte-group) enables — ≈ 26 M10K, zero ALM for storage — written
once per `wb_valid_q` (the array's whole-extraction presentation: row =
warp, byte enables = `wb_mask_q` expanded ×4). Flop alternative: ~8 K FF at
8 warps, the wrong side of the ALM ledger. Completion
(`slot_valid == expected_mask`, valid bits in flops) raises the provisional
**writeback request face** `{wbr_valid_q, warp, dest_reg, mask, data}` —
data read back from the RAM (one cycle) — held until a combinational
`wbr_accept` (the future writeback arbiter; the TB for now). `x0`
destinations release without ever requesting (§5.2.1's drop rule).

### `lsu_cluster` — the composed LSU

`lsu_agen → lsu_addr_fifo → lsu_coalescer → l1_cluster → lsu_gather_file`,
Avalon face out, dispatch face in, writeback-request face out. The composed
smoke drives randomized warp operations (coalesced / partially grouped /
fully scattered / divergent masks / sub-word / same-byte lane collisions /
x0 loads / load-store interleavings) against flat behavioral memory and a
C++-style reference model in the TB — the P23 pattern that caught the two
composed-only corruption bugs.

## Resource and timing posture

Geometry estimates (fit probes are the verdict): +≈ 39 M10K
(13 FIFO + 26 gather) taking the tree total to ≈ 345/557 (~62%);
new FF ≈ 2.6 K (working register + meta/valids); new logic ≈ 1.5–2.5 K ALM
(election network, adders, control). No DSP. The M10K-for-flops trade is
deliberate: the ALM ledger (project_status: 18.7 K remaining vs 15–20 K
owed) is the binding constraint, M10K is not.

**Registered divergences expected (small-divergence policy — logged in the
ledger, realigned once at convergence, never silently):**

| # | Divergence | Sim | RTL |
|---|---|---|---|
| K1 | warp pull → first line request | next cycle | ~5–6 cycles (unload + elect), largely hidden under the L1's 6-cycle acceptance cadence |
| K2 | line-request cadence | 1/cycle when ready | inherits the L1's registered 6 (port ops) / 10 (stores) client cadence — already in the ledger |
| K3 | gather completion → writeback request | same tick | +2 cycles (RAM read + present) |
| K4 | election pipelining (only if the P25 remedy lands) | — | +1 cycle per line request, hidden as K2 |

AGEN's 4-cycle occupancy and the FIFO depth are sim-identical.

## Phases and staffing

Per the standing staffing rule: Opus sub-agents implement; the orchestrator
reviews each unit against this plan and the spec before it advances;
mechanical gates verify. Fit probes P24 (agen + FIFO), P25 (coalescer),
P26 (gather file), P27 (composed `lsu_cluster`) follow the probe README
conventions; P27 inherits the P23 precedent — **resources = hard gate,
timing = informational at cluster scale**, unless the user re-rules.

1. **`lsu_agen` + `lsu_addr_fifo`** (implement/opus) — units + smoke TBs
   (both `--x-assign` modes). Gate: L0 tree-wide + smoke green.
2. **`lsu_coalescer`** (implement/opus) — unit + smoke TB against a
   scripted client-face stub (memoryless slot semantics, stall storms,
   retry injection, out-of-order done pulses). Gate: as above.
3. **`lsu_gather_file`** (implement/opus) — unit + smoke TB (partial fills
   across multiple lines, claim-while-busy, x0 drop, RDW on the value RAM).
   Gate: as above.
4. **`lsu_cluster` composition + end-to-end flat-memory smoke**
   (implement/opus, orchestrator-reviewed) — the correctness centerpiece.
   Gate: full `rtl_` sweep green, both modes.
5. **Fit probes P24–P27** (submit-and-poll on `quartus-vm`) — harvest,
   timing rounds against pre-sketched remedies, budget rows updated
   estimate → fit-confirmed.
6. **Closeout** (orchestrator) — spec RTL notes (§5.1, §5.2, §5.2.1),
   `rtl_arch.md`, `fpga_resource_budget.md`, `project_status.md` (P-rows,
   narrative, divergence ledger, Test-Yield Log entries — zero-yield
   included), `UNTESTED.md` window entries, consolidation review, commit.

**Test posture:** all four units open in the settle-first exploration
window — smoke TBs and L0 are the standing gates; directed L1 suites, SVA,
mutation arms, and the L2 replay / L3 lockstep collateral (including the
sim-side boundary capture for the dispatch→AGEN and coalescer↔cache edges)
are owed at settle, tracked in `UNTESTED.md`.

## Decision points (all resolved as recommended — see Status)

1. **Scope — gather buffer file in or out?** Recommended **in**: the
   coalescer's load path (claim gate, completion, x0 drop) is untestable
   without it, and it completes the only missing link of the
   dispatch→writeback datapath.
2. **Storage shape — block RAM or flops?** Recommended **block RAM both
   places** (13 M10K beat FIFO + 26 M10K gather RAM) per the ALM-vs-M10K
   ledger; the flop forms hand back ~10 K FF of what write-around deleted.
3. **`NUM_WARPS` default for the RTL and probes** — 8 (the flagship GPT-2
   configuration; recommended) or 4 (the bare `SimConfig` default). Sizes
   the gather RAM row count and the tag/meta widths.
4. **Shared-memory fork** — emit the second (TB-terminated) push face now
   (recommended; SMEM cluster hookup at integration) or build global-only
   and reshape the AGU later.
