# surely-reordering-sanderling — the per-SM multi-channel port splitter (`mem_port_splitter`)

**CLOSED 2026-08-31.** Every work package landed: the unit + soc integration +
skewed harness (commit `266996f`, full suite green, both soc diff gates
`mismatched=0` under channel skew), the spec/platform/registry docs, both
tier-2 fits harvested with the census exact and zero splitter paths in the
composed worst families (`203a46e`), and the window-closing L1 ladder rebuild
(SVA checker + directed suite + 7 mutation arms, zero-yield — the Test-Yield
Log entry of 2026-08-31). L2/L3 are N/A by construction (no sim counterpart).
Current state lives in `resources/project_status.md`; this document is the
design-history record.

**Scope:** the committed later step of the multi-SM memory topology
(`resources/aws_f2_target.md`, spec §6.8 RTL note) — the external per-SM 1:C
splitter at `soc_top`'s port seam that routes whole bursts by address across C
downstream channels and restores per-SM read-issue order with a reorder stage,
required whenever one SM's port carries traffic to more than one HBM
pseudo-channel. The SM itself (`sm_top` and everything inside it) is not
modified: `lsu_mem_if`'s issue-order-dependent response recovery and
`mem_bus_wrapper`'s tagless beat-counting attribution are settled units and the
splitter exists precisely so they never see out-of-order returns.

Five user decisions are locked:

1. **Contiguous channel map.** Channel select is a pure address bit-field at
   ≥ 512 MB granularity on the F2 target (matching the PC slices), never a
   fine interleave: data placement and per-PC-group weight replication stay
   performance levers, per the committed mapping.
2. **Protocol-agnostic faces.** Upstream is an exact §5.6.1 Avalon-MM slave
   (the mirror of `mem_bus_wrapper`'s master); downstream is C identical
   Avalon-MM master planes plus a per-channel write-completion sideband. The
   F2-era Avalon→AXI3 + CDC adapter goes below this module, per channel, and
   is out of scope here.
3. **Write-completion counting, not per-channel flush reads.** The
   cross-port/cross-channel visibility observable at this seam is an
   outstanding-posted-write counter fed by a per-channel `wr_complete` pulse:
   the local harness slave models pulse it at final-beat commit, and the
   eventual AXI3 adapter drives it from BRESP. The single-port f2h_sdram
   attach's flush-read paragraph (§5.6.1) stays normative for the single-SM
   DE-10 machine and is not touched.
4. **The perf sim stays single-port.** The splitter has no sim counterpart
   (the `mem_bus_wrapper` posture): its reference is its own documented
   contract. The added read/command latency and the channel-concurrency
   timing are registered divergences; the RTL soc machine remains the
   concurrency/timing authority at soc scope.
5. **The local build exercises the reordering for real.** `SocTopHarness`
   grows per-channel slave models with independent (seeded-random) latency
   skew, the validated local channel count is C = 4, and the local channel
   granularity is set low enough that the existing e2e kernels actually span
   channels. A uniform-latency harness would make the reorder logic dead code
   in every composed run — the skew is a gate condition, not a nicety.

---

## 1. The contract (invariants the module exists to keep)

- **I1 — issue-order presentation (the load-bearing one).** Read-return beats
  are presented upstream in exact per-SM read-issue order, in ascending beat
  index, at most one beat per cycle, exactly `LINE_BEATS` beats per read.
  Everything above the seam attributes returns by order alone
  (`mem_bus_wrapper`'s pending-id queue + beat counter; `lsu_mem_if`'s
  `u_rd_issued` head-to-head address pairing), so a violation is silent fill
  corruption — the tree's highest-severity bug class.
- **I2 — same-line traffic shares a channel, in order.** The line→channel map
  is a pure function of the address at ≥ line granularity (a burst can never
  straddle), and per-channel command order is a subsequence of upstream
  arrival order. §5.4's store→load guarantee then carries per channel; the
  transport's read-ordering screen upstream is unchanged and unaware.
- **I3 — cross-channel reordering touches only different-line traffic**, whose
  mutual order §5.4 does not promise. Same legality argument the screen
  already uses.
- **I4 — the drain sees the splitter.** The splitter holds in-flight state
  `sm_top` cannot observe. Its `idle` output (nothing staged, ticket queue
  empty, outstanding-write counter zero) folds into the per-SM
  `mem_transport_idle` term of the §4.9.1 GBARRIER drain and the §6.5 DONE
  drain at the `soc_top` seam. Idle plus decision 3's counting is what makes
  "every store of the epoch is in external memory" true across channels.

## 2. Microarchitecture

One `mem_port_splitter` instance per SM inside `soc_top`, SM clock domain,
synchronous active-low reset per the standard idiom.

**Request path.** The upstream face is already serialized (one read-command
cycle, or `LINE_BEATS` write-beat cycles), so the request side is an address
decode plus a 1-deep skid per channel. The skid decouples a `waitrequest`-ing
channel from a request bound elsewhere — cross-channel read overlap is the
point of widening. A write burst's beats stream into the channel its command
address named; the channel skid preserves arrival order per channel (I2).
Upstream `waitrequest` asserts only when the *target* channel's skid is
occupied and stalled, or when the write-admission gate (below) holds.

**Response path — the reorder core.** Per-channel returns are themselves in
order (locally by the slave-model contract; on AXI3 by a single ARID per
port), so no random-access ROB exists. Three pieces:

1. **Ticket FIFO** — depth `MAX_READ_IDS`, entry = channel index. Pushed in
   upstream arrival order as each read command is accepted. This is the
   issue-order record; the splitter never sees or needs a read id.
2. **Per-channel beat FIFOs** — `AVL_DATA_W` wide, `RESP_FIFO_LINES ×
   LINE_BEATS` deep, one write port each (≤ 1 beat/cycle/channel inbound; up
   to C concurrent channel returns is why the storage is per-channel).
   Guaranteed-accept at the default depth of `MAX_READ_IDS` lines: all
   outstanding reads landing on one channel while an older ticket is pending
   elsewhere is the worst case, and sizing to it removes response-side
   backpressure entirely — which is also what makes the presenter loop
   trivially deadlock-free (no cross-channel wait exists anywhere).
3. **Presenter** — reads the ticket head, drains that channel's FIFO at ≤ 1
   beat/cycle through one presentation register (cut-through: a beat already
   at the head channel's FIFO head goes out next cycle), pops the ticket on
   the final beat. One beat/cycle upstream is not a new ceiling — the SM face
   is one inbound beat/cycle already.

**Write-completion counting (decision 3).** Downstream face carries a
per-channel `wr_complete` pulse input. One outstanding-posted-write counter:
incremented when a write burst's final beat is accepted downstream,
decremented one per pulse (same-cycle inc/dec composes in the staged value,
the scoreboard-counter idiom). An **admission gate** bounds it: a new write
burst is not launched downstream while the counter is at
`MAX_OUTSTANDING_WR`, which hard-bounds the counter width and converts an
adapter/model that never completes into visible backpressure rather than a
silent wrap. Per-channel completion pulses may arrive concurrently (up to C
per cycle), so the decrement is a popcount over the C pulse wires.

**Latency.** The command skid and the presentation register add ~1 cycle
outbound and ~1–2 cycles inbound versus the direct wire-through seam. This is
a registered small divergence (decision 4); the soc-level diff gates compare
memory images, not cycles, and are unaffected.

**Reset/panic posture.** Reset abandons splitter state, same contract as
`mem_bus_wrapper`: legal locally under the one-launch-per-power-up harness
contract; a future persistent multi-launch control plane must quiesce (idle
observed) before relaunch — same clause the wrapper already carries.

## 3. Parameters

| Parameter | Default | Notes |
|---|---|---|
| `NUM_CHANNELS` (C) | 4 | Power of two. C = 1 is legal (degenerate pass-through, kept for A/B sanity). |
| `CH_SEL_LSB` | 29 | Channel = `addr[CH_SEL_LSB +: $clog2(C)]`. 29 = 512 MB slices (F2 PC map). The local validated build sets it low enough (from the harness/backend config) that e2e kernels span all channels; must satisfy `CH_SEL_LSB ≥ $clog2(LINE_BYTES)` (elaboration guard). |
| `TICKET_DEPTH` | `lsu_pkg::MAX_READ_IDS` (12) | Exact ceiling — read ids unique while outstanding. |
| `RESP_FIFO_LINES` | `MAX_READ_IDS` (12) | Per channel, in lines. At the default the response side is guaranteed-accept; smaller values require response backpressure and are deferred to the AXI3 adapter era (RREADY). |
| `MAX_OUTSTANDING_WR` | 16 | Write-admission bound; counter width `$clog2(MAX_OUTSTANDING_WR+1)`. |

Storage: C beat FIFOs of 48 × 256 b (~12 K bits each — `rtl/prim/`-wrapped
RAM per rule 2, MLAB/LUTRAM-class) plus the ticket FIFO and skids in flops.
Expected order ~1–2 K LUT + C small RAMs on the xcku5p; the A6/M10K ledger is
untouched (this module never enters the single-SM Cyclone V build).

## 4. L1 property list (directed TB + SVA, authored against this section)

The TB drives the upstream face from a stimulus master and serves C slave
models with independently seeded random latency and `waitrequest` storms; the
golden model is a trivial issue-order queue.

- **P-ORD1** (I1): upstream beat stream equals the golden issue-order
  sequence — every read's beats contiguous per line in ticket order,
  ascending `0..LINE_BEATS-1`, exactly `LINE_BEATS` per read.
- **P-ORD2** (I2): per-channel downstream command sequence is a subsequence
  of the upstream arrival sequence (no intra-channel reorder, reads and
  writes alike).
- **P-ROUTE**: every downstream command lands on `addr`'s channel; all beats
  of a write burst land contiguously on that channel; no command is
  duplicated or dropped (accepted-upstream count = summed downstream count).
- **P-STALL**: Avalon hold rule on every face — command/beat held stable
  while stalled; the skid never overwrites a held entry; upstream
  `waitrequest` asserted exactly when the target skid or admission gate
  blocks.
- **P-WCNT**: counter += burst admissions (amended at implementation from
  this plan's original final-beat-launch form — admission counting lets the
  gate bound the counter exactly and is the stricter drain term; the spec
  §6.8 note and the unit header carry the rationale), −= completion pulses,
  never negative (fatal assert), never exceeds `MAX_OUTSTANDING_WR`;
  admission gate holds writes (and only writes) at the bound.
- **P-IDLE** (I4): `idle` ⇔ skids empty ∧ ticket FIFO empty ∧ counter zero ∧
  no burst mid-flight on either side; `idle` never glitches high while
  anything is outstanding.
- **P-LIVE**: given live slave models, every accepted read is eventually
  fully presented and `idle` eventually rises after stimulus stops (bounded
  liveness in the TB).
- **P-X**: both `--x-assign 0` and `--x-assign unique` builds, behavioral
  identity (rule 5).

New unit ⇒ the exploration window applies: `UNTESTED.md` entry at first
commit, every authoring pass and every bug logged in the RTL Test-Yield Log
with its catching gate.

## 5. Work packages

- **WP0 — spec + docs.** §6.8 RTL note: splitter exists, its contract
  (I1–I4), the write-completion-counting observable, and the per-channel
  `wr_complete` sideband as the seam the AXI3 adapter later drives from
  BRESP; §6.5 and §4.9.1 drain language: the per-SM memory-drain predicate at
  soc scope includes splitter idle (transport idle now has an outer term);
  §5.6.1: one scoping sentence — the flush-read paragraph is the single-port
  f2h attach's mechanism; the multi-channel seam uses completion counting
  (§6.8). `aws_f2_target.md`: reorder buffer moves from committed-later to
  built, completion counting recorded. `rtl_arch.md`: new file rows.
- **WP1 — RTL.** `rtl/core/mem_port_splitter.sv` per §2–3;
  `soc_top` integration: per-SM instance, top-level port planes become
  per-channel (`[NUM_SMS-1:0][C-1:0]` + `wr_complete`), splitter `idle`
  ANDed into `gbar_drained_q[s]`'s transport term and the exported per-SM
  drain predicates.
- **WP2 — harness + backend.** `SocTopHarness`: C slave models per SM over
  the one backing store, per-channel seeded latency skew, `wr_complete` at
  final-beat commit; `rtl_soc` backend config for C / `CH_SEL_LSB` / skew
  seed; the existing e2e compliance + cross-SM diff gates rerun on the skewed
  build (this is where I1 is exercised end to end).
- **WP3 — verification collateral.** The §4 TB + SVA + golden model, both
  x-assign modes, registered as tier-1 ctests; Test-Yield Log entries.
- **WP4 — L4 fit.** Vivado probe under `rtl/synth/vivado/` (standalone
  splitter, then the composed soc delta), census row in
  `rtl/synth/vivado/README.md`. Not a gate (rule 7); the multi-SM tree's fit
  home is the xcku5p.

Sequencing: WP0+WP1 land together (docs ship with code); WP2 in the same
changeset or immediately after — tier 1 is not meaningfully green until the
skewed harness exists; WP3 per the exploration-window rules once the shape
settles; WP4 asynchronous.

## 6. Deferred / out of scope

- The Avalon→AXI3 protocol adapter, the 250↔450 MHz CDC, BRESP-driven
  completion, and RREADY-based response backpressure (which would shrink
  `RESP_FIFO_LINES`) — all F2-era, per `aws_f2_target.md`.
- Any perf-sim multi-channel backend (decision 4; register the divergence in
  `resources/project_status.md` at closeout).
- Widening the SM's own port count or touching `lsu_mem_if` — explicitly
  rejected by the committed mapping; the splitter is the chosen mechanism.
