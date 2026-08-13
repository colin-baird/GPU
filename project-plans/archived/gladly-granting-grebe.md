# GPRF / operand-collect / writeback spine RTL bring-up: the issue→writeback backbone (`gladly-granting-grebe`)

**Status: EXECUTED 2026-08-13 — ratified and closed same-day; every decision point held through
execution.** D1 (TB-driven issue face) held; D2 (spine-only composition) held — the gather/SMEM
faces stayed pin-for-pin and uncomposed; D3 (real decoded bundle) held at 128 b; D4 (per-lane
M10K banks, warp selection as addressing) held and fit-confirmed at exactly 64 blocks with no
cross-replica packing; D5 (`OUTPUT_REG = 0`) held. Campaign record, one bullet per phase:

- **Phase 0** (`ef2f6ab`): the §4.8 issue/WB boundary stream (real-cycle base, two producers,
  `WB_STALL` freeze markers) + golden; the ratified doc-hygiene fixes (§4.5 stale busy bullet,
  §4.7 gather-slot count, timing-discipline TLOOKUP→SFU + COPY freeze list).
- **Phases 1–2** (`b41f664`): the five RTL files + four smoke TBs (both X modes) + the composed
  closed-loop smoke (TB-modeled §4.3 bitmap + §4.7 offsets, continuous register-image equality);
  full `check` green; ZERO RTL bugs surfaced by any smoke.
- **Phase 3** (closeout commit): P32 +1.138 / P33 +1.738 CLOSED; P34 resources exact with
  composed timing −0.258 at standard effort (the honest-harness round-5 number; round 4's
  +0.000 carried an artifact fold), its gate DISPOSITIONED by the user 2026-08-13: composed timing
  INFORMATIONAL (the composed posture), 150 MHz re-opening at integration. Round histories in
  `rtl/synth/probes/README.md`. Two findings,
  neither visible to any Verilator-tier gate: the Quartus inline-`genvar` frontend gap (→ coding
  standard), and the composed serial x0-compare cone (→ the per-client dest-nonzero reshape; the
  expected-empty divergence ledger stayed empty because the fix is cycle-identical).
- **Phase 4**: NIL by measurement — the ledger is empty; no sim change. Window CLOSED at
  convergence with the P34 disposition.
- **Phase 5**: doc sweep per both trigger tables, consolidation review, archive.

What the plan got wrong, kept for the record: (1) the probe fold shape — hanging the XOR
reduction straight on the DUT outputs — manufactured two artifact rounds; the capture-rank
harness (fold a rank standing where the real consumer stands) is the shape the next probe
should start with. (2) The pre-sketched P33 remedies went unused: the watch cone closed with
margin unaided, and the binding composed cone was one the plan had filed under "belt-and-braces"
(the gprf-side x0 compare) rather than under timing. (3) "~120 b" for the bundle landed at 128.

> **Terminology.** "The spine" in this document means the three new units together:
> the banked general-purpose register file (`gprf_file`), the operand collector
> (`opcol`), and the writeback arbiter (`wb_arbiter`). "Client" means a unit
> presenting a completed result at the arbiter (gather file, SMEM unit, the future
> ALU/MUL/SFU buffers, the future divide FIFO). "Issue face" means the provisional
> TB-driven boundary standing in for the warp scheduler, which is NOT part of this
> campaign. Divergence candidates here are lettered C*; decision points are D*.

## Thesis

The tree is past the ALM budget (tensor cluster 15,559 ALM + composed copy path
29,386 ALM ≈ 45 K against the device's 41,910), and the standing decision is to
build the remaining units first so the reduction campaign is sized against the
real total, not an estimate. The spine is next because:

1. **It is the largest remaining ALM unknown.** It is nothing but wide select
   networks — two 1,024-bit operand vectors per cycle, a six-source 1,024-bit
   writeback mux — and the campaign record is unanimous that width and select
   networks are what actually cost ALMs and that no geometry arithmetic prices
   them (P11's crossbar postmortem, godwit's fit-refuted ALM projection, the
   quarter-walk's −64%).
2. **It is the structural hub.** Every remaining unit (exec units, scheduler,
   decode) attaches to the dispatch face or the arbiter; landing the spine gives
   them their real harness.
3. **It closes the budget's riskiest M10K row.** GPRF = 64 blocks is an estimate;
   the fit makes it a confirmed number (or surfaces the port-doubling risk the
   budget doc carries).

**Structural directive (user, ratified):** one large M10K per lane — bank address
`{warp_id, register_index}`, so warp selection is RAM **addressing**, never a mux.
This is spec §7 verbatim (32 banks, 2R+1W via BRAM replication) and makes the
spine **crossbar-free**: lane N ↔ bank N is a fixed 1:1 map in both directions,
and all 32 banks share one read address per port. The P11 "32×32 permutation is a
floorplan item" hazard structurally cannot arise here.

## Boundary contracts

### Downstream — exists, closed

- **`lsu_gather_file` writeback face** (`wbr_valid_q/warp_q/dest_q/mask_q/data_q`
  + `wbr_accept` backward): the arbiter's tier-1 client. The arbiter's
  gather-shaped client port group is defined **pin-for-pin to this face**, so
  integration is wiring only. Not composed in this campaign (D2).
- **`smem_unit` writeback face** (`wb_valid_q/warp_q/dest_q/data_q` + `wb_take`
  backward, no mask, structurally exempt from the writeback-stall freeze): the
  tier-2 client. Same pin-for-pin rule, same deferral.

### Upstream — provisional, TB-driven

- **Issue face** (scheduler → opcol): valid + decoded dispatch bundle + rs1/rs2
  read addresses, REGISTERED forward, held frozen by the producer on `wb_stall`.
  The sim shape is `WarpScheduler::current_output()` (`IssueOutput`). TB-driven
  until scheduler bring-up; carries the legality guarantees the scheduler will
  provide (no pending-register reads, ≤ 1 due fixed writeback per cycle,
  distinct in-flight destinations per warp).
- **Fixed-unit / divide client faces** (ALU/MUL/SFU single-entry buffers, divide
  completion FIFO with its `due` bit): defined by the arbiter now, TB-driven
  until exec-unit bring-up.
- **Scoreboard-clear face out** (`sbc_valid_q/warp_q/dest_q`): REGISTERED forward
  pulse for the future scoreboard; TB-observed for now.

## The unit(s)

Schedule contract — every forward edge REGISTERED, mirroring the sim's 3-edge
issue path (issue N → opcol N+1 → dispatch face N+2 → arbiter consume N+3 for a
1-cycle unit = the §4.7 ALU offset 3):

1. **`dispatch_pkg.sv`** — geometry (`NUM_WARPS` = 8, `LANES` = 32, `WORD_W` =
   32, `NUM_REGS` = 32), the decoded dispatch bundle (~120 b: target-unit enum,
   opcode-class fields, `rd`/`has_rd`, `imm32`, `pc`, active mask, warp), client
   face widths. TMMA's rd-field-as-source is a decode-side field mux (§4.4): the
   issue face carries two already-resolved read addresses, so opcol has no TMMA
   special case.
2. **`gprf_file.sv`** — 32 lanes × 2 read-port replicas of
   `prim_ram_sdp #(WIDTH 32, DEPTH 256, OUTPUT_REG 0)` (64 instances, 100% fill).
   Two read faces (one shared `{warp, rs}` address per port, 1,024-bit data out
   each), one write face (`{warp, rd}`, per-lane `wen = mask[lane] && rd != 0`).
   x0 reads return 0 via a registered `rs == 0` flag AND-masking the read data
   (write suppression is belt-and-braces — §4.7 producers never present x0).
   Input contract (header, wrapper-artifact-4 style): no same-address read+write
   in one cycle — the scoreboard's pending discipline upstream; TB legality now,
   SVA at settle. The operand data registers ARE the M10Ks' output data
   (`OUTPUT_REG = 0`, 1-cycle read; the `wbr_data_q` precedent) — zero fabric
   flops on the operand plane.
3. **`opcol.sv`** — issue face in; drives the GPRF read addresses during its
   cycle; one-cycle sideband pipe for the bundle; dispatch face out (REGISTERED
   forward: bundle + the two operand vectors); `wb_stall` freeze consumer (holds
   output, gates the RAM `ren` so data-out holds per the wrapper's hold clause);
   `busy_q` panic-drain query output (timing row 3 — never an issue gate).
4. **`wb_arbiter.sv`** — six client faces, §4.7 single-winner priority lattice:
   gather-shaped LDST > smem-shaped LDST > reserved fixed (ALU/MUL/SFU buffer, a
   due divide counts as fixed) > opportunistic divide drain > idle. Outputs: the
   GPRF write drive (winner data → 32 banks, per-lane enables from the mask),
   registered scoreboard-clear pulse, registered committed-entry observability,
   `wb_stall` COMBINATIONAL backward (asserted iff an LDST source takes the port
   while a due reserved writeback holds — never on LDST-vs-LDST), registered
   `was_stalled_q` (the future ALU's once-per-branch dedup consumer). Hardware
   assertion: at most one due fixed writeback presents per cycle (§4.7 calls
   this a hardware invariant; it is the scheduler bitmap's guarantee).

## Composition

**`opcol_wb_cluster.sv`** — opcol + gprf_file + wb_arbiter, wires only: the GPRF
is the shared resource (opcol owns the read faces, the arbiter owns the write
face). Spine-only by decision D2 — the gather/SMEM faces stay TB-driven at the
cluster boundary, exported as ports. The safe-re-read invariant (a held read
address can never alias a stall-cycle load write — the scoreboard RAW guarantee)
is a TB-legality assumption, SVA at settle.

## Resource and timing posture

- **M10K: 64 exact** (32 lanes × 2 replicas × 1 block at the fit-confirmed P5
  256×32 shape), the whole spine. Hard equality at P32 and P34. This replaces
  the budget's GPRF estimate row — the doc's named riskiest estimate.
- **DSP: 0** everywhere (hard design rule for non-tensor units).
- **MLAB: 0** — 256-deep storage is out of MLAB range; nothing else in the spine
  is a wide-shallow file.
- **ALM: measured, no bracket committed** (the standing select-network lesson).
  The known cones, named for the probes' `expected.json` prose: the six-source ×
  1,024-bit one-hot AND-OR data mux + the stall cone (P33); RAM Tco + x0 AND +
  dispatch-face load and the 1→32-bank address broadcast × 3 ports (P32).
- **Timing: 150 MHz hard at all three probes** (leaf policy at P32/P33; P34 is
  small enough that the composed-informational posture is not claimed up front —
  any signed floor is a user decision, P30 precedent).
- Pre-sketched remedies for the P33 mux cone, schedule-free only: banded select
  replication (the P30 `LOAD_REPL` idiom), order-free AND-OR merge (godwit). A
  remedy that adds a rank — moving the ALU offset 3→4 and rewriting the §4.7
  offset/bitmap table — is a **user decision, never a silent landing**.

## Registered-divergence candidates (small-divergence policy)

Expected ledger: **empty**. The RTL schedule mirrors the sim edge-for-edge by
construction, and the timing model is data-free, so the GPRF data plane needs no
sim change at all. Candidates that could appear and would be registered when a
round forces them, adopted once at Phase 4:

- **C1** — an arbiter output rank (data mux pipelined), +1 on every §4.7 offset.
  Escalates to the user before landing (see above); listed only so the ledger
  slot exists.
- **C2** — a dispatch-face x0-mask placement change (mask folded into the
  consumer's capture rather than the opcol face). Cycle-neutral; registered only
  if it changes an observable face.

## Phases

**Phase 0 — sim-side issue/WB boundary capture + doc hygiene.** Fourth
boundary-trace stream: `--issue-boundary-trace` /
`GPU_SIM_ISSUE_BOUNDARY_TRACE`, `TimingTraceOptions::issue_boundary_path`,
writer `IssueBoundaryTraceWriter`, producers in `OperandCollector` (ISSUE on the
scheduler pull, DISPATCH on publish) and `WritebackArbiter` (WB winner/stall
records; its `commit()` is ungated so STALL keys off `writeback_stall_.value()`
directly — the one shape difference from the three existing captures). Schema
pinned as `trace_and_perf_counters.md` §4.8 **before** the emitter is written;
golden committed. Doc hygiene in the same phase: §4.5's stale "busy signal back
to the global scheduler" bullet aligned to §4.3's no-polling contract (true only
for DIVIDE); §4.7's "gather buffer holds `num_warps` slots" corrected to
`num_warps × gather_entries` (§5.2.1 authoritative); `timing_discipline.md`'s
TLOOKUP→SFU naming drift and row 16's freeze list missing COPY.
*Gate: sim regression green; capture byte-identical across repeated runs.*

**Phase 1 — unit RTL. Exploration window OPENS.** The four unit files + `.f`
lists + `add_rtl_unit` L0 registrations + smoke TBs (both `--x-assign` modes).
`UNTESTED.md` window entry with `SYNTH-PENDING` tags; Test-Yield Log row.
*Gate: L0 tree-wide; smoke green in both modes.*

**Phase 2 — composition.** `opcol_wb_cluster` + composed smoke: randomized
legal issue streams + client-face traffic under the scheduler-legality model; a
functional register-file reference (flat array, x0, mask semantics — the
`FunctionalRegisterFile` contract) checks full register-image equality; schedule
pins as TB equalities (issue→dispatch 2; pick→clear visibility 1; freeze holds
everything except the smem face and the LDST winner drain). Full `rtl_` sweep
re-run. *Gate: full suite green in both modes.*

**Phase 3 — fit gates.** P32 `gprf_file`+`opcol` pair (paired: the read-path
loop is their one cross-unit cone — the P24 precedent; 64 M10K / 0 DSP / 0 MLAB
exact, 150 hard), P33 `wb_arbiter` (0 / 0, 150 hard), P34 `opcol_wb_cluster`
(sums exact, 150 hard). Jobs `rtl-gprf-opcol`, `rtl-wb-arbiter`,
`rtl-opcol-wb-cluster`, submit-and-poll per the worker convention. Budget GPRF
row estimate → fit-confirmed; probe README rows + Flow lines; `SYNTH-PENDING`
cleared per harvest. Timing rounds fix-or-revert against the pre-sketched
remedies only. *Gate: all harvests ACCEPTED.*

**Phase 4 — one-time sim realignment; window CLOSES.** Expected: ledger empty,
realignment nil. Anything a timing round registered is adopted here, once.
*Gate: divergence ledger dispositioned; window closed at convergence.*

**Phase 5 — closeout.** Both trigger tables: spec RTL notes (§4.4/§4.7/§7),
`rtl_arch.md` entries, `fpga_resource_budget.md`, `project_status.md` rewrite
(probe rows, bring-up section, Test-Yield entries), `UNTESTED.md`.
Consolidation review over the full commit range; commit; this plan →
`archived/`; **ladder rebuild logged as the owed next work item**.

## Test posture (settle-first)

Window OPEN Phases 1–3: L0 + smoke + composed smoke + existing suites only.
Owed at settle, enumerated now so the authoring dispatch is written once against
the final shape:

- Directed L1 + SVA on the eight contract points: (1) ≤ 1 due fixed writeback
  per cycle; (2) the §4.7 offset table (ALU 3 / MUL 12 / SFU 23 / DIV ≤ 34,
  bitmap 35) as face equalities; (3) `wb_stall` iff LDST-takes ∧ due-holds,
  never LDST-vs-LDST; (4) freeze scope = everything except the smem face and
  the LDST winner drain; (5) clear-on-selection with +1 visibility and the
  1-cycle minimum RAW gap; (6) x0 — no reservation, no presentation, gather
  drop without pointer advance (client-face side); (7) GPRF structure —
  `{warp, reg}` addressing, replica coherence, x0 reads-as-zero, no bypass
  path exists; (8) uniform 1-cycle gather for every opcode class.
- L2 replay: `rtl/tb/replay/replay_opcol_wb.cpp` against the §4.8 stream over
  the workload corpus.
- L3 lockstep: `OperandCollector` + `WritebackArbiter` sim stage objects as the
  reference (the `lockstep_tensor_cluster.cpp` pattern; `QueuedWritebackSource`
  stand-ins as clients), stall storms, mutation arms.
- Timing claims to enumerate in that dispatch: the offset table, clear
  visibility, the stall condition, the freeze scope, gather-accept/pointer
  rules.

## Decision points

- **D1 — issue side. RESOLVED: TB-driven provisional face.** Scheduler +
  scoreboard are their own campaign; the arbiter invariant is TB legality until
  then. Re-pricing path if reversed: the campaign grows by the whole issue
  bookkeeping complex (bitmap, countdowns, RAW/WAW) — a different unit's worth
  of work.
- **D2 — composition membership. RESOLVED: spine-only.** The real gather/SMEM
  producers compose at scheduler bring-up or full-SM integration; their port
  groups are pin-for-pin now so that composition is wiring. The LSU `op_*`
  operand face stays PROVISIONAL in `rtl_arch.md`.
- **D3 — dispatch sideband. RESOLVED: real decoded bundle now**, defined from
  the spec (not from a decoder implementation), so decode bring-up later is a
  field audit, not a reshape.
- **D4 — GPRF structure. RESOLVED: per-lane M10K banks, warp selection as
  addressing, 2R+1W via replication** (user directive; spec §7 verbatim).
- **D5 — read configuration. RESOLVED: `OUTPUT_REG = 0`** (1-cycle read). The
  1-cycle gather forces it; `OUTPUT_REG = 1` would add a cycle or require
  combinational-forward addressing, which the coding standard forbids.

## Non-goals

Warp scheduler / scoreboard / issue bookkeeping; exec units and their dispatch
controllers; TMEMRD's 1,024-bit row → ALU-buffer path; copy-engine `acc_*` face
reconciliation; the LSU `op_*` operand-face revisit; fairness/priority changes;
MLAB anywhere in the spine.

## Risks

- The P33 data-mux cone is the one plausible 150 MHz failure; remedies are
  pre-named and schedule-free, and a schedule-moving remedy escalates.
- The dispatch bundle gets one more look when decode lands; spec-derived
  definition keeps that a field audit.
- The capture stream touches `OperandCollector`/`WritebackArbiter`; it must stay
  behind null-pointer hooks so sim regression and bench numbers are untouched
  (established pattern).
