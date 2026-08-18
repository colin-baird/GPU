# Fetch stage + instruction memory RTL bring-up: the front end closes (`fleetly-fetching-falcon`)

**Status: CLOSED OUT 2026-08-18 — D1–D8 landed, tier 1 green at 788/788, P46
round 1 harvested; P46 PARKED RED by user decision with the exploration window
OPEN.** Current numbers, verdicts and the full round record live in
`resources/project_status.md`; the ladder debt is tracked in `UNTESTED.md`.
Summary of the closing state:

- **Landed.** `instr_mem` (one `prim_ram_sdp` at the 2048×32 shape),
  `fetch_unit` (the round-robin scan, the PC file, the static predictor, the
  redirect apply, and the §3(B) next-PC bypass), `frontend_cluster`, and the
  three decode-side exports D1 named.
- **Verification.** An authored L1 suite (30 cases / ~62 K assertions at three
  buffer depths × both X modes), 22 bound SVA properties, and an L3 lockstep
  against the sim's `FetchStage` — **24,000 cycles, ~527 K comparisons, ZERO
  divergences**, which is the gate the §3(B) decision was made to buy.
  Zero-yield: the authoring pass found no RTL bugs, and a one-off 11-mutation
  sweep caught 11/11 (L1) and 9/9 (lockstep). Full regression 788/788. L2
  replay is the one ladder rung still owed, blocked on a fetch/decode boundary
  capture that does not exist sim-side.
- **Fit — P46 round 1, standard effort, fitter Successful: 7 M10K / 0 MLAB /
  0 DSP, 2,644 ALM / 5,450 regs whole probe, DUT 1,974.4 / 3,310, `fetch_unit`
  493.9 / 310, `instr_mem` 0.0 ALM. Worst setup slack −4.490 (m40c) / −4.445
  (100 °C).** Two pre-registered predictions falsified: the image maps in **7**
  blocks, not 8 (deep arrays are width-sliced by the block's ×5 mode, not
  depth-cascaded), and **W1 is refuted while W2 is confirmed** — the violating
  family launches from the eligibility terms and captures in the image's
  replicated address ports, with the pick core carrying ~4.9 ns of the 10.943 ns
  worst path against the ~3.9 ns the same network measured in the scheduler.
- **§3 is DECIDED BY MEASUREMENT: the bypass STAYS.** It contributes a single
  **0.46 ns** mux on the address path, so the §3(A) in-flight interlock is not
  the remedy for this residual, and the front end keeps its cycle-exactness
  with the timing model. **The divergence ledger for this unit is empty and no
  sim realignment is owed.**
- **P46 PARKED at round 1's shape by user decision, still RED,** accepting the
  timing failure for now in order to stand up an integrated RTL simulation as
  quickly as possible — which costs nothing under the two authorities, since
  Verilator is the correctness authority and a negative Quartus slack does not
  impede integrated simulation. The exploration window stays OPEN.
- **Named unspent levers**, for whoever resumes the timing campaign: registered
  one-hots at the eligibility head, so the two in-flight terms become a bit read
  rather than a decode-then-compare; and per-warp next-address precompute, which
  deletes the binary encode and the bypass select from the pick's tail. Both are
  schedule-free. What remains after them is a pipeline rank in the fetch address
  path — a schedule change, and therefore a user decision not yet taken.
- **Three structural findings** are in the verdict register: `inflight == 2` is
  unreachable in BOTH implementations, decode's pending slot is unreachable once
  fetch is the producer, and a past-the-end PC aliases (cause `0x8` deferred as
  decided, owned by the panic-controller effort — not a realignment item).
- **Still owed beside it:** the P45 recheck for the D1 exports, expected
  neutral.

User decisions, recorded here because each will be asked again:

1. **§3 — build the next-PC bypass (B), decide at P46.** The bypass ships; the
   in-flight interlock (A) is the pre-named fallback, spent only if the fit
   measures the bypass path as the critical one. The divergence question is not
   answered in the abstract — it is answered by a number.
2. **§4 — scope is fetch + IMEM + `frontend_cluster` + the minimal launch
   face.** Stops at the head face; the top-level composition with
   `issue_cluster` is the follow-on effort (§8).
3. **§7 — panic cause `0x8` is DEFERRED to the panic-controller effort** and
   registered as a known divergence. `warp_scheduler` is not touched.
4. **§5 — test authoring is NOT deferred:** the directed L1 suite and the
   front-end lockstep land in this effort.

Scope as ratified: the §4.2 fetch stage, the §4.1/§5.5 instruction memory with
a host-side load port (no DMA, no memory-system path — the TB preloads it), and
the `frontend_cluster` composition that joins them to the landed
`decode_cluster`. The output is a front end that, given a preloaded image and a
launch pulse, presents decoded instructions on `issue_cluster`'s two-deep head
face with nothing upstream of it.

> Terminology. "The fetch stage" is §4.2's first half: the per-warp PC file,
> the round-robin eligibility scan, the static branch predictor, the redirect
> apply, and the fetch→decode register. "The instruction memory" is §4.1's
> preloaded BRAM plus its load-time write port. The DMA engine, the CSR block,
> and the panic controller are NOT in this effort.

---

## 1. Why this unit, and what it is worth

`decode_cluster` landed with its fetch-side face deliberately shaped as the
SM's instruction-stream entry point (`deftly-decoding-dipper` §D4). This effort
makes that face real, and with it the front end is complete: every unit between
an instruction word in BRAM and a writeback into the GPRF exists in RTL.

Three concrete things it buys:

1. **The last sim-only piece of the datapath goes away.** `project_status.md`
   names the remaining sim-only SM logic as the front end and the control
   plane. This is the front end's second half; what is left after it is the
   control plane alone (host CSRs, DMA, panic controller, reconvergence stack).
2. **It closes the machine's outer loop.** `issue_cluster` already closes
   issue→execute→writeback. Fetch closes PC→fetch→decode→issue→resolve→PC: the
   `rdr_*` redirect that `issue_cluster` exports today into a TB gets its real
   consumer, and its `rdz_clear` input gets its real producer.
3. **It is the precondition the user's declared end-to-end effort names.** That
   effort wanted an artificial stream injected at the decode face precisely
   because fetch did not exist. With fetch it can instead run a real preloaded
   `.text`, which is a strictly better bring-up vehicle — the stream generator
   stops being a thing that has to be trusted.

## 2. The contract (pinned before any code)

### 2.1 The sim mirror

`FetchStage` (`sim/src/timing/fetch_stage.cpp`, 221 lines) is the reference,
and the spec behind it is §4.1, §4.2 and §5.5. Every rule below is already
written in one of those two places; nothing here is a new design choice.

- **Round-robin scan.** Scan forward from `rr_q`; take the first eligible warp;
  `rr_q` advances to `(rr_q + 1) % NUM_WARPS` **every cycle regardless** — on a
  successful fetch, on a skip, and on a backpressure hold.
- **Eligibility.** `active && !will_be_full`, where
  `will_be_full = size + inflight_to_w + 1 > DEPTH` and `inflight_to_w` counts
  the decode pending entry targeting w plus the fetch→decode register holding w
  (see §2.3 — this term is load-bearing, not defensive).
- **Static prediction.** Backward conditional branch (imm < 0) taken; forward
  not taken; `JAL` taken; `JALR` fall-through. Target is always `pc + imm`.
  Predicted-not-taken and non-control words advance the PC to `pc + 4`.
- **Backpressure.** `busy_q` from decode is a full stall: no fetch, no PC
  update, `rr_q` still advances, `fetch_skip_backpressure` counts. It applies
  **only when the fetch register currently holds a live word** — an empty (or
  redirect-doomed) fetch register is refilled even while decode is busy, which
  is exactly what the sim's `output_.current().has_value()` guard says.
- **Redirect (same cycle, §4.2 point 3).** `rdr_valid` ⇒ that warp's PC ← 
  `rdr_target`; its buffer flushes (already `decode_cluster`'s job); its pending
  decode entry drops (already `decode_unit`'s job); the fetch register's word
  for that warp is treated as cleared by every consumer this cycle; the warp is
  **skipped by this cycle's scan** (earliest correct-path fetch is next cycle);
  and the branch-shadow clear goes back to the scheduler.
- **Speculation never faults.** An out-of-range or wrong-path PC is normal
  (`read_relaxed`). Fetch has no fault role whatsoever — the same rule decode
  carries (§4.8.4 point 2). See §7 on cause `0x8`.

### 2.2 The faces

| Face | Direction | Peer |
|---|---|---|
| `fd_valid_q` / `fd_warp_q` / `fd_pc_q` / `fd_instr_q` | REGISTERED forward | `decode_cluster` (exists, pin-for-pin) |
| `busy_q` | REGISTERED backward | `decode_unit` (exists) |
| `ibv_q` per-warp buffer valids, `pend_valid_q` / `pend_warp_q` | REGISTERED backward | `instr_buffer` / `decode_unit` — **new exports, §4/D1** |
| `rdr_valid` / `rdr_warp` / `rdr_target` | COMBINATIONAL backward | `issue_cluster` output (exists) |
| `rdz_clear[NUM_WARPS-1:0]` | COMBINATIONAL backward | `issue_cluster` input, today PROVISIONAL (exists) |
| `deact_valid_q` / `deact_warp_q` | REGISTERED forward | `issue_cluster`/`opcol` output (exists) |
| `lch_valid` / `lch_pc` / `lch_warps` | REGISTERED forward | the host interface — **new, stubbed at the cluster edge** |
| `im_we` / `im_waddr` / `im_wdata` | REGISTERED forward | the DMA engine — **new, TB-driven here** |

Every "exists" row means the port is already on the landed module with the
right name, width and discipline; integration is wiring.

### 2.3 The eligibility test is three flop reads (a structural finding)

`instr_buffer`'s packed invariant — a warp's valid bits are contiguous from
slot 0 — makes the sim's arithmetic gate a **bit index**:

```
size >= k   <=>   vld_q[w][k-1]                    (packed invariant)
will_be_full(w)   <=>   vld_q[w][DEPTH-1-inflight_to_w]
```

So fetch needs no adder and no comparator on the buffer term: it needs the
per-warp valid vector exported as flops, and a 3:1 bit select steered by
`inflight_to_w ∈ {0,1,2}`. `full_q` alone (slot `DEPTH-1`'s bit, the only thing
exported today) is **insufficient** — it answers the `inflight = 0` case only.
Hence D1's export. For `DEPTH = 2` the `inflight = 2` case indexes below slot 0
and is forced blocked; elaboration guards it.

`inflight_to_w` itself is two equality compares against flops
(`pend_warp_q` when `pend_valid_q`, `fd_warp_q` when `fd_valid_q` and not
redirect-doomed).

## 3. THE design question: a 1-cycle instruction memory vs. the PC recurrence

**This is the only real microarchitectural choice in the effort, and it is a
user decision because two of the three answers are cycle-level divergences from
the timing model (rule 1).**

The sim reads instruction memory *combinationally* inside `evaluate()`: it
picks warp w, reads `imem[pc[w]]`, predicts from that word, and updates `pc[w]`
— all in cycle N. An M10K cannot do that. `prim_ram_sdp` at `OUTPUT_REG = 0` is
a **registered-address, 1-cycle read**: the address presented during cycle N
yields data during N+1.

That is *free* for the instruction word itself — the RAM's read register **is**
the `fd_instr_q` flop, so the fetch→decode register costs zero extra storage
and its `ren` gives the §4.2 backpressure hold for nothing. It is not free for
the **PC recurrence**: `pc[w]`'s next value depends on the word, which arrives
one cycle after the address that fetched it. If warp w is selected on two
consecutive cycles, the second selection needs a PC that does not exist yet.

Three answers, priced:

**(A) In-flight interlock.** A warp with a fetch in flight is ineligible the
next cycle. Nothing bypasses; the address path is a bare PC-register read.
- Cost: a warp can be fetched at most every other cycle. Harmless whenever ≥ 2
  warps are fetch-eligible (issue is 1/cycle anyway); it **halves front-end
  throughput when only one warp is eligible**, which caps a single-warp kernel
  at 0.5 IPC.
- A registered divergence from the timing model, needing sign-off and an
  eventual sim realignment.

**(B) Next-PC bypass (recommended).** The predecode/adder at the arriving-word
rank feeds the address mux combinationally when the same warp is re-selected —
an ordinary write-forwarding bypass on the PC file.
- **Cycle-exact with the sim.** Zero divergence, no realignment, and the whole
  front end becomes lockstep-able against `FetchStage` + `DecodeStage` +
  `InstructionBuffer` (§4/D6) — which is the highest-yield gate available for
  this unit and the strongest reason to prefer B.
- Cost: one combinational path `imem rdata_q → predecode → +imm → address mux →
  RAM address setup`. Only the low bits matter for the address ($clog2 of the
  image, 11 bits at 8 KB), so the fast adder is narrow; the full 32-bit add
  targets a flop, not the RAM.
- Risk: that path is a new timing endpoint, and it is the one P46 will be
  watching. **A is the pre-named fallback** if it does not close, at the price
  above.

**(C) Predecoded side array** (a second narrow RAM holding taken/target,
written at load time) — removes the adder from the bypass but adds a new
storage structure and a load-time image transform. Recorded as a priced,
unspent lever; not proposed.

**DECIDED (user, 2026-08-18): build B, and let P46 decide whether it stays.**
B is the only option with no divergence, and the fallback is a *deletion* (drop
the bypass, add an interlock bit), not a reshape — so building B costs nothing
if it fails. Concretely, this means:

- D3 ships the bypass, and D6's authored suite covers the same-warp
  back-to-back arms it makes reachable.
- P46 round 1 is submitted with the bypass path named in advance as the
  expected lead family, so the report either confirms or refutes it rather than
  being read for a story afterward.
- If it is the binding path, levers 1 and 2 of §D7 are spent first (both
  schedule-free). Only if those fail does A come back to the user as a
  divergence to sign off, with the measured cost of the bypass in hand.
- Nothing else in the effort branches on the answer — A and B differ by one
  eligibility term and one mux input.

**P46 DECIDED IT STAYS.** Round 1 measures the bypass at **0.46 ns** — one mux
on the address path — and the predicted `rdata_q → predecode → +imm` chain does
not appear in the violating family at all. W1 is refuted: the family launches
from the eligibility terms and captures in the image's replicated address ports,
upstream of the bypass entirely. The ratified choice is therefore **vindicated
by measurement rather than by argument**, and A is devalued rather than
triggered — deleting the bypass would recover 0.46 ns of a 4.49 ns violation at
the price of a registered cycle-level divergence and the L3 lockstep that
divergence would end. The front end keeps its cycle-exactness with the timing
model, and levers 1 and 2 of §D7 were never spent: the campaign is **parked at
round 1's shape by user decision**, red, with the window open, and the two
schedule-free levers named in the status block are what a resumption starts
from (lever 1 of §D7 targets a path now measured free, and lever 3 is the
devalued fallback).

## 4. Deliverables

### D1 — the three new backward exports (`instr_buffer`, `decode_unit`, `decode_cluster`)

`instr_buffer`: export the per-warp valid vector `occ_q[NUM_WARPS][DEPTH]`
(`full_q` stays, it is `occ_q[*][DEPTH-1]` and decode reads it). `decode_unit`:
export `pend_warp_q` (`busy_q` already *is* `pend_valid_q`). `decode_cluster`:
pass both through. Additive, no logic change, no reshape of the landed units —
but they touch a fit-closed cluster, so P45's shape is re-measured (§D7).

### D2 — `rtl/core/instr_mem.sv`

The §4.1/§5.5 instruction BRAM: `IMEM_WORDS × 32` (default 2048 = 8 KB) built
from `prim_ram_sdp` at `OUTPUT_REG = 0`, plus the load-time write port (§4.1's
"second BRAM port, idle during execution"). No new primitive class: the wrapper
exists and its semantics are documented; **only the instantiation is new**, so
`fpga_resource_budget.md`'s IMEM row (8 M10K, already estimated) moves from
estimate toward fit-confirmed in the same changeset.

Two properties fall out of the wrapper's documented power-up semantics and are
worth stating because the sim relies on the same behavior: contents power up
**zero**, so an unwritten word decodes as `INVALID` exactly like the sim's
out-of-range `read_relaxed`; and the read register's enable is the hold that
§4.2 backpressure needs. The address is `pc[$clog2(IMEM_WORDS)+1:2]` — a PC past
the end **aliases** rather than reading zero (see §7 on cause `0x8`).

### D3 — `rtl/core/fetch_unit.sv`

Pure logic; its only storage is the PC file (`NUM_WARPS × 32`), the residency
bits, `rr_q`, and the three fetch-register sideband flops
(`fd_valid_q`/`fd_warp_q`/`fd_pc_q` — the word lives in the RAM's read
register).

- **The scan.** Rotate the eligibility vector by `rr_q`, `prio_lowest_oh`
  (the `rtl/common/` reuse rule — the block exists and the scheduler already
  uses it this way), rotate back. Eligibility is `active_q & ~blocked`, with
  `blocked` the §2.3 bit select, and the redirected warp masked out.
- **The address.** `im_raddr = pc_q[sel]` — an 8:1 mux of the narrow address
  slice after the pick — with the §3(B) bypass value as a ninth input.
- **The predecode / predictor** at the arriving-word rank: BRANCH/JAL/JALR
  discrimination, the B- and J-format immediates, `taken`, `pc + imm`. It must
  be **legality-qualified exactly as `Decoder::decode` is** (a reserved BRANCH
  `funct3` is `INVALID`, not a branch, and therefore predicts not-taken) — see
  D6's free cross-check.
- **The redirect apply**, the `rdz_clear` one-hot, the hold rule, the residency
  bits (launch-set, `deact`-cleared), and the two skip pulses for observability.

**Residency is deliberately duplicated.** `warp_scheduler` keeps its own
`active_q` (reset all-active as a launch stand-in) and its comment records that
residency is properly the controller's. Fetch keeps a second copy driven by the
identical registered `deact` pulse rather than re-plumbing the scheduler —
**the P43 campaign is open and RED at −4.405 ns, and nothing in this effort may
touch `warp_scheduler`.** The duplication is documented at both sites and
asserted equal in the TB. It collapses when the control plane lands.

### D4 — `rtl/core/frontend_cluster.sv`

`fetch_unit` + `instr_mem` + `decode_cluster`, wires only. Faces: the launch
and IMEM-load ports in, the head face + `ib` occupancy out, the redirect and
`deact` in, `rdz_clear` out. This node is what the end-to-end effort composes
against `issue_cluster` by name.

### D5 — launch face (minimal, stubbed at the cluster edge)

`lch_valid` / `lch_pc` / `lch_warps`: set every named warp's PC to `START_PC`
and its residency bit, per §6.2 step 4. This is the *only* piece of the host
interface this effort implements, and it is implemented because fetch owns the
PC file and cannot be exercised without it. Argument-register preload (§6.3),
`STATUS.DONE` (§6.5) and `CTRL.RESET` (§6.6) are the control-plane effort's.
Fetch exports `all_inactive` for the eventual `DONE`.

### D6 — gates and collateral

- `.f` lists + CMake registrations for `instr_mem`, `fetch_unit`,
  `frontend_cluster`: `verilator --lint-only -Wall`, the yosys parse smoke, and
  smoke TBs in **both** X modes.
- **L1 directed suite** (test-author, adversarially from §4.1/§4.2, not from
  observed sim behavior): RR fairness including advance-on-skip and
  advance-on-hold; each of the three `inflight_to_w` cases at the exact
  boundary; the backpressure hold *and* the empty-register-refills-anyway
  corner; every static-prediction arm including the reserved-`funct3` branch;
  redirect while the same warp is (a) in the fetch register, (b) in decode's
  pending slot, (c) being selected this cycle, (d) all three at once;
  redirect-plus-backpressure in one cycle; residency set/clear; and — for
  §3(B) — the same-warp back-to-back fetch through the bypass, taken and
  not-taken.
- **Free cross-check, worth calling out:** fetch's predictor and decode's
  `predicted_taken` see the same word in the same cycle, so a one-line SVA
  `fd_valid_q |-> fetch_taken == push_entry.predicted_taken` proves the
  duplicated predecode agrees with the exhaustively-verified decode map on
  every word the TB ever fetches.
- **L3 lockstep against `FetchStage`** (+ `DecodeStage` + `InstructionBuffer`
  at the cluster), through the existing `rtl/tb/lockstep/` harness. Under §3(B)
  this is a cycle-by-cycle equality gate over random redirect/backpressure
  storms; under §3(A) it must model the divergence and is worth much less.
- **Timing-claims enumeration for the test-author dispatch:** fetch decision at
  N ⇒ fetch register at N+1 (one registered edge, the RAM's read register);
  `busy_q` is registered and consumed the following cycle; the redirect is
  same-cycle on the PC write, the scan mask, the shadow clear and the doomed
  word; `rr_q` advances unconditionally; a warp's PC updates on the cycle its
  word arrives, not the cycle its address is issued; the §3 answer determines
  whether a warp may be re-selected on that same cycle.

### D7 — the fit probes

- **P46**, `rtl/synth/probes/frontend_cluster/`, on the remote worker per
  `quartus_synthesis_worker.md` (single-session poll/harvest — the shrike
  concurrent-ssh caveat applies). Expectations recorded **before** submission
  so the harvest can falsify them: **8 M10K** (the image), 0 MLAB, 0 DSP,
  ~3.2 K flops, low-hundreds ALM above P45's, slack positive.
- **P45 recheck** (`decode_cluster` alone, D1's exports) — expected neutral;
  it is parked RED at −0.616 and this effort must not deepen that.
- No `warp_scheduler` / `issue_cluster` resubmission: nothing in this effort
  touches either module or the head face's shape.

**Pre-named timing levers**, in the order they would be spent, so a P46
campaign does not have to re-derive them:
1. Narrow the bypass adder to the address slice only (the full-width add
   targets a flop).
2. Per-warp next-address precompute, so the pick steers a mux and nothing else
   — the "work upstream before replication" lever that closed the ALU.
3. The §3(A) fallback: delete the bypass entirely.
4. `NUM_WARPS = 4`.
Watch item, from the shrike campaign: an 8-wide rotate→`prio_lowest_oh`→unrotate
network measured ~3.9 ns in the scheduler's pick core. Fetch's is the same
network over far cheaper terms with a mux instead of a bundle behind it, so the
expectation is that it closes in round 1 — but that number is why the levers are
named up front.

### D8 — documentation (trigger table)

`gpu_architectural_spec.md` (§4.1/§4.2 wording the RTL sharpens; §6.2's launch
face as implemented), `resources/rtl_arch.md` (three new files + the cluster +
the D1 exports), `resources/fpga_resource_budget.md` (the IMEM row: estimate →
fit-confirmed, and `prim_ram_sdp`'s instantiation ledger), `project_status.md`
(RTL Bring-Up Status row, verdict register if §3 lands a divergence, the
Test-Yield Log entry — zero-yield included), `UNTESTED.md` (`SYNTH-PENDING`
until P46/P45 harvest).

## 5. Phasing

1. **P0 — exports.** D1 alone: three additive ports, lint + existing decode
   suites re-run. Cheap, and it unblocks D3.
2. **P1 — the memory.** D2 + its smoke TB in both X modes. Includes the
   load-port preload path the TB and every later phase use.
3. **P2 — the fetch unit.** D3 + D4 + D6's mechanical gates, at the §3 shape
   the user ratifies.
4. **P3 — authored L1 + lockstep.** D6's directed suite and the front-end
   lockstep.
5. **P4 — fit and closeout.** D7 submissions, D8 docs, harvest, realignment if
   §3(A) was chosen.

**Test authoring is not deferred** (same reasoning as `dipper`): the unit's
contract is spec-level — round-robin fairness, an eligibility predicate, a
redirect — none of it structure-coupled, and it survives a §3 reshape re-pinned
rather than re-derived. If P46 opens a multi-round campaign, the settle-first
rule re-engages for anything *new*.

## 6. Risks and watch items

- **The §3 bypass path is the effort's one timing risk.** Fallback pre-named
  and cheap (§3(A)); levers listed (§D7).
- **P43 is open and RED.** Nothing here touches `warp_scheduler`. The residency
  duplication (§D3) exists specifically to keep it that way, and the head face
  is untouched, so P44 does not reopen.
- **The `deact` rank.** The sim forwards ECALL retirement combinationally
  within the tick; the RTL pulse is registered out of `opcol`. Whether fetch
  sees it on the same modeled cycle is a rank question to pin against the sim
  during D3 — it is one cycle on a once-per-warp path, but it must be
  *established*, not assumed, or the lockstep will find it as a divergence and
  the diagnosis will cost more than the check.
- **Buffer depth 3.** §4.2's default and the sim's. Now that fetch exists the
  composed front end may want to revisit it; it is a parameter, and it is a
  decision for the end-to-end effort, not this one.

## 7. Explicitly out of scope

- **The DMA engine and the CSR block** (§6.1/§6.7). The IMEM load port is a
  write port at the cluster edge; the TB drives it. Its shape is deliberately
  the DMA's eventual one (sequential word writes from address 0).
- **Runaway-fetch panic, cause `0x8`** (§4.8.2). It registers at *issue*, from
  a committed-path fetch past the end of the image, and the RTL entry
  (`ib_entry_t`) carries no out-of-bounds bit. Under this effort a past-the-end
  PC **aliases** within the image; if that word is illegal it panics as cause
  `0x2` at issue. Carrying `0x8` exactly needs one bit on `ib_entry_t` and a
  cause arm in `warp_scheduler` — i.e. it touches the RED unit — so it belongs
  to the panic-controller effort, which owns §4.8 anyway. Registered as a known
  divergence, not silently accepted.
- **Per-lane active masks and the reconvergence stack** (standing user
  decision). `rdr_*` carries `DIVERGE_PUSH`/`JOIN_SWITCH` redirects as ordinary
  flush+set-PC today, which is exactly what §4.2 says it is, so nothing here
  has to be undone when the stack lands.
- **`STATUS.DONE` / `CTRL.RESET` / argument preload.** `all_inactive` is
  exported; the controller consumes it.

## 8. What the follow-on end-to-end effort will still need

- `frontend_cluster` + `issue_cluster` + the four execution units + the LSU /
  scratchpad / tensor / copy clusters composed at the top level, with `mask_q`
  tied all-active.
- A GPRF preload path (§6.3's argument registers) or a program prologue.
- The panic face resolved or stubbed, and a termination detector.
- An image loader in the harness: `.text` from the existing benchmark ELFs,
  written through the IMEM load port before the launch pulse.
