# Front-end timing closure (fetch + decode + instruction buffer), campaign plan

**Unit:** `frontend_cluster` = `fetch_unit` + `instr_mem` + `decode_cluster`
(`decode_unit` + `instr_buffer`), probe P46 (`rtl/synth/probes/frontend_cluster/`,
job `rtl-frontend-cluster`).
**Method:** `resources/rtl_timing_closure_playbook.md`.
**Base commit:** `0ce4e88` (branch `feature-exploration`), 2026-08-27.
**Owner direction (2026-08-27):** close the front end at 150 MHz; ONE additional
pipeline rank is pre-authorized (spend it deliberately, with the split stated);
the branch redirect WILL be registered, so the front end may receive it through
flops; work autonomously; consult only if a second rank is the only path, or on a
wall.

---

## 1. Where the front end stands (round-4 census, `rtl-frontend-cluster`, N=1)

Headline −3.448 (m40c) / −3.231 (100 °C), standard effort. The census of the
5,000-pair report at both corners is three families, in this order:

| Family | Slack | What it is |
|---|---|---|
| M10K read data → decode map → `legal` → `is_invalid` → push mux → buffer write (`entry_q`) | −3.45 / −3.23 | five LUT levels after the image's 2.66 ns clock-to-out **and a −1.24 ns clock skew** (the M10K column's clock arrives late relative to the LAB flops). M10K-launched paths get ~2.7 ns of logic, i.e. ONE comfortable level, two at +0.2. |
| M10K read data → predecode → `+imm` → address mux → M10K address (the bypass arm) | −3.19 | the same launch penalty into the same block: physically dead with no logic at all |
| flop (`pend_valid_q`, `rdr_valid_q`, `active_q`, `valid_q`, `fd_oh_q`, harness `ctrl_r_q`) → eligibility → two `prio_lowest_oh` encodes → select → two-level address mux → M10K address | −2.95 / −2.03 (100 °C) | six LUT levels, **64 % wire**, 9.3 ns of data delay against a 6.36 ns budget (the M10K address setup itself is only ~0.17 ns) |
| harness `ctrl_r_q` (= `hd_pop`) → shift/write select → `entry_q` | −2.37 | the buffer's pop path; in the machine its launch is the scheduler's late pop pulse |

Two physical facts drive every decision below: **anything the image feeds must
be captured after at most two LUT levels**, and **the M10K address must be
produced from flops in at most four**.

## 2. The contract (playbook §2)

1. **Gate posture.** P46 is a leaf-unit gate: 150 MHz hard, standard effort,
   `--parallel=1`. Resources: 8 M10K (the image; round 1 measured 7 on the old
   width slicing — read the harvest) / 0 MLAB / 0 DSP exact.
2. **Cycle-identity.** The campaign is NOT cycle-identical: the owner
   pre-authorized one rank and the registered redirect. Every divergence is a
   ledger entry (§5) with its class and its measured workload cost; nothing
   else diverges. TB expectation changes are permitted ONLY for a ledger entry
   and each changed CHECK is attributed to its entry in the round report.
3. **Watch classes.** W1 the decode map's depth after the word; W2 the pick's
   depth and wire; W3 the arrival-rank PC write (M10K → adder → PC file);
   W4 the buffer's pop-to-write path; W5 the `im_ren` cone (the hold).
4. **Schedule budget.** One rank, spent in DECODE (§3.2). The fetch side gets NO
   rank: the fetch loop is closed by sequential prefetch (§3.1), and the pick by
   a registered exact eligibility precompute — work upstream of the rank, not a
   rank. A second rank is the owner's decision.
5. **Adoption rule.** Cycle behaviour within the ledger + target family retired
   from the census → adopt, headline or not.
6. **Test posture.** Window OPEN; no new structure-coupled collateral. Existing
   TBs are retimed for ledger entries only. The fetch L3 lockstep against
   `FetchStage` is PARKED for the campaign (the sim is realigned once, at
   convergence) and carried in `UNTESTED.md`.
7. **Sim realignment** at convergence, after owner sign-off of the final shape.
8. **Latency cheap, throughput sacred.** The decode rank adds one in-flight
   stage to §4.2's capacity gate; at `IB_DEPTH = 3` that caps a SINGLE warp's
   streaming fetch below 1/cycle (Little's law: three slots over a three-cycle
   fetch→slot pipe). `IB_DEPTH = 4` restores it. The depth is geometry (owner's);
   the campaign prices both in the sim and reports.
9. **No doc churn until adoption.** Rounds ship RTL + `expected.json` prose +
   the UNTESTED bullet.

## 3. The target shape ("front end v3")

### 3.1 Fetch: `fetch_unit`

**F1 — registered exact eligibility.** `elig_q[w]` is computed at cycle N for
cycle N+1 from everything known at N, and is EXACT. The gate quantity
`S = size + inflight` is unchanged by a push (an entry moves from the rank
into a slot) and by a rank load (the word moves from the fetch register into
the rank), so from committed state `T(N) = size(N) + dq(N) + pend(N) + fd(N)`
(the buffer's `occ_q`, decode's qualified `dq_oh_q` / `pend_oh_q`, fetch's own
`fd_oh_q`): `S(N+1) = T − hd_pop[w] − dead[w] + newpick[w]`, with `dead` the
standing word leaving without enrolling (`fd_oh_q & doomed_spec`) and
`newpick = !hold & sel_oh[w]`; a redirected warp's S is zero. Spec §4.2's gate
is `S >= IB_DEPTH`. `T` is six flop inputs at the default depth, so each
threshold `T >= cap−1 … cap+2` is one LUT; `blocked` is a select on
`hd_pop`/`dead`, and `elig_d = act_d & !rdr_oh_q & !(newpick ? blk_fetch :
blk_nofetch)` is one LUT behind `sel_oh`. The only terms applied live at N+1
are the two transient kills (redirect, retirement), which arrive as one
registered one-hot `kill_oh_q`. (The first cut read the decode side's
next-state `occ_d`, which measured ~5 levels deep on the push path — the
committed-plus-deltas form replaced it before the first fit.)

**F2 — pointer-priority plane.** `prio_q[w][v]` = "v precedes w in cycle N+1's
scan order" (`pos(x) = (x − rr_d) mod N`, `prio = pos(v) < pos(w)`), registered
from `rr_d`. The pick is `sel_oh[w] = live[w] & ~|(live[v] & prio_q[w][v])`
with `live = elig_q & ~kill_oh_q` — two LUT levels, no encoders, no `any_hi`
select. Exhaustive identity against the pointer-mask double encode over all
`rr × elig` (2,048 cases) ships with the round.

**F3 — all-flop address candidates.** `nxt_q[w]` (the sequential-prefetch PC,
§F4) is the candidate for every warp; the kept two-level AND-OR mux stays. Four
levels flop → M10K address.

**F4 — sequential prefetch with squash (replaces the bypass; ledger D3).**
`nxt_q[w]` advances by 4 on every fetch of w (per-warp incrementer off the
flop). The arriving word is captured RAW at the M10K's edge (`arr_word_q`,
`arr_pc_q`, `arr_oh_q`, `arr_valid_q` — zero levels) and the next cycle
computes taken/JAL and `arr_pc_q + imm` from flops, writing `nxt_q[w]` on a
taken arrival. Two dooms follow: (a) a fetch issued while its own warp's
previous word was arriving (`spec_q`) is dead if that word turns out taken
(`doomed_spec = spec_q & taken(arr_key_q)`); (b) a fetch issued the cycle after
a taken arrival used a stale `nxt_q` and is dead too (`spec2_q`). Dead words are
masked at every consumer exactly like a redirect-doomed word (`fd_live`). A
word's arrival rank is captured once (`fd_new_q <= !hold`), so a held word does
not re-write the PC file. Priority on `nxt_q`: launch > redirect > taken target
> sequential increment.

**F5 — the hold.** `hold = busy_q & fd_valid_q & !doomed_rdr & !doomed_spec`;
`im_ren = !hold` (a read with nothing picked lands a word that `fd_valid_q`
marks absent — harmless); the sideband enables stay on `fetch_go`.

**F6 — transients as registered one-hots.** `fetch_unit` takes `rdr_valid_q`,
`rdr_oh_q`, `rdr_tgt_q`, `deact_oh_q` and `kill_oh_q` (== `rdr_oh_q |
deact_oh_q`) as REGISTERED inputs; `rdz_clear = rdr_oh_q`. The boundary
register lives in `frontend_cluster` (§3.3).

### 3.2 Decode: the rank (`decode_unit`)

The one rank goes between the decode key and the buffer: the 31
legality-qualified form terms `t_*` (two levels off the word: +0.2 ns against
the M10K budget — nothing deeper may be captured) are registered as `dq_t_q`
beside the raw word, PC, warp (binary + one-hot) and valid. Cycle 2 forms the
fields (immediate selects, unit/op masked ORs, `legal`/`is_invalid` as a
two-level OR), the pend/fresh push mux and the buffer write — four levels
from flops, with the last OR of every masked field merged into the push mux so
the `is_invalid`-dependent bits do not cost a fifth. The pending slot keeps
today's registered `busy_q` semantics: `dq` always advances unless `busy_q`
stands (the hold freezes `fd` and `dq` together); a refused `dq` entry loads
`pend`. Decode exports the committed in-flight one-hots `dq_oh_q` /
`pend_oh_q` (all-zero when empty) for F1 and reads `fd_live` (fetch's doom-masked valid) for the
`dq` load. The redirect arrives as `rdr_oh_q`: it drops the `dq` and `pend`
entries of its warp and flushes the buffer (`flush_oh`), all in the cycle the
registered one-hot stands.

### 3.3 The cluster: `frontend_cluster`

No longer wires-only: ONE registered stage at the boundary turns the
combinational `rdr_valid/rdr_warp/rdr_target` and `deact_valid_q/deact_warp_q`
into `rdr_valid_q`, `rdr_oh_q`, `rdr_tgt_q`, `deact_oh_q`, `kill_oh_q`. External
ports unchanged; `rdz_clear` acquires registered semantics (the shadow clears
one cycle later — conservative). `IB_DEPTH` is one parameter for both halves as
before; `occ_q`, `dq_oh_q`, `pend_oh_q`, `fd_live` are cluster-internal wires
and `hd_pop` reaches fetch as well as the buffers.

### 3.4 Port contract (the coordination surface — build to this exactly)

`fetch_unit`:
```
in  lch_valid, lch_pc[31:0], lch_warps[NW]                 (as today)
in  deact_oh_q[NW]                                          REGISTERED one-hot-or-zero
in  rdr_valid_q, rdr_oh_q[NW], rdr_tgt_q[31:0]              REGISTERED
in  kill_oh_q[NW]                                           REGISTERED, == rdr_oh_q | deact_oh_q
out rdz_clear[NW]                                           = rdr_oh_q
in  busy_q                                                  REGISTERED (decode's pending valid)
in  dq_oh_q[NW], pend_oh_q[NW]                              REGISTERED one-hots, all-zero when empty
in  occ_q[NW][IB_DEPTH]                                     REGISTERED committed packed valid array
in  hd_pop[NW]                                              COMBINATIONAL backward (the scheduler's pop)
out fd_valid_q, fd_oh_q[NW], fd_warp_q[WARP_W], fd_pc_q[31:0]   REGISTERED (as today + one-hot)
out fd_live                                                 COMBINATIONAL = fd_valid_q & !doomed
out im_ren, im_raddr[AW]; in im_rdata_q[31:0]               (as today)
out active_q[NW], all_inactive, skip_backpressure, skip_all_full
out arr_taken, arr_next_pc[31:0]                            observability: the arrival rank's verdict (replaces pd_*)
```
(`pend_oh_q`, `occ_q`, `rdr_valid/rdr_warp/rdr_target`, `deact_valid_q/deact_warp_q`,
`pd_taken/pd_next_pc` are removed.)

`decode_unit`:
```
in  fd_valid_q, fd_live, fd_oh_q[NW], fd_warp_q, fd_pc_q, fd_instr_q
out push_valid, push_warp, push_entry                        (from the dq rank)
out busy_q                                                   REGISTERED
out dq_oh_q[NW], pend_oh_q[NW]                               REGISTERED one-hots, all-zero when empty
in  full_q[NW]                                               (as today)
in  rdr_oh_q[NW]                                             REGISTERED one-hot (replaces rdr_valid/rdr_warp)
```
`instr_buffer`: `flush_valid/flush_warp` → `flush_oh[NW]` (registered one-hot);
`occ_q` output kept. Everything else unchanged.
`decode_cluster`: passes `fd_live`, `fd_oh_q`, `rdr_oh_q` in; `dq_oh_q`,
`pend_oh_q`, `ib_occ_q` out.
`frontend_cluster`: external ports unchanged.

## 4. Expected numbers (pre-registered)

- Decode family: cycle 1 = M10K + two levels ≈ +0.2; cycle 2 = four levels from
  flops ≈ +0.5–1.0. The family leaves the top-100.
- Bypass arm: deleted (no M10K → M10K path remains).
- Pick: four levels flop → M10K address ≈ +0.2–0.4 (wire-sensitive).
- Arrival rank: zero levels at capture; the target add the next cycle ≈ +1.5.
- Next binder after this round: the buffer's pop → write family (~−2.4 from a
  harness flop; the lever is pre-named: precompute the pop/no-pop write
  branches so `hd_pop` enters the entry LUT last, with per-slot replicas).
- A NEGATIVE result means: the M10K clock skew or the address-mux wire is
  worse than the round-4 placement showed; the remedy is placement/keep work
  on the mux's last level, not more logic levers.

## 5. Divergence ledger (from the timing model; realigned once at convergence)

| # | Divergence | Class | Authorization |
|---|---|---|---|
| D1 | Redirect (and retirement) registered once at the front-end boundary: the flush, the PC write, the doomed word, the scan mask and `rdz_clear` land one cycle after the ALU asserts | +1 cycle mispredict refill; one more wrong-path word may be fetched and is doomed | owner, 2026-08-27 |
| D2 | One decode rank: word → form terms (flops) → fields/push → buffer; fetch→buffer latency +1; the rank is an in-flight stage in §4.2's gate | +1 issue latency; single-warp streaming needs `IB_DEPTH = 4` | owner (the rank); depth = owner's geometry, priced |
| D3 | Sequential prefetch: no next-PC bypass; a same-warp re-pick while its word is arriving fetches `pc + 4` and is squashed if that word predicts taken; the target is fetchable two cycles after the arrival | single-warp: two dead slots per taken branch/JAL when re-picked back-to-back; multi-warp: a dead slot only when the same warp is re-picked | forced by the measured dead bypass (round 4) — no cycle-exact 150 MHz answer exists; reported, not asked |
| D4 | Eligibility precompute: exact (see F1); NOT a divergence — recorded so the claim is reviewed | — | — |
| D5 | `im_ren = !hold`: the image is read on every non-held cycle, a word landing with nothing picked is marked absent by `fd_valid_q` — pin-visible, no cycle effect at any face | none (internal) | orchestrator, 2026-08-27 (flagged by the fetch implementer) |
| D1-ext | (lever G) the pick reads registered partials, so the redirected/retiring warp is NOT masked in the cycle its registered transient stands: it may win that slot once and the word is doomed (`rdr_oh_q2`/`deact_oh_q2`) | a dead fetch slot in ~0.11 % of cycles; priced V6/V7: +0.1 pp on the 25-bench mean, flagship deltas inside the re-phasing floor | orchestrator, 2026-08-27 (priced) |
| D6 | (lever G) the word standing in the fetch register when the registered retirement stands is doomed rather than enrolled into the retiring warp's buffer (the timing model enrolls it; everything after the retiring ECALL is dead code, §6.5) | inert (no issue ever reads it) | orchestrator, 2026-08-27 |
| D7 | the SM composition: every branch-shadow clear that accompanies a redirecting resolve (the stack's `rc_clear` on a walk's completing pop, the ALU's drain-pop clear) defers to the registered `rdz_clear` — without it the scheduler issues one wrong-path instruction from the not-yet-flushed head (caught by `tb_sm_outer_cluster`) | part of D1's own +1 cycle; no additional cost | orchestrator, 2026-08-27 |

## 6. Round record (all `--parallel=1`, standard effort, slack 100 °C / m40c)

| Round | Job | Slack | ALM / regs | Verdict |
|---|---|---|---|---|
| r5base | `rtl-frontend-cluster-r5base` | −3.482 / −3.668 | 3,313 / 6,200 | same-tree baseline of `0ce4e88`; four M10K-launched families + the pick |
| r5 (v3) | `-r5` | **−0.504 / −0.431** | 3,519 / 6,573 | every M10K-launched family gone; binders now `elig→nxt_q`, `rdr_oh_q→entry_q`, `t_*→entry_q`, the 4-level pick (−0.33) |
| r5 raised effort | `-r5eff` | −0.659 / −0.750 | 3,529 / 6,499 | NEGATIVE datapoint: physical synthesis reshapes the netlist; the residual is not placement |
| A (taken bit at the M10K edge) | `-r6a` | −0.607 / −0.613 | 3,567 / 6,501 | retires the `nxt_q` family (headline = buffer placement); ADOPT |
| C (`nxt_q` write: no wide-OR, early arms pre-merged, no CE fan-out) | `-r6c` | −0.775 / −0.840 | 3,477 / 6,548 | retires `nxt_q` (all pairs moved by placement); ADOPT |
| E (`sel_oh` replicas + narrow address net) | `-r6e` | −0.866 / −0.790 | 3,522 / 6,506 | NEGATIVE on its own target (`prio_q→addr` −0.59 from −0.33); REFUTED at this layout |
| ACE | `-r6ace` | −0.477 / −0.497 | 3,517 / 6,539 | fetch families retired; buffer write side binds |
| AC | `-r6ac` | −0.422 / −0.416 | 3,521 / 6,583 | combination minus the negative: `nxt_q` gone, `t_*`/`rdr→entry` remain |
| B (one-hot push face, redirect as a per-warp mask) | `-r6b` | **−0.235 / −0.079** | 3,820 / 6,601 | 39 / 5 negative pairs; the whole buffer-write family gone; ADOPT |
| D (push-bit replicas ×4) | `-r6d` | −0.809 / −0.811 | 3,833 / 6,640 | NEGATIVE (all pairs; +300 ALM); REFUTED |
| BD | `-r6bd` | −0.426 / −0.322 | 3,843 / 6,658 | worse than B alone: D confirmed negative |
| F (balanced kept `legal` partials) | `-r6f` | −0.530 / −0.501 | 3,513 / 6,530 | retires the `t_*` family; ADOPT |
| BDF | `-r6bdf` | −0.638 / −0.572 | 3,802 / 6,620 | D confirmed negative again |
| ABC | `-r6abc` | −0.207 / −0.072 | 3,845 / 6,581 | 1 / 1 negative pair (`fd_oh_q→nxt_q`) |
| **ABCF** | `-r6abcf` | **−0.092 / −0.067** | 3,868 / 6,660 | 18 / 3 negative pairs; the only family is the 4-level pick (6.03 ns dd, 3.5 wire) |
| ABCF at `IB_DEPTH = 4` | `-r6abcf-d4` | −0.210 / −0.141 | 4,513 / 7,655 | 78 / 17 negative pairs, same family; +645 ALM for the fourth slot |
| G (registered pick partials, winner in one lookup; D1-ext + D6) | `-r6g` / `-r6g-d4` | (pending) | | address path 3 levels; recurrence 5 |

## 7. Rounds (as planned)

- **r5 base** — the same-tree refit of `0ce4e88` (the buffer's pending-bit
  change post-dates round 4). Job `rtl-frontend-cluster-r5base`.
- **r5 (structural)** — v3 as one shape (fetch v3 ∥ decode rank ∥ boundary
  register), fitted as the combination; the sibling fits for attribution are
  "v3 minus the decode rank" (decode at the old shape, expected red on the
  decode family only) and "v3 minus fetch v3" (only if r5's pick family
  survives). Raised-effort take on the best.
- **r6 (peel)** — the buffer's pop → write branch precompute, then whatever the
  r5 census names.

## 8. Staffing

Parallel single-owner worktrees off `0ce4e88`: `fe-v3-fetch` (`fetch_unit`,
`frontend_cluster`, the probe harness, `fetch_unit` TB retimes), `fe-v3-decode`
(`decode_unit`, `instr_buffer`, `decode_cluster`, their TB retimes),
`fe-v3-price` (sim-side pricing of D1/D2/D3 at depth 3 and 4 — report only,
nothing lands). The orchestrator integrates, runs every gate, submits every fit,
and retimes `tb_frontend_cluster` after integration.
