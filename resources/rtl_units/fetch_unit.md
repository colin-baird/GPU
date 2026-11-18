# fetch_unit

`rtl/core/fetch_unit.sv`, the spec §4.2 fetch stage. Sim mirror: `FetchStage`
(`sim/src/timing/fetch_stage.cpp`) with `StaticDirectionalBranchPredictor`
(`sim/src/timing/branch_predictor.cpp`).

## Contract

- **Launch in** (REGISTERED forward, §6.2 step 4). `lch_valid` sets each warp
  named in `lch_warps` to `nxt_q = lch_pc` and sets its residency bit; the warp
  is first eligible the next cycle.
- **Retirement in** (`deact_oh_q`, REGISTERED forward, §6.5). One-hot or zero;
  clears the residency bit at this edge.
- **Redirect in** (`rdr_valid_q` / `rdr_oh_q` / `rdr_tgt_q`, REGISTERED
  forward, registered once by `frontend_cluster`). `rdr_oh_q` is one-hot or
  zero and non-zero exactly while `rdr_valid_q` stands. Applied in the cycle it
  stands: `nxt_q` takes the target and the warp's word in the fetch register
  is doomed. `rdz_clear` is `rdr_oh_q` (§4.2 point 3 clears
  `branch_in_flight` as part of the fetch-stage apply).
- **Decode committed state in** (REGISTERED backward). `busy_q` is decode's
  pending-slot valid; `dq_oh_q` and `pend_oh_q` name the warp in decode's rank
  and pending slot, one bit or none; `occ_q` is the buffer's valid array,
  packed from slot 0, so `occ_q[w][k-1]` means "warp w holds at least k".
- **Pop in** (`hd_pop`, COMBINATIONAL backward). Read per warp; `hd_pop[w]` implies `occ_q[w][0]`.
- **Fetch→decode register out.** The sideband `fd_valid_q` / `fd_oh_q` /
  `fd_warp_q` / `fd_pc_q`; the word is `instr_mem`'s `rdata_q`. `fd_live`
  (COMBINATIONAL) is `fd_valid_q` with every doom masked; decode gates its rank
  load on it.
- **No writeback-stall input.** §4.2: the front end is outside the §4.7 freeze;
  a redirect registered on the branch's first resolve cycle is applied on the
  next, frozen or not. A frozen front end would drop that apply.
- **No fault port.** A wrong-path or past-the-end PC is speculation (§4.2,
  §4.8.4); `instr_mem` aliases it within the image, and an illegal word on the
  committed path panics at issue (§4.8).

## Schedule

Every cycle runs three ranks.
- **Pick.** `sel_oh` from `elig_q` and `pblk_q`; it steers the AND-OR mux of
  the `nxt_q` flops onto `im_raddr`. A word whose address is presented in cycle
  N stands on `im_rdata_q` in N+1 beside the `fd_*_q` sideband.
- **Arrival.** In the cycle a word stands in the fetch register,
  `arr_word_q` captures it raw and `arr_taken_raw_q` its §4.2 direction bit.
  The next cycle `arr_taken` qualifies that bit with `arr_valid_q`, the target
  is formed from `arr_pc_q`, and `nxt_q` takes it on a taken verdict.
- **Precompute.** `elig_d` and `pblk_d` for the next cycle from committed
  state, this cycle's pop and pick, and the pointer's next value.

A taken word standing in the fetch register at cycle A whose warp is picked at
A and again at A+1 produces two dead words; the target is fetched at A+2. A
warp not re-picked until A+2 produces none.

A redirect or retirement standing at cycle R is applied at R; the doom window
covers R and R+1.

## Invariants

1. **Eligibility is exact.** `elig_q[w]` is residency AND `S[w] < IB_DEPTH`, with
   `S = size + inflight` (§4.2). `p_elig_matches_the_gate` (`rtl/formal/fetch_unit_sva.sv`)
   checks the threshold arithmetic; the conservation argument below is unchecked here (the
   L1 suite drives the decode faces as free pins; `tb_frontend_cluster.cpp` runs the gate
   against the real decode rank and buffer, without `busy_q`).
2. **The pick is one-hot or zero.** `p_pick_onehot0`, `p_pick_matches_the_scan`.
3. **`fd_oh_q` is non-zero exactly while `fd_valid_q`.** `p_fd_onehot_is_its_binary_twin`.
4. **The raw direction bit equals the predictor map on the captured word.** Checked by
   `p_taken_bit_matches_the_word`; a divergence would steer the PC file off the exported verdict.
5. **A doomed word is never enrolled.** Transient doom: `p_transient_dooms_its_word`,
   `p_stale_pick_word_is_not_live`; squash: the L1 suite's enrollment ledger.
6. **A word's arrival writes the PC file at most once.** `arr_valid_q` takes
   `fd_live && fd_new_q`; a held word re-arriving would revert a sequential
   increment issued behind it. `p_verdict_inert_without_a_new_live_word`.
7. **Residency agrees with the scheduler's from a launch onward, retirements aside.** Unchecked.

### The maintained quantity

Let `T[w] = size[w] + dq[w] + pend[w] + fd[w]`: every instruction of warp w in
the front end (buffer, decode rank, decode pending slot, fetch register).
`S = T`. Per transition:

| Transition | Effect on T |
|---|---|
| Push (rank or pending slot writes a buffer slot) | unchanged (a move) |
| Rank load (live fetch-register word enters the rank) | unchanged |
| Refusal (rank entry loads the pending slot) | unchanged |
| Hold (`busy_q` over a live word) | unchanged |
| Pop (`hd_pop[w]`) | −1 |
| Pop and push together | −1 (the push is a move) |
| Fetch of a new word (`!hold && sel_oh[w]`) | +1 |
| Squash (`dead[w] = fd_oh_q[w] && (kill_win_oh[w] \|\| doomed_spec)`) | −1 |
| Redirect (`rdr_oh_q[w]`) | buffer and decode slots empty at N+1; only a word w won at N remains, and `dead` removes it |
| Launch | unchanged (from idle, T = 0) |

The fetch term is the pick, not the register's next state: under a hold the
register retains a word T already counts. The register's term counts the
slot (§4.2's `current_output.warp == W`), so a word standing there counts on
the cycle it is discarded and `dead` removes it at the edge it leaves. `dead`
covers the whole doom: its transient half matters on exactly one cycle, the
one after a redirect, when the buffer and decode slots are empty and the only
entry left is the dead word the redirect cycle fetched. For a retiring warp it
never matters, because `act_d` has already made the warp ineligible.

**Nothing is lost.** A rank entry the buffer refuses always finds the pending
slot free, because an occupied pending slot is `busy_q`, which freezes the
rank. The register's live word always reaches the rank, because `busy_q` over
a live word is the hold, which freezes the register too. The register advances
under a frozen rank only when its word is not live, which `dead` counts.

So for a warp not being redirected
`S(N+1) = T(N) − hd_pop − dead + (!hold && sel_oh)`, and
`blocked_d = S(N+1) >= IB_DEPTH`, forced off while `rdr_oh_q[w]` stands.

**Four thresholds, not an adder.** Expanded, the gate is
`T >= IB_DEPTH + pop + dead` without a fetch and
`T >= IB_DEPTH − 1 + pop + dead` with one, so
`tge[i] = (T >= IB_DEPTH − 1 + i)`, i = 0..3, is all that is needed. With
`n = dq + pend + fd`, `T >= m` is `size >= m − n`, one bit of `occ_q[w]`; a
negative index is the tautology `size >= 0` and an index past the depth is
impossible, so both ends are constants. `blk_fetch` and `blk_nofetch` are
formed beside the pick and the pick chooses between them.

### The pick

§4.2's scan takes the eligible warp of least scan position
`pos(x) = (x − rr) mod NUM_WARPS`. With `prio_d[w][v] = pos(v) < pos(w)` formed
from `rr_d` (the pointer advances unconditionally, so its next value is known),
`sel_oh[w] = elig_q[w] && !|(elig_q & prio[w])`. The reduction is formed a
cycle early from `elig_d` and `prio_d` and committed as `pblk_q`, one partial
per group of `PGRP` warps. The result is one-hot or zero because `prio` is a
strict total order.

`elig_q` and `pblk_q` are committed before the cycle's redirect and retirement
are known, so a warp being redirected or retired can still win the pick in that
cycle and fetch from the address being replaced. That word is dead and the
doom window retires it.

### The doom window

`kill_win_oh = rdr_oh_q | rdr_oh_q2 | deact_oh_q | deact_oh_q2`. The second
cycle catches exactly the fetch issued during the first: when `rdr_oh_q2[w]`
stands, the register holds either the word fetched while `rdr_oh_q[w]` stood
(w's only if w won that pick), or a word held from that cycle, which cannot be
w's because w's word then was doomed and a doomed word is never held (`hold`
is guarded by `fd_live`). A redirect needs no sequential doom: the warp's
word is doomed, `nxt_q` takes the target at that edge, and the next fetch reads
it. A retiring warp's words are dead because the ECALL is older than them
(§6.5).

### The sequential squash

The sequential arm of `nxt_q` is a guess that two fetches of the same warp can
use before a taken arrival corrects it. `spec_q` marks a fetch issued while
its own warp's word stood in the fetch register; one cycle later `arr_*`
describes that word, so `spec_q && arr_taken` dooms the guess with no warp
compare (`spec_q` was `sel_oh & fd_oh_q`, and `arr_oh_q` is that `fd_oh_q`).
`spec2_q` marks a fetch issued while a taken arrival for its warp was being
resolved; it read the pre-target `nxt_q`. Both terms are needed: when the
standing word is itself spec-doomed its `arr_valid_q` is clear, so only
`spec2_q` retires the fetch issued behind it.

## Why this shape

- **The word is captured raw.** A path launched by the image's read data has
  little budget, so `arr_word_q` takes `im_rdata_q` through no logic and the
  immediates and target adds run from that flop the next cycle. The direction
  bit is the one exception: it feeds the squash, the hold, `fd_live`, the read
  enable and the eligibility precompute, so it is decoded at the word's own
  edge and those consumers read a flop.
- **The address is produced from flops in few levels.** Eligibility and the
  pick's partials are registered, so the pick is one lookup from flops and the
  address mux behind it selects among plain `nxt_q` flops. As a consequence
  there is no path from the arriving word to the image address, and the fetch
  loop closes by sequential prefetch plus squash.
- **`nxt_q` has no clock enable.** The three early arms (launch, redirect,
  taken arrival) resolve beside the pick; the pick then chooses between that
  value and the per-warp increment, with retain carried as data.
- **`im_ren = !hold`, not `fetch_go`.** The read enable shares the address's
  budget, so the pick's "anything won" reduction stays out of it. A read
  accepted with nothing picked lands a word `fd_valid_q` marks absent, and the
  word it overwrites was taken by decode, doomed, or itself marked absent.
- **The hold is guarded by `fd_live`.** An empty or doomed fetch register is
  refilled under `busy_q`; holding it would cost a fetch slot on every bubble
  that coincides with a decode stall. The round-robin pointer advances under a
  hold (§4.2).
- **The predictor map is duplicated in `decode_unit`.** Decode's copy rides on
  `ib_entry_t.predicted_taken` to the ALU's resolve; this copy steers the PC
  file. Reconstructing the target here is cheaper than carrying a 32-bit
  predicted target with the entry. Both copies match
  `StaticDirectionalBranchPredictor::predict()`, including the reserved-funct3
  qualification.

### Two residency planes

`warp_scheduler` keeps its own `active_q`, reset all-active; this unit keeps a
second, reset all-inactive per §6.6, so nothing is fetched before a launch.
Both take the same launch pulse; of `opcol`'s retirement face the scheduler takes the
unfrozen cycle, this unit `frontend_cluster`'s copy a cycle later, frozen or not, so the
planes differ around a retirement. Here a launch sets the named warps and leaves the rest;
the scheduler replaces its plane with `lch_warps`, which keeps an unlaunched warp out of
§4.9's barrier-release target. That agrees because §6.2's launch is a whole-kernel
operation from idle; a subset launch while a kernel runs would make them disagree.
