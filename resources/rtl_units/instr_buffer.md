# instr_buffer

`rtl/core/instr_buffer.sv`, the spec §4.2 per-warp instruction buffers as one
unit. Sim mirror: `InstructionBuffer`
(`sim/include/gpu_sim/timing/instruction_buffer.h`), one per `WarpState`.

## Contract

- **Push** (from decode). `push_oh` names the warp, one-hot or zero, and is the
  per-warp write enable; the entry lands in the lowest slot free after this
  cycle's shift. `push_pend_bits` carries the entry's three §8 pending bits,
  equal to `(pending(N) & ~clr(N))` at its fields for a push in cycle N.
- **Head face** (REGISTERED forward, to `issue_cluster`). Two entries per warp,
  `hd0_*` = slot 0 and `hd1_*` = slot 1, flattened warp-major. Two deep so a
  warp can issue every cycle through the three-rank issue path (`issue_pkg`).
- **Pop** (`hd_pop`, COMBINATIONAL backward). Applied at the edge it is
  presented on; correct for any subset of warps.
- **Flush** (`flush_oh`, REGISTERED). The §4.2 redirect as a one-hot or zero;
  the per-warp flush enable.
- **Backpressure** (`full_q`, `occ_q`, REGISTERED backward). Committed state
  with no same-cycle pop credit, as the sim's `is_full()`. `full_q[w]` is
  `occ_q[w][DEPTH-1]`.
- **Scoreboard source** (`pending_q`, `cmt_*`, `set_prev_*`, REGISTERED
  forward). The committed pending plane, the scoreboard's clear port and the
  previous cycle's set port, each with the scoreboard's x0 discard (§7).
- **Pre-read** (`pre_*`, from and to decode). `pre_take` is decode's
  `fd_take`; `pre_warp` and the low `DEST_W-1` bits of the raw `rs1` / `rs2` /
  `rd` fields of the word entering decode's rank address one read of
  `pending_q`, at least a cycle before the push (more when decode holds the
  entry).

## Schedule

- Cycle c, the word enters decode's rank: the pre-read captures, per field,
  both register-file halves of `pending(c) & ~clr(c)` into `pre_*_h_q`.
  Index [k] is register `{k, field[DEST_W-2:0]}`; decode applies the top
  field bit the next cycle.
- Decode carries the bits through its staging slots and pushes them with the
  entry (`decode_unit`).
- Cycle t, a slot holds an entry: its bits move by hold, shift or push at the
  t → t+1 edge (below), every cycle, whether or not the slot's entry moves.

## Invariants

1. **Packed.** A warp's valid bits are contiguous from slot 0 (000, 100, 110,
   111 at depth 3): a shift drops slot 0, a write targets the first free slot,
   a flush clears all. So `hd0` is slot 0, `hd1` is slot 1, and
   `occ_q[w][k-1]` means "at least k entries". Checked against a reference
   FIFO model in `rtl/tb/instr_buffer/tb_instr_buffer.cpp`.
2. **The head pair advances by one place on a pop.** What stood at `hd1` when
   `hd_pop` pulsed (with no same-cycle flush of that warp) stands at `hd0`
   next cycle. Checked on every cycle by `issue_tb::check_advance`
   (`rtl/tb/issue_common/issue_tb_common.h`, the assertion the issue-side TBs
   place on their own face drivers), applied to this unit in
   `tb_instr_buffer.cpp`.
3. **No entry is overwritten.** Flush beats push and pop for its warp; a pop
   and a push compose (pop first), so a warp at DEPTH-1 that pops and pushes
   stays at DEPTH-1; a push to a full warp with no same-cycle pop is dropped.
   Decode's backpressure keeps the last case out of the machine. The flush and
   pop-plus-push cases are checked by `tb_instr_buffer.cpp`'s flush and
   compose arms; the dropped push is unchecked (the TB never presents it).
4. **Pending-bit contract.** During cycle t, a valid slot's
   `pend_q[w][k][f]` is `(pending(t-1) & ~clr(t-1))` at register `entry.f`:
   the scoreboard's word committed at t-1 with the clear of the t-1 → t edge
   applied and the set of that edge left out. The issue stage ORs in
   `set_prev` itself, reproducing the scoreboard's clear-then-set order (set
   wins). Checked on the valid head slots (`hd0`, `hd1`) against an
   independent scoreboard model in `rtl/tb/instr_buffer/tb_instr_buffer.cpp`,
   which also checks the pre-read capture; deeper slots are seen only once
   shifted into the face.
5. **An entry and its pending bits never separate.** Both take the same
   three-way select. Covered by invariant 4's check, which compares the head
   slots' bits against their own entries' fields every cycle.

### Why the pending-bit contract holds

The pending word moves through one set port and one clear port per cycle. A
slot's contents move by hold, shift from k+1, or push; for a slot satisfying
the contract at t:

- **Hold.** `pending(t) & ~clr(t) = ((pending(t-1) & ~clr(t-1)) | set(t-1)) &
  ~clr(t) = (pend_q(t) | set_prev(t)) & ~clr(t)`, which is `pend_upd`.
- **Shift.** Slot k takes slot k+1's entry, so it takes `pend_upd` evaluated
  against slot k+1's own fields.
- **Push.** The bits are read. `pending_q` presented during c is `pending(c)`,
  which already contains `set(c-1)`, so the read applies the clear and must not
  apply `set_prev`: that would count the set twice.

A flush leaves the bits as it leaves the entry data: validity gates every read
of the face, and a slot re-entering the valid set is either pushed (read) or
shifted into from a valid slot (carried). Register 0 of every pending word is
zero and both ports discard a register-0 name, so a field naming x0 stays
zero.

The bits carry no clock enable, unlike `entry_q`: the scoreboard commits
ungated (§8), so a slot's bits move on cycles its entry does not, through a
freeze and for every warp at once.

## Why this shape

- **Shift-style storage.** Slot 0 is always the head, so the head face is a
  wire off flops and the only selection network is on the write side. A
  pointer FIFO would put a DEPTH-to-1, entry-wide read mux in front of the
  scheduler's eligibility cone. The cost is that every entry flop of a warp is
  rewritten on that warp's pop, behind one three-way select (write, shift,
  hold).
- **Both free-slot answers precomputed.** `wr_oh_hold` and `wr_oh_pop` are
  formed from the committed valids and `hd_pop` selects between them, rather
  than scanning a shifted image with the pop in series ahead of the scan.
- **Pending bits stored with the entry.** The issue stage's RAW/WAW read is a
  bare read of the head face instead of three indexed reads of the pending
  plane.
- **The plane is read once, at the pre-read.** A push-time read would have
  both selects late: the warp select behind decode's push mux and the register
  select behind decode's field decode, ending at every pending flop of the
  warp. At the pre-read the warp select and clear mask come from flops; only
  the register select is launched by the image's read register, and it is held
  to a 16:1 per register-file half by deferring the top field bit to decode.
