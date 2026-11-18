# decode_unit

`rtl/core/decode_unit.sv`: the §4.2 decode stage. The decode map is split
across two cycles by the `dq` rank; a pending slot holds an entry the
instruction buffer refused, and its valid bit is the fetch stall. Composed
with `instr_buffer` in `rtl/core/decode_cluster.sv`. Sim mirror:
`DecodeStage` (`sim/include/gpu_sim/timing/decode_stage.h`), reference map
`Decoder::decode` (`sim/src/decoder.cpp`).

## Contract

- **Fetch register in** (REGISTERED forward, §4.2). `fd_valid_q`, `fd_oh_q`,
  `fd_warp_q`, `fd_pc_q` are `fetch_unit`'s output flops; `fd_instr_q` is
  `instr_mem`'s read register. `fd_live` (COMBINATIONAL) is the producer's
  doom mask, so a doomed word never enters this unit. The producer owes two
  things: it holds the word while `busy_q` stands, and `fd_oh_q` is the
  one-hot of `fd_warp_q`.
- **`fd_take` out** (COMBINATIONAL): `fd_valid_q && fd_live && !busy_q`. It
  loads the rank and enables `instr_buffer`'s §8 pre-read rank on the same
  word.
- **§8 pre-read in** (REGISTERED forward, from `instr_buffer`):
  `pre_{rs1,rs2,rd}_h_q[k]` is the pending bit of register
  `{k, field[3:0]}` for each raw register field, valid while
  `dq_valid_q && dq_fresh_q`.
- **§8 maintenance in** (REGISTERED forward): the scoreboard clear port
  (`cmt_*`) and the issue set face delayed one cycle (`set_prev_*`), the
  same two ports `instr_buffer` maintains its own slots from.
- **Push face out** (COMBINATIONAL): `push_oh`, `push_entry`,
  `push_pend_bits` are `instr_buffer`'s write port. The buffer's flops are
  this stage's output register.
- **Exports out** (REGISTERED backward, bare flops): `busy_q` is
  `pend_valid_q`; `dq_oh_q` / `pend_oh_q` are the warp each staging slot
  holds, all-zero when the slot is empty, counted by the §4.2 fetch scan.
- **Backward control in** (REGISTERED): `full_q`, the buffer's committed
  per-warp fullness; `rdr_oh_q`, the §4.2 redirect as a one-hot-or-zero
  that stands for one cycle and drops the named warp's staged entries in
  that cycle. The same vector flushes that warp's buffer in `instr_buffer`.

## Schedule

- **Cycle N** (word on the fetch register): the decode key (opcode
  one-hots, funct3 predicates, funct7 class compares, reserved-field zero
  tests) and the 32 legality-qualified form terms `t_d` (indexed by the
  `term_e` enum), off `fd_instr_q` alone. In the same cycle `instr_buffer`
  reads the §8 plane for the word's three raw register fields.
- **N's edge**: the rank `dq` captures the terms (`t_q`), `dq_word_q`
  (instruction bits 31:7 in their own numbering; the terms consume the
  opcode), the PC, the warp as binary and one-hot, and `dq_fresh_q <= fd_take`.
- **Cycle N+1**: every field as a masked OR over the registered terms,
  `legal` / `dec_invalid`, the §8 update, and the push mux.
- **N+1's edge**: the entry is in `instr_buffer`; the scheduler sees it from
  N+2 (§4.2: two registered edges).

The `dq` state table, per cycle:

| busy_q | dq_valid_q | doomed | full | this cycle | dq_valid_d |
|---|---|---|---|---|---|
| 0 | 0 | - | - | empty | fd_take |
| 0 | 1 | 0 | 0 | pushes | fd_take |
| 0 | 1 | 0 | 1 | refused, moves to `pend` | fd_take |
| 0 | 1 | 1 | - | dropped | fd_take |
| 1 | x | - | - | held unless doomed (`pend` pushes, holds or drops) | dq_live |

## Invariants

1. **No loss, no duplication.** `dq` drains (push, move to `pend`, or drop)
   in every cycle `busy_q` is clear, which is exactly the set of cycles it
   can load; while `busy_q` stands the rank neither loads, pushes nor moves
   to `pend`, and only the redirect drop (invariant 2) empties it.
   Producer and consumer read the same flop, so they cannot disagree about
   which word was taken. `pend` loads only on a refusal with
   `!pend_valid_q`. Checked by `rtl/tb/decode_unit/tb_decode_unit.cpp`
   (the backpressure arms and the stalled-stream and stalled-cycle arms).
2. **Redirect in the cycle it stands.** Under `busy_q` the hold term is
   `dq_live`, not `dq_valid_q`, so a held entry of the named warp is dropped
   then rather than pushing after the one-cycle vector falls. The
   `tb_decode_unit.cpp` redirect arms drop a pending entry and an un-held
   rank entry; a held rank entry is covered only by the `check_inflight`
   mirror, and whether any arm reaches that state is unchecked.
3. **Zero-encoded exports.** `|dq_oh_q == dq_valid_q`, `|pend_oh_q ==
   busy_q`, and each vector is one-hot while non-zero. Checked by
   `tb_decode_unit.cpp`'s `check_inflight`, run on every cycle of every arm.
4. **`push_oh` is one-hot-or-zero.** Its pending arm needs `pend_valid_q`
   set and its rank arm needs it clear, and each staging one-hot is one-hot.
   Unchecked (holds by construction from invariant 3).
5. **Illegal words assert no term.** Every form term is legality-qualified
   (§4.8.3), so an illegal word reads x0 sources, a zero immediate and
   cleared class flags; besides `is_invalid`, only the set bits of
   `UNIT_SYSTEM` in `unit` and of `SYS_OP_INVALID` in `op` take
   `dec_invalid` as a term. Checked by
   `rtl/tb/decode_equiv/tb_decode_equiv.cpp` (against `Decoder::decode`)
   and the directed decode-map arms of `tb_decode_unit.cpp`.
6. **Source zeroing (§7, §8).** `ib_entry_t` has no source count and the
   scoreboard reads `rs1` / `rs2` unconditionally, excluding only x0, so a
   form that does not read a source must present x0 there or it would wait
   forever on a register no instruction writes. `use_rs1` / `use_rs2` are
   opt-in. Checked by `tb_decode_unit.cpp` (source-zeroing arm).
7. **§8 bits at push.** `push_pend_bits` at push cycle p equals
   `pending(p) & ~clr(p)` at the entry's decoded fields. Checked by
   `tb_decode_unit.cpp` (§8 pending-bit arms).

## Why this shape

**The rank split.** `fd_instr_q` is a block-RAM read register, so the
paths it launches have the stage's tightest budget. The rank therefore
captures the form terms, which are about two lookup levels off the word,
and nothing deeper: `legal` is a 32-input OR and every field is a masked OR
on top of the terms. Cycle 2 is four levels from `dq_*` to the buffer's
entry flop: two for the masked OR, one for the push mux, one for the
buffer's write select. The split is timing-driven; removing it changes the
schedule. The lookup-level counts in this note are unchecked.

**The `dec_invalid` fold.** `dec_invalid` is `!legal`, two levels after the
rank, one level later than a masked field. The four entry bits that take it
as a term would land five levels from the rank, so their last OR moves into
the push mux, which stays one lookup:
`push_bit = pend_valid_q ? pend_bit : (partial_or | (dec_invalid & K))`.
`is_invalid` itself is `dec_invalid` and needs no fold. `dec_entry` keeps
the unfolded form because its consumer is the pending slot's flop input.

**`legal_part`.** The 32-term disjunction is written as six kept partials in
source order (sizes 6, 5, 5, 5, 5, 6) so that no partial is the same
function as an immediate select the synthesizer could reuse and deepen.
Membership carries no meaning.

**The push one-hot.**
`push_oh[w] = (pend_oh_q[w] | (dq_oh_q[w] & ~busy_q)) & ~full_q[w] & ~rdr_oh_q[w]`
is one lookup of registered inputs. Because a staging one-hot is set only
for its own warp, `full_q[w]` under it is that slot's fullness and
`rdr_oh_q[w]` its doom bit, so the product is the scalar accept restricted
to w. The buffer's write select becomes `push_oh[w] & wr_oh[w][i]` with no
warp decode. There is no `push_valid` or `push_warp`; the §8 warp compares
use each slot's own `dq_warp_q` / `pend_warp_q`. The scalar AND-OR forms
(`dq_doom`, `pend_full`, and so on) remain only in the slot bookkeeping
(`dq_valid_d`, `pend_valid_d`, `pend_load`), off the push path.

**Exports are the registers.** The zero for an empty slot is written at the
D input by the same lookup that chooses load or hold:

    dq_oh_q[w]   <= fd_take   ? fd_oh_q[w] : (busy_q & dq_oh_q[w] & ~rdr_oh_q[w])
    pend_oh_q[w] <= pend_load ? dq_oh_q[w] : (pend_oh_q[w] & ~rdr_oh_q[w] & full_q[w])

so the fetch scan reads a bit per warp with no valid companion. The hold
arms equal `dq_live` (under `busy_q`) and `pend_live & pend_full`; on
`pend_load`, `pend_oh_q` is already zero. The unit uses the one-hot for
every per-warp answer and the binary index only for the §8 compares; a
producer that broke the `fd_oh_q` / `fd_warp_q` pairing would under-count
this rank in its own scan.

**The §8 pre-read moves a cycle early.** A push-time read of the plane would
put a `NUM_WARPS * NUM_REGS`:1 mux, the clear compare and the buffer's write
select behind the entry's own register fields, which are themselves masked
ORs off `dq`. So `instr_buffer` reads the plane in the cycle the word stands
on the fetch register, one `NUM_REGS/2`:1 register select per register-file
half per raw field with the top field bit deferred to decode, and returns
`(pending(c) & ~clr(c))`. Cycle 2 then applies the §4.5 field rules to the read rather than the address: `rs1`
reads x0 unless `use_rs1`, and TMMA's rs2 slot takes the rd read (§4.4).
Register 0 of every pending word is a constant zero and both scoreboard faces
discard a register-0 name (§7), so a masked read and a register-0 name
agree.

**Maintenance through the staging slots.** Write `V(t) = pending(t) &
~clr(t)` at a given warp and register. A slot holding an entry during cycle
t carries `V(t-1)`, as the buffer's slots do (`instr_buffer`). §8's
clear-then-set order gives `pending(t) = V(t-1) | set(t-1)`, and `set(t-1)`
is what `set_prev_*_q` presents during t, so

    upd(t) = (V(t-1) | set_match(t)) & ~clr_match(t) = V(t)

is both the value a slot takes for t+1 and the value it pushes at t. The
three cases all land on `V(p)` at the push cycle p:

- pushed in its first `dq` cycle t: the pre-read gives `V(t-1)` (it applies
  `clr` itself at the plane word) and `upd(t)` gives `V(t)`;
- held under `busy_q`: `dq_pb_q` takes `upd` at every held edge, so it
  carries `V(t-1)` on every cycle t it is read;
- refused into `pend` at t and pushed at p > t: `pend` loads `upd(t) =
  V(t)`, which its first cycle t+1 owes, and takes `upd` at every held edge
  after that.

`dq_fresh_q` picks the pre-read on the rank's first cycle and `dq_pb_q` on
later ones. `pend` stores its bits and register ids in decoded form (x0
included), so its maintenance is plain compares; `dq` keeps raw fields
because its form is not known when it loads.

**A flat map.** Each field is a masked OR over legality-qualified terms,
with no mux chain and no post-decode override, so legality is answered once,
in parallel with the fields, and a form added or restricted changes in one
place. The seven immediate forms (the five RV32 forms, the zero-extended
imm12 and the shamt) share instruction bits densely enough
that no immediate output bit has more than three distinct sources.
