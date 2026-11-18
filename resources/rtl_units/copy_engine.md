# copy_engine

`rtl/core/copy_engine.sv`, the spec §4.6.2 COPY unit. Sim mirror: `CopyEngine`
(`sim/src/timing/copy_engine.cpp`); boundaries are `timing_discipline.md` rows 7, 16, 24, 25 and 26.

## Contract

- **Freeze in** (`stall`, REGISTERED backward, §4.7). High on the frozen cycle
  itself. Gates every staged action at the top of the unit: FIFO push, response
  pop, line-read staging, grant, line-buffer read and presentation (and so the
  completion event the presentation carries). Fill-beat capture is exempt.
- **Descriptor in** (`acc_*`, REGISTERED forward from `copy_dispatch`, no added
  cycle), assembled there from the dispatch operands and the per-warp shape file:
  §2.7.1's dispatch-point snapshot, observationally the sim's issue-point one.
- **Occupancy out** (`fifo_full_q` / `fifo_size_q` / `fifo_pushes_q`).
  `fifo_pushes_q` is a wrapping committed push count; the scheduler's §4.3 gate
  reads only its changes (each one a take), so the wrap is harmless.
- **Transport client** (§5.3.4). The unit owns its id range `[NUM_MSHRS,
  NUM_MSHRS + COPY_MAX_INFLIGHT)`: it emits request ids into it and screens
  responses and beats by `id >= NUM_MSHRS` (no higher id is issued), so the id it
  exports is the full transport id and the cluster mux needs no id-space knowledge.
  - `mem_rd_req_*_q`: a one-cycle presentation per line read; acceptance is unconditional.
  - `mem_rd_slot_staged` (COMBINATIONAL backward): the cache's same-cycle
    staging decision for the shared read slot. The engine stages only while it
    is low, so the cache always wins and an idle engine perturbs nothing. This
    is the information the sim's `next_read_request_staged()` peek carries.
  - `mem_resp_valid_q` / `mem_resp_id_q` (show-ahead) and `mem_resp_pop` (COMBINATIONAL):
    the cache leaves copy-range heads un-popped and this unit pops exactly those.
  - `fill_beat_*_q`: one presentation per beat, guaranteed accept, no backward
    wire. The unit captures beats in its id range.
- **Scratchpad write edge** (§5.7, `smem_unit` at `ENG_WRITE_CLIENT = 1`).
  `eng_cl_rec` leaves combinationally off the formatter's flops in source-slot
  order and is captured by the network's input rank. `eng_cl_mode` and
  `eng_cl_value` are zero (identity); the formatter places each word in the slot
  equal to its destination bank. `eng_cl_en` is driven only under the committed
  grant; `smem_unit` does not re-gate it.
- **Grant** (`eng_owned_q` REGISTERED, `eng_acquire` COMBINATIONAL backward). This
  unit, as requester, owns the grant register; the acquire wire closes the same-cycle
  tie in the engine's favour. Acquire waits for `!eng_wr_port_busy_q`, so a draining
  `SHST` is never truncated, and, under `SINGLE_PORT`, for `!strm_owned_q`.
- **Completion out** (`comp_valid_q` / `comp_warp_q`). One pulse per descriptor,
  at most one per cycle, in FIFO arrival order (§4.6.2's RTL obligation). The
  delivery register is not gated by `stall`: its consumer, the scoreboard,
  commits un-gated (§4.6.2 Completion, §8).
- **Drain out** (`busy_q`, §6.5): a queued descriptor, a started row or a
  resident line, over committed state only.
- **Input contracts, unguarded.** Descriptors are legal by §2.7.2 (rejected at
  issue by `PANIC_COPY_DESC`): `R >= 1`, `L >= 4`, `L`, `S`, `G`, `D`
  word-aligned, TILE `D` 256-byte aligned and `L` a multiple of 16, and a row
  spans at most `COPY_MAX_INFLIGHT` lines. The worst word-aligned in-line offset
  is `LINE_BYTES - 4`, so the bound is
  `L <= COPY_MAX_INFLIGHT * LINE_BYTES - (LINE_BYTES - 4)`, 1924 bytes at the
  shipped geometry. No push while `fifo_full_q` (the §4.3 gate). The
  architecturally zero low bits and the line-count bits above `LN_W` are sunk.

## Schedule

Per cycle, in the sim's evaluate order: (a) at most one copy-range response pop,
decrementing its row's outstanding count; (b) the grant and at most one
bank-row group presented per port-owned cycle; (c) at most one line read staged,
on a cycle the cache leaves the slot free and a line buffer is free.

A row's write cadence (§4.6.2 Write cadence), with P the pop that completes it:

| Cycle | Event |
|---|---|
| P | metadata popped; the last beat is captured on this cycle at the latest |
| P+1 | `row_ready_q` stands; `fmt_load`; first entry read; `eng_acquire` |
| P+2 | second priming read, if the row has a second entry; `hold_q` takes the first entry; `eng_owned_q` |
| P+3 | first group presented |

Groups then present one per port-owned cycle. After a row's last group at Q,
the next ready row loads at Q+1 and presents at Q+3: a two-cycle bubble, during
which the grant is held because `row_ready_q` still stands.

Presented records reach the bank ports `smem_unit`'s `WNET_LAT` cycles later.
`comp_valid_q` and `busy_q` follow the presentation, as the sim's commit does.
This is the §4.6.2 commit point: the write network neither drops nor reorders a
presented group, so the `WNET_LAT` cycles are transport, as a posted write is
done when it is handed over.

## Invariants

1. **Fill-beat capture ignores `stall`.** A beat has no backward wire, so a
   frozen cycle that refused it would lose data. Capture is safe because its
   address and lane enables depend only on the beat's id and index, and the slot
   it writes is not one the formatter is reading. Checked by `tb_copy_engine`
   "a frozen cycle is not a cycle".
2. **No cross-port read-during-write.** A slot is read only after its whole row
   has landed and is freed only when that row's last group is presented; the
   formatter's reads are clamped to the front row's own half-lines
   (`fmt_halves_q`). Unchecked directly; every multi-row scenario exercises it.
3. **The first buffer read follows the last beat's write.** The transport
   presents the metadata head and a read's last beat on the same cycle, so a
   read issued at the pop could name the entry that beat writes (a one-line row
   starting in the line's upper half) and return pre-write data. The formatter
   loads off `row_ready_q`, one cycle after the pop. This rests on the transport
   never pushing metadata before the read's last beat. Checked by "a single-line
   row in a line's upper half reads its buffer after the last beat".
4. **The line-buffer read is frozen with `hold_q`.** `ram_ren` carries `!stall`,
   and `prim_ram_sdp` at `OUTPUT_REG = 0` updates `rdata_q` only on an accepted
   read, so the datum holds across a freeze for the capture after it. At
   `OUTPUT_REG = 1` the second rank advances un-gated and the lookahead would hold
   the wrong half-line. `g_line_buffer_output_reg_guard` checks `OUTPUT_REG = 0`;
   "a frozen cycle is not a cycle" exercises the `ram_ren` gating.
5. **Completions are in arrival order.** They come only off the FIFO head.
   Checked by "completions retire in FIFO arrival order across warps".
6. **An out-of-scratchpad record is dropped and all-zero.** The row field is
   `BANK_ROW_W` bits and would alias into a live row (§5.7 clamp-tolerant
   drop); all-zero keeps the two `--x-assign` modes equal. Checked by "an
   out-of-range destination word is dropped".
7. **The id space fits the transport id field.** Checked by `g_id_space_guard`;
   with `g_slot_guard` it also makes `MEM_ID_W > SLOT_W`.
8. **`iw_first_q` is `iw_row_q == 0`; `iw_more_q` is `iw_row_q < hd_r` while
   `iw_row_q != 0`** (a retire zeroes the count, not `iw_more_q`). `hd_r` is fixed
   while `iw_row_q != 0` (the head pops only at `desc_done`, which zeroes the
   count) and `iw_row_q <= hd_r`; each row start writes `iw_more_q` as "the new
   count is not `hd_r`". At `iw_row_q == 0` the predicate is `hd_r != 0`, true by
   `R >= 1`, so `iw_first_q` shorts it; an illegal `R == 0` is undefined. Unchecked.
9. **The descriptor snapshot is never stale at `fmt_load`.** `fr_load` needs
   `iw_row_q == 0`, which holds only after reset or `desc_done`, which also clears
   `fmt_active_q`. At `desc_done` the window holds only the retiring row, so
   `row_ready_q` is false the cycle after and stays false until a row of the
   next descriptor has been issued and has landed. Unchecked.
10. **`row_ready_q` equals the committed-state predicate.** It is the predicate
    on `rw_*_d`, the state that becomes current at the next edge; both hold
    under `stall` and both are false at reset. Unchecked.
11. **The front entry's next zero test is exact.** A push implies an increment
    and excludes a decrement; a decrement implies a non-zero entry. So an
    incremented entry is non-zero next cycle, and any other entry is zero next
    cycle exactly when it is at 1 with a decrement landing or at 0 without one
    (`rw_z0_q`, `rw_z1_q`). Unchecked.
12. **A group's destination banks are distinct** (§4.6.2 Scratchpad writes), so
    rank 2's AND-OR placement never merges two words. Unchecked.
13. **`slot_row_q` needs no reset.** It is read only under `resp_fire`, and
    every response in the engine's range answers a request whose issue wrote the
    entry. Reset is whole-SM (§6.6), so no response outlives a reset. Exercised
    by `tb_copy_mem_smem_cluster` "reset mid-traffic returns every face to idle".

## Why this shape

**Line-buffer file.** `COPY_MAX_INFLIGHT` lines held as `BANKS` lanes of
`prim_ram_sdp`, one per word position. An entry is a half line, addressed
`{slot, half}`; line word w lives at lane `w mod BANKS` of half `w / BANKS`. A
beat carries `BANKS/2` words, so beat b writes half `b[1]`, the lower lanes on an
even beat and the upper lanes on an odd one. One entry read yields a whole
bank-row group, which sustains one group per port-owned cycle. Slots are a ring:
lines issue and retire in (row, line) order, so a row's k-th line is at
`slot_free_q + k` when it is the front row.

**Source extraction.** Group g covers the row's source words `[16g, 16g + 16)`.
The row starts `rot` words into an entry (the low four bits of its source word
address), so a group straddles two entries when `rot != 0`. Entries are read one
per cycle with the previous one held in `hold_q`, and word k of the group is
`rot + k` words into `{read bus, hold_q}`. `rot` is per row.

**Write form.** The network is driven at identity, so the formatter does all
permutation by placement. Natural source order is not in the network's
XOR/force family for most groups.

**Two-rank field pipeline.** A record's destination bank, row and valid depend
only on the descriptor and the (row, group) index, never on line data, so they
are computed two cycles ahead. Rank 1 (`st_*`) holds each word's row and a
valid-ANDed one-hot destination bank; rank 2 (`pl_*`) is that one-hot
transposed, so placement is a one-hot select, not a search. The source rotate
and the placement compose into one index (`pl_src_q`), so the presentation cone
is one word select per position plus the valid gate. The pipeline accepts one
group per cycle.

**The load cycle.** A row's first group must enter rank 1 on the load cycle,
before the formatter's registers hold it, so rank 1's source is the front-row
walker (`fr_*`) on the load cycle and the formatter's registers after. Hence
`fmt_pipe = fmt_load || fmt_adv`, while `hold_q` follows `fmt_adv` alone.

**Registered steering.** The predicates the formatter steers on are read from
flops: `row_ready_q` is evaluated on the window's next state; each source arm
carries its own out-of-scratchpad verdicts (`fr_hi_*_q`, `fmt_hi_*_q`); the
descriptor's mode and row length are snapshotted into `fr_tile_q` /
`fr_words_q` at `fr_load`, so no formatter path reads the command FIFO's head
(line-read staging does). Counter thresholds the readiness recurrence needs are
carried as flags beside their counters (`iw_first_q`, `iw_more_q`, `iw_un_z*_q`,
`rw_z*_q`, `rw_cnt_ge*_q`), updated on the same event. `line_issue` is the last
select in each next-state expression because it arrives late.

**Narrow destination arithmetic.** A destination word address matters only
through bank (4 bits), row (9) and an out-of-range verdict. The base is split
once per group into a `LO_W`-bit low field, a `UP_W`-bit upper field and the two
high-field tests; each record adds an elaboration constant below `2^LO_W`. A
record is out of range when the bits above the scratchpad are non-zero; with a
carry out of the upper field that is "the high field was not all ones", which
keeps the full-width result at the wrap of the 30-bit word address. The §2.2
swizzle XORs word-address bits [4:2] with [8:6], both inside the low field.
TILE word k sits at `((k >> 2) << 6) + (k & 3)`; the band stride `L * 4` words is
a shift, so the unit has no multiplier.

**`LOAD_REPL`.** `fmt_load` steers every per-record input of rank 1; the
records are split into `LOAD_REPL` bands, each with its own kept copy of the
select and of the per-group values it steers. Band 0 also serves the
non-per-record consumers, so `LOAD_REPL = 1` is one cone. The split is
timing-driven; changing it needs a fit.
