# lsu_addr_fifo

The §5.1 load/store decoupling FIFO (`rtl/core/lsu_addr_fifo.sv`): a `fifo_ram`
of `ENTRIES * BEATS` beat records beside a `fifo_reg` of `ENTRIES` meta records,
with an entry-grain occupancy count in front of both.

## Contract

- **Push face** (from `lsu_agen`'s `g_` face): REGISTERED forward,
  guaranteed-accept, no backward wire. `lsu_agen` reads `entry_free_q` only
  before it starts a walk (each cycle it waits), and the walk then pushes
  without stalling.
- **Occupancy out**, all REGISTERED:
  - `entry_free_q`: at least one whole entry slot is free.
  - `entry_count_q`: outstanding entries, the §5.1 FIFO occupancy.
  - `meta_pushes_q`: the meta queue's committed push count, one per entry. It
    is the same grain as `LdStUnit::current_fifo_total_pushes()`.
- **The §4.3 pairing.** The issue gate forms
  `(issued - meta_pushes_q) + entry_count_q`. The subtraction is modular,
  because `meta_pushes_q` wraps; the counter is one bit wider than
  `entry_count_q`. The two terms count an entry at different events:
  `entry_count_q` at its first beat push, `meta_pushes_q` one walk later at its
  meta push. So an entry that is mid-walk is counted twice. That over-count is
  at most one entry, because the producer is serial and only one walk is open
  at a time. It never under-counts, so the gate never admits an entry the queue
  has no room for.
- **Heads**: show-ahead, REGISTERED forward. `bh_pop` and `mh_pop` are
  COMBINATIONAL backward from `lsu_coalescer`, and each is illegal while its
  own head is invalid.
- **Input contracts**, unguarded:
  - Beats arrive in groups of `BEATS`, and each group's last beat push shares
    its cycle with the entry's meta push. A group split by a meta, or a meta
    with no beats, desynchronizes the entry accounting.
  - The consumer pops `BEATS` beats per meta pop and never pops the meta
    before the last of them. A meta popped ahead of its beats would release
    beat-queue rows that are still resident, and the depth bound below rests on
    that ordering. `lsu_coalescer` raises `mh_pop` on its last unload beat,
    which is the earliest a conforming consumer may.

## Schedule

A is `lsu_agen`'s accepting cycle and `BEATS = LANES / BEAT_LANES`.

| Cycle | Event |
|---|---|
| A+2 | first beat push; `entry_start`, so `entry_count_d` rises |
| A+3 | `entry_count_q` / `entry_free_q` count the entry |
| A+2+k | beat k pushed |
| A+BEATS | earliest accept of a back-to-back successor (`lsu_agen`'s drain cycle) |
| A+BEATS+1 | last beat push and meta push, same cycle |
| A+BEATS+2 | meta head visible if no older meta is queued; all `BEATS` beats already resident |

A meta pop on cycle P lowers `entry_count_d` on P, unless an entry also
starts on P. `entry_free_q` reflects the freed slot from P+1.

## Invariants

1. **A valid meta head implies that its entry's `BEATS` beats are resident,
   ahead of any later entry's beats.** The meta pushes on the cycle of its
   entry's final beat. Both queues count a push from the next cycle, show a
   push to an empty queue at the head the next cycle, and show the next entry
   the cycle after a pop at occupancy >= 2. Both are strictly FIFO, and the
   producer is serial. So once `mh_valid_q` is set, the consumer may pop
   `BEATS` beats unconditionally, and no partial entry is ever visible.
   Checked by `tb_lsu_addr_fifo` ("a visible meta head implies its BEATS beats
   are queued", "the meta head is not visible before its entry's last beat").
2. **An entry is counted from its first beat push, not its meta push.**
   `lsu_agen` accepts a successor on its predecessor's drain cycle, which is
   before the predecessor's meta push. A count keyed on the meta would leave
   that entry out of `entry_free_q` for a whole walk and admit one entry too
   many. `in_entry_q` marks the first beat of an entry without a beat counter,
   so the accounting makes no assumption about `BEATS` and re-synchronizes on
   every meta.
   Checked by `tb_lsu_addr_fifo` ("the count rises on an entry's FIRST beat,
   not its meta"). The composed `lsu_agen + lsu_addr_fifo` case presents each
   successor only after its predecessor's meta push, so the drain-cycle
   accept this invariant exists for is unchecked.
   The predecessor is counted from A+3, and the successor's gate is read no
   earlier than A+BEATS, so the successor sees the count when `BEATS >= 3`.
   `lsu_agen` guards only `BEATS >= 2`. The `BEATS == 2` case is unchecked.
3. **Resident beat rows never exceed `ENTRIES * BEATS`.** A counted entry (its
   meta not yet popped) holds at most `BEATS` rows, and an uncounted entry
   holds none, given the pop-ordering contract. So `fifo_ram` is never pushed
   while full (it is full whenever `ENTRIES` entries are wholly resident, as is
   the meta queue), and neither sub-queue's `full_q` or `size_q` is read.
   Covered only end to end: the composed `lsu_agen + lsu_addr_fifo` case
   checks `entry_count_q <= ENTRIES` and that every beat arrives intact;
   nothing checks the beat queue's occupancy directly.

## Why this shape

- **The payload is stored the way the producer generates it.** Each cycle
  writes one beat record: `BEAT_LANES` addresses and their store words. The
  FIFO's write port is therefore exactly as wide as `lsu_agen`'s adder bank,
  with no serializer between them, and a whole entry (2,048 bits at the
  defaults) never exists at full width on either side. The cost falls on the
  consumer, which unloads an entry over `BEATS` cycles instead of reading it in
  one.
- **The meta record travels last, on its own queue.** If the meta rode in beat
  0, the implication in invariant 1 would run backwards: the consumer would see
  a header for beats that have not been generated yet.
- **The meta sideband is flops** (`fifo_reg`), because `ENTRIES x META_W` is
  small.
