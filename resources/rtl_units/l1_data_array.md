# l1_data_array

`rtl/core/l1_data_array.sv`: the L1 data cache's storage and its one shared,
beat-serialized lane<->line port (spec §5.2, §5.2.1 *Write port*, §5.3
*Read hit*, §5.3.1 *Port model*, §5.3.2, §5.4).

## Contract

- **Command** (`cmd_*`, REGISTERED in from the cache controller). One command
  port; a command is granted only while the select stage is idle or on its
  last cycle, so operations overlap only past the regrant (Schedule).
  §5.3.1's FILL > secondary drain > HIT priority is the controller's; this
  unit only says, through the COMBINATIONAL `cmd_stall`, whether the
  presented command can start.
  `cmd_stall` depends on `cmd_op_q` and `cmd_row_q`, so the controller must
  not derive either from it.
- **Three operations.** GATHER (line -> lane): each active lane names any
  byte of the resident line and receives a sized, sign/zero-extended word.
  SCATTER (lane -> line): the beat's served lanes are merged into
  {data, byte enable} and written straight into the array; there is no
  read-modify-write and no line register. Under `cmd_compose_only_q` (the
  §5.3 write-around store miss) the merge runs and taps but the array write
  is suppressed, since the line is not resident and must not be installed.
  FILL: a fetched line installs a quarter per beat from the fill skid's head;
  nothing is extracted, and the waiting lanes are served afterwards by an
  ordinary GATHER of the installed row (the §5.3.1 drain replay).
- **Payload.** `cmd_payload_beat_q` carries a SCATTER's phase-p store words
  during cycle G+p. The producer owns that schedule; nothing handshakes.
- **Fill.** A FILL is presented only when the skid head is beat 0 of a line
  whose beats are all staged (§5.3.4's receipt). `fill_beat_taken`
  (COMBINATIONAL) pops one beat per install cycle, exactly BEATS pops per
  fill; nothing here re-checks the head's id or beat index.
- **Completion** (`out_*`, REGISTERED). One pulse per operation, data-free.
- **Writeback beat face** (`wbb_*`, REGISTERED, guaranteed-accept). One record
  per GATHER beat: the beat's lane words, its serve mask, its phase one-hot
  (a serve mask alone cannot place lanes in the warp row), the tag on every
  beat (intermediate beats write before the completion pulse), and an
  in-band last-beat marker. The consumer, `lsu_gather_file`, writes each beat
  under its serve mask; an empty phase's beat arrives with every serve clear,
  which is a defined no-op write there.
- **Compose tap** (`tap_*`, REGISTERED, to `lsu_l1`). One record per SCATTER
  beat, both variants, carrying exactly what the write port takes. A FILL
  taps nothing: its bytes came from memory. `lsu_l1` assembles the run into
  the §5.3.2 write-buffer record by a byte-enable-qualified merge in beat
  order, so it needs no per-beat tag, no beat count and no collision rule of
  its own.

## Schedule

G is the grant cycle; N is the operation's beat count, `N = SUM_p max(1,
quarters phase p touches)`, in [4, 16] at the banked shape, BEATS for every
operation at `BANKED = 0`, and always BEATS for a FILL.

| Stage | Cycles | Work |
|---|---|---|
| Array read | G | a GATHER's `rd_en`; the line stands on `rd_line_q` from G+2 and holds until the next accepted read |
| Payload burst | G .. G+BEATS-1 | row p written at the edge ending G+p |
| Select | G+1 .. G+N | live phase's lanes through a BEATS:1 mux and the payload LUTRAM read, into the beat-group rank (`bg_*`) |
| FABRIC-A | G+2 .. G+N+1 | quarter select, word decode, AND-OR extraction; store byte placement and enables; into the mid-rank (`md_*`) and compose rank (`cp_*`) |
| FABRIC-B / compose | G+3 .. G+N+2 | gather rotate and extend; store per-byte merge; every array write |
| Publish | G+4 .. G+N+3 | `wbb_*` and `tap_*` beats; `out_valid_q` at G+N+3 with the last of them |

The completion trail is the sim's `L1_ARRAY_RESULT_TRAIL_CYCLES` (3) for all
three operations; a writer's final write lands a cycle before its pulse. The
earliest regrant is G+N, the retiring operation's last select cycle, so a
stream sustains one operation per its own N. A same-row gather behind a
writer is granted at the earliest at writer-G+N+3, the sim's
`L1_ROW_TURNAROUND_TRAIL_CYCLES`; every other handoff keeps the N cadence.

## Invariants

1. **The array is read only on a GATHER's grant cycle and written only from
   the compose stage, one write per cycle.** Both writers (scatter and fill)
   use the compose stage, which carries one operation's beat, and a writer's
   first write lands no earlier than the cycle after the retiring writer's
   last.
   Checked: `rtl/tb/l1_data_array` throughput and tap/fill schedule cases.
2. **No undefined read, and write-before-read order (§5.4).**
   `prim_ram_sdp_be`'s mixed-port read-during-write to one row is undefined;
   different rows are independent. A writer has writes outstanding from its
   grant through its last compose beat while it occupies the select, FABRIC-A
   and compose stages. `cmd_port_conflict` refuses a GATHER whose row equals
   the row held by any of those stages that carries a writer (the select
   stage's term only at BEATS == 1, invariant 3), each stage compared against
   its own row because at the regrant overlap the stages carry different
   operations (three at BEATS == 1). So the only cycle that enables both ports
   pairs a read with a different-row write, and a same-row reader waits until
   the whole writer has been accepted; a read accepted at edge C sees every
   write accepted at an earlier edge. This is what makes the drain replay
   safe: it is a same-row reader behind its own fill. The window is the same
   for both scatter variants, so the port's cadence never depends on a tag
   verdict. Checked: `rtl/tb/l1_data_array` turnaround equality cases.
3. **The select-stage turnaround term is needed only at BEATS == 1**
   (`SEL_TERM_LIVE`). At N >= 2 a grantable cycle with a writer in the select
   stage is that writer's last select cycle, which an earlier select cycle
   preceded, so the same writer is also in FABRIC-A and that stage's term
   covers it. Checked: the `L1_TB_ONE_BEAT` build of the testbench.
4. **The payload LUTRAM never presents a captured read at its write row while
   `wen` is high** (`prim_ram_mlab`'s input contract). Within an operation the
   write on cycle G+r is row r and the live phase is at most r-1, because
   every phase costs at least one beat. At the regrant overlap the successor's
   row-0 write meets the retiring walk's last select, which is always phase
   BEATS-1. With the select stage idle the read address is presented but
   nothing captures it. Bursts never overlap: N >= BEATS. Unchecked
   (structural).
5. **The payload row is always in time.** Row p is readable from G+p+1 and
   phase p is first live no earlier than G+1+p. GATHER and FILL rows are
   written too, with don't-care data that nothing reads. Unchecked
   (structural; a late row would fail the scatter sweeps).
6. **Each stage reads only the rank immediately behind it.** The regrant
   reloads the operand record and walk state at the edge into G+N+1 and the
   beat-group rank at the edge into G+N+2, while the retiring operation's
   last FABRIC-B beat runs at G+N+2. Its controls, row and metadata are
   therefore copied into `bg_*` on every select cycle, and everything
   FABRIC-B reads (result metadata, serve mask, phase, last marker, write
   row) is copied again into `md_*` / `cp_*`. Publishing from `bg_*` would
   attach the successor's beat to the retiring operation's valids, and
   writing from `bg_row_q` would put the retiring store's last beat in the
   successor's row. A fill's data is read from the skid head in the cycle it
   is written, so nothing of it is held across a regrant; the array's
   two-stage read is exactly the overlap depth, so the line needs no holding
   register. Checked: `rtl/tb/l1_data_array` overlapping-regrant cases.
7. **Tap and writeback beats of one operation are contiguous and end on
   `out_valid_q`.** Beat g publishes at G+4+g; a successor's earliest grant
   is G+N, so its first beat publishes at G+N+4. Checked:
   `rtl/tb/l1_data_array` tap and writeback schedule cases.
8. **The merge meets §5.2's per-byte store-collision contract with no
   ordering.** Each byte's value is the OR of the placed bytes of the lanes
   that hit it and its enable is the OR of the hits. Equal colliding values
   OR to that value; differing values leave the byte undefined, which the
   spec allows. Resolution is per byte: two lanes writing different bytes of
   one word both land. Across beats, ascending walk order means a later
   beat's enabled byte overwrites an earlier one, in the array and in the
   tap consumer alike, which is again one legal outcome; two beats can name
   one byte only across phases, since within a phase each byte's quarter is
   served once. The walk order is normative (§5.3) precisely because it
   fixes which beat an undefined byte ends up holding on both copies.
   Checked: `rtl/tb/l1_data_array` collision scenarios.
9. **A lane is served on exactly one beat of its phase.** The serve mask is
   (phase lanes) AND (active) AND (quarter id == served quarter), and the
   walk visits each touched quarter once per phase. An inactive lane is never
   served. Checked: `rtl/tb/l1_data_array` per-beat `wbb_srv_q` compare
   against the walk (`check_port`).

## Why this shape

- **One port, both directions, in the array.** Composing in the array makes
  the multi-beat accumulation the block RAM's own byte-enabled write, so
  there is no line-wide assembly register or feedback loop. The record a
  store needs is taken where it is produced (the tap), so a store costs one
  grant and no second port pass or read-back.
- **Shared between directions:** the array, the operand record, the select
  stage and beat-group rank, the sequencer, the served-quarter decode (the
  gather's 4:1 line select and the store's enable placement, also a fill's
  steering) and the word decode. The gather is a one-hot AND-OR rather than a
  binary mux so it can share that decode with the store's per-word hit terms.
  **Per direction:** the gather cone and its writeback beat rank; the store
  merge and its tap rank.
- **Sub-word handling is here, not lane-side.** §5.2.1 and §5.3 put the
  per-lane byte offset on the line request, and beat serialization means
  BEAT_LANES copies of rotate/extend and placement rather than LANES.
  Size and signedness are operation-uniform, and §2.1's natural alignment
  keeps every access inside one line, so no cross-line path exists.
- **The latency stages.** The select stage keeps the producer's address path
  and the select fabric out of one period; it costs nothing at beat 0 because
  the line is not on `rd_line_q` before G+2 anyway, so every beat goes through
  it with no special case. The block-RAM output register launches the gather
  cone from a register. The FABRIC-A/FABRIC-B cut splits each direction where
  its width collapses: the gather after the AND-OR (one word plus a byte
  select per lane), the store after the per-lane decode, before the merge fans
  the lanes across the quarter. The compose rank registers the word one-hot,
  not the offset, so the shared decode is not duplicated in FABRIC-B. Both
  cuts land on one stage, so the store cut costs no latency, only one more
  cycle of same-row window.
- **Both writers share the port by replication.** At `BANKED = 1` a beat's
  bytes lie in one quarter, so the merge is a quarter wide and reaches the
  line by replication plus byte enables, the same shape a fill beat uses;
  the write port is a 2:1 between the two under `cp_fill_q`.
- **The payload is a LUTRAM.** One row written and one read per cycle is the
  LUTRAM's shape, and its asynchronous read keeps the select stage's cycle
  shape (at BEATS == 1 the one row is flops: `prim_ram_mlab` needs
  DEPTH >= 2). Offsets, mask and controls stay in flops because they arrive
  whole at the grant from pins that are not held afterwards.
- **No backward wire on the writeback face.** The machine has one extraction
  port (§5.2.1), so at most one beat exists per cycle and the consumer's
  single write port never refuses; the beat sequencer has no stall input.
- **`butterfly_net` does not apply.** It routes under global per-stage
  controls over a square position set; this unit needs each of BEAT_LANES
  lanes to pick an arbitrary one of QUARTER_WORDS words under per-lane
  control.
- **`BANKED = 0`** replaces the presence matrix with the identity for every
  operation, folding the walk to one beat per phase; it is the sim's
  regression-anchor configuration. The parameter also drops the serve
  mask's quarter compare, folds away the gather source select and the merge's
  line placement, and widens the word decode, AND-OR and merge to the line.
