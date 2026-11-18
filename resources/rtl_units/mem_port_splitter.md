# mem_port_splitter

`rtl/core/mem_port_splitter.sv`, the spec §6.8 per-SM port splitter at
`soc_top`'s port seam: one SM's §5.6.1 master fanned out across `NUM_CHANNELS`
downstream Avalon planes, with read returns restored to per-SM issue order.
Sim mirror: `MemPortSplitter` (`sim/src/timing/mem_port_splitter.cpp`).

## Contract

- **Upstream slave** (`up_*`), the mirror of `mem_bus_wrapper`'s master face.
  In `soc_top` the master is `mem_port_link_far`'s presentation register.
  `up_waitrequest` is a flop equal to "the input skid holds a beat":
  - a command or beat presented while it is low is taken that cycle, admitted
    straight into its channel's skid or parked in the input skid; only a
    parked beat raises the stop, for the next cycle;
  - the **beat at hand** is the input-skid entry while one is held, else the
    live face; the admission rule (room in the target channel's skid, the
    write-admission gate) is evaluated on it, at most one beat per cycle;
  - a parked beat is admitted before any live beat, and a live beat presented
    while the stop is high is held by the master, not taken;
  - the stop falls the cycle after the parked beat is admitted, and the beat
    the master has been holding is taken on that cycle.
- **Response out** (`up_readdatavalid`, `up_readdata`): the presentation
  register; no backpressure (Avalon-MM has none on responses).
- **Channel planes** (`ch_*`): one 1-deep skid per channel; command outputs
  are functions of skid state that advances only on acceptance, so they hold
  across a stalled cycle. While the skid holds a read, or nothing since reset,
  the data lane is zero and the enables all ones; an empty skid after a write
  keeps presenting that write's data and enables, with `ch_write` low.
- **`ch_wr_complete`**: one pulse per completed write burst per channel;
  pulses may coincide across channels. On the HBM path `avl_axi3_bridge`
  drives it from BRESP (§5.6.2 A-I4).
- **`idle`**: input skid empty, channel skids empty, ticket FIFO empty, write
  counter zero, presenter empty, no write burst mid-admission. `soc_top`
  registers it (with the link's `far_idle`) and ANDs it into the per-SM drain
  terms (§6.5 DONE, both §4.9.1 join arms).

## Schedule

- **Request.** A live beat admitted in cycle T is on its channel's face at
  T+1, the same as one that never met the input skid. A refusal is observed
  one cycle late: the master sees the stop on the cycle after the refused
  beat, against the beat it presents next, and the input skid holds the beat
  taken during that lag. Once the refusal clears, throughput is one beat per
  cycle again from the cycle the stop falls.
- **Response.** A beat a channel returns in cycle T enters that channel's
  beat FIFO; if it is at the head ticket's channel's FIFO head it is popped
  the next cycle and presented upstream at T+2 (beat-FIFO head, then the
  presentation register).
- **Write burst.** Beats stay consecutive with bubbles legal; a beat parked in
  the input skid is the next beat of the same burst, one cycle behind the
  master's view of it.

## Invariants

1. **I1, issue-order presentation.** Read beats go upstream in read-issue
   order, ascending beat index, at most one per cycle, exactly `LINE_BEATS`
   per read. The ticket FIFO is the issue-order record and the presenter is
   the only driver of the response face. Checked: SVA `p_beat_is_owed`,
   `p_beat_is_head_ticket_beat`, `p_beat_owes_ticket`
   (`rtl/formal/mem_port_splitter_sva.sv`); directed "a later read on a fast
   channel never overtakes an older one", "a randomized cross-channel storm
   holds issue order, conservation and idle".
2. **I2, same-line traffic shares a channel, in order.** The map is a pure
   address bit-field at line granularity or coarser (guard
   `g_sel_lsb_guard`), so a burst never straddles; the only staging in front
   of a channel is the strictly ordered input skid and that channel's skid,
   so per-channel command order is a subsequence of arrival order. Checked:
   SVA `p_ch_route`, `p_ch_burst_contiguous`, `p_ch_cmd_is_staged`.
3. **I3, cross-channel reordering touches only different-line traffic**,
   whose mutual order §5.4 does not promise. Follows from I2; unchecked on
   its own.
4. **I4, the drain sees the splitter.** `idle` is low whenever the module
   holds traffic. Checked: SVA `p_idle_exact`, `p_idle_no_stranded_beats`,
   `p_idle_low_after_acceptance`; TB "idle is low while traffic is
   outstanding".
5. **Registered stop.** `up_waitrequest` equals `in_valid_q`. Checked: SVA
   `p_up_waitrequest_exact`, `p_stop_follows_acceptance`.
6. **Write counter bound.** `wr_out_q` stays within [0,
   `MAX_OUTSTANDING_WR`]: the gate bounds it above, the `ch_wr_complete`
   legality below. Checked, on the SVA's own admission-derived count (it
   reads no internal state): SVA `p_wr_counter_bounded`,
   `p_wr_counter_no_underflow`, `p_wr_gate_holds_at_bound`,
   `p_wr_gate_never_mid_burst`, `p_read_never_gated`.
7. **Queue sizing.** `TICKET_DEPTH` and `RESP_FIFO_LINES` are at least
   `MAX_READ_IDS` (guards `g_ticket_guard`, `g_bf_depth_guard`). Checked:
   directed "forty-four beats buffered on one channel behind an older ticket
   are all presented in order", which buffers (`MAX_READ_IDS` - 1) x
   `LINE_BEATS` beats.

By-construction legalities, assumed rather than guarded (SVA `a_*`
assumptions): the master holds `up_address` constant across a write burst
(`mem_bus_wrapper` drives it from a command register captured once per
burst); no command arrives mid-burst (the wrapper stays in `MBW_WRITE` until
the final beat is accepted); at most `MAX_READ_IDS` reads are outstanding;
`ch_wr_complete[c]` answers only a burst launched on channel c; a channel
returns exactly `LINE_BEATS` beats per accepted read, in order.

## Why this shape

- **Why the module exists.** `lsu_mem_if` recovers a fill's identity from an
  in-order pending queue and `mem_bus_wrapper` attributes returning beats by
  counting against that queue's head; neither carries a response tag. Several
  channels return out of issue order, which those units would mis-attribute
  into the wrong cache line. The splitter restores order so neither changes.
- **Registered stop with an input skid** (§4.7's registered-backward form).
  The admission cone reaches through a channel's `waitrequest` (on the HBM
  path, the bridge's posted-write address compare) and would otherwise
  terminate on the presenting master's register enables, which are
  `AVL_CMD_ENTRY_W` bits wide in the link's far end.
- **Everything is evaluated at admission, not at the face.** `up_beat_q`
  advances when a write beat is admitted, so the beat at hand always stands
  at position `up_beat_q`; the write gate tests that position on the beat at
  hand; the ticket FIFO is pushed when a read is admitted, which is arrival
  order because admission order is strict; the posted-write counter counts
  admissions. A read that follows a burst's final beat may stand on the live
  face while that beat is still parked; strict order keeps `up_beat_q`
  unambiguous.
- **No reorder buffer.** Per-channel returns are themselves in order (one
  ARID per port, §5.6.2 A-I2), so a ticket FIFO of channel indices plus one
  in-order beat FIFO per channel suffices. FIFO position attributes a beat to
  its read; the presenter takes `LINE_BEATS` beats per ticket and needs no
  per-channel counter. One beat per cycle is no new ceiling: the SM face takes
  at most one inbound beat per cycle.
- **Admission counting fixes the counter width.** A burst is counted from
  the cycle its first beat is admitted, and the gate refuses a new burst at
  `MAX_OUTSTANDING_WR`, so `wr_out_q` is bounded exactly and
  `$clog2(MAX_OUTSTANDING_WR+1)` bits suffice. Counting at the downstream
  final beat would leave up to `NUM_CHANNELS` bursts in the channel skids
  uncounted when the gate is tested; counting at the face would let a beat 0
  taken during the stop's lag pass the bound. A beat 0 the gate holds waits
  in the input skid, where `idle` sees it.
- **The decrement is a popcount** over the per-channel pulses, computed in
  the counter's own width; `MAX_OUTSTANDING_WR >= NUM_CHANNELS` keeps the sum
  representable.
- **Sizing to the ceiling removes response backpressure.** At most
  `MAX_READ_IDS` reads are outstanding (§5.3.4), so that many tickets is
  exact. The worst case for one beat FIFO is every other outstanding read
  landing on that channel while the oldest ticket waits elsewhere:
  `MAX_READ_IDS` - 1 lines with nothing popped, inside the `MAX_READ_IDS`
  lines `RESP_FIFO_LINES` is guarded to. Sized so, the presenter never waits
  on anything but the head channel's next beat, and no cross-channel wait
  exists in the response path. A beat FIFO smaller than that worst case
  would need response backpressure, which this module does not have.
- **`idle` needs no beat-FIFO term.** A ticket is popped only at its read's
  last presented beat, so an empty ticket FIFO implies every returned beat
  has been presented.
- **Folding `idle` into the drain leaves no gap.** `mem_bus_wrapper` stays
  busy, and the SM's transport idle (`lsu_mem_if`'s `transport_idle`) low,
  until its command or final write beat is accepted, and that acceptance is
  the edge at which the input skid, a channel skid or the ticket FIFO captures
  it. A beat is in the input skid or a channel skid from the edge it was
  taken; the write counter is non-zero from the burst's first admitted beat; a
  skid empties on the same edge that hands its beat on. Across the link,
  `soc_top` keeps the fold coherent by depth (§6.8, the control-plane link
  note).
