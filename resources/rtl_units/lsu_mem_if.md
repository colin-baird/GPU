# lsu_mem_if

The SM-side external-memory transport (`rtl/core/lsu_mem_if.sv`), between the L1 /
copy-engine clients and `mem_bus_wrapper`. Governing spec sections: §5.3.2 (write buffer,
read-ordering screen), §5.3.3, §5.3.4 (id ranges), §5.4 (ordering), §5.6, §5.6.1.

## Contract

**Client face.** The face mirrors the simulator's `ExternalMemoryInterface`
(`sim/include/gpu_sim/timing/memory_interface.h`); the method-to-port map is in the source
header.

- *Read requests* are REGISTERED forward with no backward wire: acceptance is unconditional,
  as in the sim (`set_next_read_request` cannot fail). The screen delays a read's submission
  to the bus, never its acceptance from the client.
- *`rd_slot_staged`* reports that the read slot carries a claim this cycle. Because the slot
  arrives registered, this is one cycle later than the sim's `next_read_request_staged()` peek
  relative to the deciding client, so the second client does not yield on it. It yields on
  `l1_cluster`'s `copy_rd_slot_staged`, the cache's combinational staging decision (the term
  the cache registers into `rd_req_valid_q`). That carries the same information as the sim's
  pre-flop peek on the same cycle, so the boundary has no sim-vs-RTL divergence. `l1_cluster`
  states the equality `cache_rd_req_valid_q == $past(copy_rd_slot_staged)` and the composed
  testbench (`rtl/tb/copy_mem_smem_cluster/`) checks it.
- *Write requests* are REGISTERED forward; a client holds a request while `wr_req_stall`, and
  the queue takes it on the first cycle the stall is clear. Each record is a masked store
  record (line address, LINE_W data, LINE_BYTES enables) assembled from the data array's
  compose tap (§5.3.2).
- *Response metadata* `{id, line address}` is a show-ahead queue the client pops when it acts.
  The client decides by §5.3.4's id range (the L1 skips a copy-range head; the copy engine
  pops it), and a head it leaves alone stays put. One entry per completed read.
- *Fill beats* are a single-cycle presentation per beat, LINE_BEATS per read in ascending
  index order under one id, with no backward wire. Clients capture beats into per-id storage
  they already own (the L1's fill staging, §5.3.1; copy line buffers, §4.6.2). Single
  presentation is safe because the port returns at most one beat per cycle and a read's beats
  arrive under one id (§5.6.1 in-order returns).

**Wrapper face.** One command at a time (the wrapper's engine is serialized). The command
register is held while `req_stall`; a write's data is presented one beat at a time and
advances on `wr_beat_taken`. Read returns are one beat per presentation, guaranteed-accept.

**`transport_idle`** means this SM has handed every write to the port and has no read
outstanding. Writes are posted with no write response (§5.6.1), so the last observable event
of a write is the wrapper accepting its final beat; the predicate cannot mean the bytes are in
memory, and a drain predicate built on it inherits that boundary.

## Schedule

- **Read submission.** A read pushed into the internal read queue becomes its head; the
  screen verdict for that head is registered one cycle after the head is present, so every new
  read head spends one cycle ineligible (the warm-up). This +1 per read submission is carried
  by the timing model too (§5.6).
- **Write burst.** `take_wr` loads beat 0 of the head record into the presenter; each
  `wr_beat_taken` loads the next. The head record pops when its last beat is loaded (on the
  acceptance of beat `LINE_BEATS-2`), and the command register is free again on the cycle the
  last beat is accepted (`wr_done`). The wrapper captures a command in one cycle and then
  takes LINE_BEATS beats, so with no wait states back-to-back bursts run one per
  LINE_BEATS+1 cycles.
- **Read completion.** A read's last returning beat pops the issued-address queue and pushes
  the metadata queue on the same edge that registers the beat into `fill_beat_*`. A client
  whose metadata queue was empty therefore sees `rd_resp_valid_q` in the same cycle the last
  fill beat is presented. The two diverge only when the client leaves metadata queued, by
  which time it has captured every beat by id.

## Invariants

1. **The write queue is the §5.3.2 write buffer.** WRITE_Q_DEPTH restates
   `write_buffer_depth`; `wr_req_stall` is the control `fifo_reg`'s `full_q`. The source header
   maps the sim's `next_request_stall()` onto this port by name, but in the sim that method
   reports the port's write-burst hold; the full-buffer test is `L1Cache`'s own depth check.
   Checked: `lsu_mem_if_sva` `p_stall_is_full`; mutant
   `MUT_WR_PUSH_IGNORES_STALL`; `fifo_reg_sva` bound on the control queue.
2. **The read path never fills.** §5.3.4 makes read ids unique while outstanding
   ([0, num_mshrs) an MSHR index, then a copy line-buffer index), so at most MAX_READ_IDS reads
   exist. A live read occupies at most one slot of one of: the internal read queue; the
   issued-address queue together with the wrapper's pending-id queue; the metadata queue
   (between its take and the wrapper's capture it is in the command register alone). Each
   is MAX_READ_IDS deep, so none is pushed while full. Checked: `p_read_queue_never_full`
   (the read queue only) under the `a_reads_bounded` assumption; `fifo_reg_sva`'s
   `a_no_push_on_full` on all three queues.
3. **Same-line reads wait for buffered writes (§5.4).** A read head whose line address matches
   the registered write slot or any WRITE_Q entry does not win the wrapper face; a queued
   write, if any, goes instead. The slot counts because the cache's enqueue and the entry's
   appearance in WRITE_Q are one event architecturally. Checked: `p_screened_read_yields`,
   `p_idle_when_empty`, `p_read_priority`.
4. **A verdict applies only to its own head.** The any-match OR, not per-entry match bits, is
   registered, so the verdict is a property of the set of buffered writes, which head
   compaction permutes but does not change. `screen_valid_q` clears on every read-queue pop.
   Checked: `p_warmup_takes_nothing`; mutant `MUT_VERDICT_SURVIVES_POP`.
5. **A one-cycle-late verdict is stale only in the conservative direction.** The set of
   buffered writes that alias a queued read is fixed when the read enters and only shrinks:
   - An older aliasing store is visible from the read's first verdict. The cache consumes
     commands in order with producer-side retry and holds a same-line miss allocate while it
     still holds the store's record privately (`lsu_l1` invariant 16), so the store reached
     the write slot before the read reached the read slot, and stays visible in the slot or in
     WRITE_Q.
   - A younger same-line store cannot join. The read's MSHR is live until its drain
     completes, so a same-line store chains behind the fill as a store secondary (§5.3.1,
     §5.3.2) instead of being written around into this queue.

   So a late verdict can hold a read whose aliasing write just drained, but never release one
   early. Copy-engine reads have no MSHR and are not covered: an engine read may pass a
   same-line SIMT write arriving in the slot that cycle, a software race bounded by the
   copy-completion primitive (§2.7.3) and listed in §5.4. Unchecked (argument).
6. **Reads beat writes, unless screened, and warm-up is not overtaken.** A write starts only
   when there is no read head or the head carries a valid match verdict. Reads are never
   starved by writes (the RTL form of §5.6's reserved-read-region rule). The screen cannot
   starve writes, since it only ever lets a write past a waiting read; and a screened read
   always yields to a write while the queue drains in order, so it is delayed, never wedged.
   A read that overtakes queued writes is to a different line, where §5.4 promises no order.
   Checked:
   `p_read_priority`, `p_write_when_no_eligible_read`, `p_warmup_takes_nothing`; mutant
   `MUT_WRITES_OVER_READS`.
7. **No preemption.** A committed command, and a write for its whole burst, holds the command
   register until the wrapper takes it. Checked: `p_command_held`, `p_burst_holds_command`;
   mutant `MUT_PREEMPT_IN_FLIGHT`.
8. **No read of the write ring that is used collides with its write** (`prim_ram_mlab`'s
   same-address input contract). The pointers move on exactly the push and pop events the
   counter does, so `tail - head == size (mod WR_DEPTH)` and `tail == head` only at size 0 or
   WR_DEPTH. At WR_DEPTH the push gate refuses the write. At 0 `wr_q_head_valid_q` is low and
   `take_wr` is false; the presenter can still load the ring output on the accepted last beat
   of a burst that emptied the queue, but that load is never presented. Checked: power-of-two
   depth by elaboration guard; the rest unchecked (argument).
9. **Address pairing is head-to-head.** Returns are strictly in issue order (§5.6.1), the
   property the wrapper's pending-id queue also rests on, so the issued-address queue pairs
   each completion with its address without tag matching. Checked: `p_meta_head`,
   `p_meta_head_stable`; mutant `MUT_META_ADDR_LIVE`.
10. **`transport_idle` covers every holder.** Each structure contributes its own term because
    none implies another. The client's presented requests are not yet in any queue here. The
    issued queue covers a read's beats up to the edge of its last beat and the metadata queue
    from that edge. The command register alone holds a burst's last beat. Unchecked at this
    unit's level (no unit testbench or property reads `transport_idle`).
11. **The early pop does not open a screen hole.** The head record leaves WRITE_Q one beat
    before its last beat is accepted, so for one window the write is in flight while invisible
    to the screen. No read can be presented in that window: the command register frees only
    when the last beat is accepted, and a read taken then reaches the wrapper the cycle after.
    Unchecked (argument).
12. **Beat source no-loss/no-duplication.** Each accepted beat is the head record's next beat,
    none repeated or skipped. Checked: `p_write_beat_payload`; mutant `MUT_BEAT_STATIC`.
13. **Fill beats are presented once.** Checked: `p_fill_is_beat`, `p_fill_tags`; mutant
    `MUT_FILL_STICKY`.

## Why this shape

- **Line data is not queued.** Completions split into metadata, which is consumed at leisure,
  and beats, which clients store per id anyway. Queueing whole lines would duplicate
  MAX_READ_IDS lines of storage, and reassembling one would build a line only to take it
  apart again.
- **The wrapper does not capture write data.** The head record stays in WRITE_Q while its
  burst plays and this unit presents one beat at a time, so the payload is not registered in
  both units. The cost is that the head slot is occupied for the burst.
- **The records live in a ring; the control does not move.** The record payload is a
  `prim_ram_mlab` ring read asynchronously at the head pointer, so the head record stands in
  the cycle the control half reports it, and the beat presenter's cadence is unchanged. The
  occupancy stays in a `fifo_reg` with a tied-off one-bit payload, so there is one occupancy
  and `fifo_reg_sva` watches it. `fifo_mlab` and `fifo_ram` publish a registered head, which
  this queue does not want, so the ring is local.
- **Line addresses stay in a compacted flop array.** The screen compares the read head
  against every buffered line at once, which a single-read-port memory cannot serve. The array
  is narrow, shares the queue's push, pop, insertion index and `size_q`, and keeps the screen's
  comparand and the head address `req_addr_q` takes simple.
- **The verdict is registered.** Nothing combinational crosses from the comparator bank into
  the take terms, so the presenter's load enable, the command register's select and the queue
  enables start at flops and the wrapper's backward wires (`req_stall`, `wr_beat_taken`),
  never at the comparator bank. The price is the one warm-up cycle per read head.
- **Screen placement differs from the sim.** The timing model carries the same registered
  verdict and warm-up, but in `L1Cache` ahead of its request slot rather than here behind the
  queued read. The harness calibration absorbs the placement into the bus model's delay so
  the metadata heads coincide cycle for cycle (`rtl/tb/mem_common/avalon_slave.h`).
- **A warming-up read keeps the port idle** rather than letting a write in on a verdict not
  yet computed, which would turn reads-first into reads-first-unless-a-write-was-ready. The
  cost is one idle port cycle when a read arrives with writes pending.
- **The issued-address queue exists** because the wrapper is the protocol layer and Avalon
  read returns carry no address, while the response face pairs completions with line
  addresses.
