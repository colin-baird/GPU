# Adopting write-around: no-write-allocate as the architected L1 store policy (`neatly-detouring-dunlin`)

**Status: PHASES 1–2 COMPLETE 2026-08-06.** Sim + spec + traces + tests
landed in one changeset; validation PASS (562/562, 25/25 both backends, no
wedge at depth 4, real-mode prefill bit-exact at 45,637,598). **D-C gate
CLEARED:** A/B vs the pre-adoption tree on DRAMSim3 — prefill −2.7%,
decode_gen −5.9%, decode_batch −3.74% (step cycles −9.85%); no decode
regression. Deviation accepted in execution: the sim retains its
write-completion channel as the kernel-completion durability signal
(retire-and-discard, zero cache-side accounting); the spec states the RTL
has no such channel. **Phase 3 (RTL, tern Part A + Part B′) awaits user go.**

*(Original charter below.)* The policy decision is taken (user, 2026-08-06, on
the `briefly-bypassing-bittern` verdict). This plan
turns the experiment into the architecture: spec, simulator, reference
traces, and the RTL plan `thinly-streaming-tern.md` all move to write-around.
Three sub-decisions are ratified below; the rest is execution.

## The adopted architecture (normative — the spec rewrite implements exactly this)

L1 write policy becomes **write-through + no-write-allocate (write-around),
with a chain-merge guard**:

1. **Store miss, no matching MSHR:** no MSHR allocation, no external read, no
   tag install, no pin. The store's line request occupies the shared line
   port for the standard store charge as a **compose-only pass** (per-byte
   lane priority still resolves; the array is not written — the line is not
   resident) and enqueues one write-buffer entry carrying the store's masked
   bytes (line address + data + byte enables). `WRITE_BUFFER_FULL`
   backpressure as for a store hit.
2. **Store miss with a matching MSHR** (a fill for that line is in flight):
   unchanged — secondary chain, merge into the installed line at drain,
   write-through at drain. This guard is mandatory: a write-around racing an
   in-flight fill would leave the installed copy stale. A consequence worth
   stating in the spec: **chain primaries are always loads.**
3. **Store hit:** unchanged — array update + write-through enqueue.
4. **The store→load ordering hole (§5.4) closes at the port, not by
   residency.** The invariant: *a read is never presented to the external
   port before every earlier overlapping (same-line) write has been
   presented; the port orders overlapping requests after presentation*
   (the f2h_sdram same-port ordering guarantee, TRM cv_5v4 ch.12 — already
   spike-sourced at the §5.6.1 attach decision). Enforcement is split:
   - **Cache side — the read-ordering screen:** an external read submission
     whose line address matches any entry still in the write buffer is
     ineligible that cycle; matching writes drain first. Non-matching reads
     keep read-before-write priority. The screen sits at the shared
     read-request path, so it covers **both** read requesters — MSHR fetches
     and the §5.3.4 copy engine — uniformly.
   - **Past submission:** the port's own ordering. In RTL this is native and
     free. In the simulator it must be **modeled** (see the ordering fix).
5. **The write-ack pin is deleted**, and with it `max_outstanding_writes`,
   the ack-pairing accounting, and (in RTL) the entire ack-synthesis
   apparatus. Chain pins are untouched (including tern's install-through-
   drain extension). `LINE_PINNED` becomes chain-pin-only.
6. **Kernel-completion durability is unchanged in mechanism**: completion
   still requires the write buffer empty and all issued writes committed
   (sim: backend write completions; RTL: wrapper idle + the §5.6.1 flush
   read). Acks existed to clear pins, not to define completion.

## Ratified sub-decisions

- **D-A — the ordering question resolves as a model fix, not an
  architectural retention (bittern option b).** The RTL target genuinely
  provides same-port overlapping-address ordering; retaining an ack channel
  plus an outstanding-write CAM in hardware (option a) to compensate for a
  simulator artifact would be backwards. The DRAMSim3 **backend wrapper**
  (not DRAMSim3 internals, not the cache) gains the port-ordering model: a
  read is held from entering DRAMSim3 while an earlier overlapping write is
  still outstanding inside the backend. This is deterministic — the wedge
  race (non-monotonic in write-buffer depth, hangs at d4/d16 and passes at
  d8/d32) can never see the pattern — and it charges latency only on actual
  same-line read-behind-write, measured at 0–43 occurrences per bench. The
  fixed-latency backend needs nothing (strict FIFO service is already
  order-preserving).
- **D-B — the knob and the write-allocate arm are deleted.** One
  architecture, one spec, one set of goldens. `l1_write_allocate`, its env
  seed, the write-allocate allocation path, the write-ack pin machinery and
  `max_outstanding_writes` all come out of the simulator; the A/B lives on
  in the bittern results and in git history (`ee27310^` is the permanent
  baseline ref for `bench_compare`). `write_buffer_depth` stays
  parameterizable at default 4 (the depth sweep's measured verdict), and its
  env seed stays.
- **D-C — the decode-batch gate.** `gpt2_decode_batch_cc` has never produced
  a DRAMSim3 number under write-around (the wedge hid it; only `decode_gen`
  was recovered at off-race depths). Phase 1's exit gate includes both
  decode flagships measured on DRAMSim3 post-fix. Expectation is a win in
  line with `decode_gen`'s −6%; a material regression escalates to the user
  before Phase 3 dispatches any RTL work.

## Phase 1 — simulator adoption (one atomic changeset with Phase 2)

Implement agent (opus), on top of `11c2e8f`:

1. **Backend ordering fix (D-A)** in the DRAMSim3 wrapper: overlapping-read
   hold against backend-outstanding writes. Keep the simple-hardware shape —
   this models a port contract, not a smart scheduler.
2. **Policy adoption (D-B):** delete the knob and the write-allocate arm;
   write-around becomes the only store-miss path. Delete the write-ack pin,
   `max_outstanding_writes` (and its `validate()` derivation — keep
   `dramsim3_request_fifo_depth` self-consistent), and ack-driven stall
   accounting. `LINE_PINNED` remains for chain pins.
3. **Counters:** `write_around_store_misses` and `read_screen_hold_cycles`
   stay (they are now architecture, not experiment); the write-ack pin stall
   counter is deleted. `trace_and_perf_counters.md` updated accordingly.
4. **Tests:** rewrite `test_integration` "completion waits for write-through
   drain" against the new policy (its `external_memory_reads == 1`
   assertion pinned write-allocate by definition); sweep the suite for other
   write-allocate/pin-dependent assertions; add targeted coverage for the
   screen (read held behind overlapping buffered write; released on drain)
   and the chain-merge guard (store onto in-flight fill still chains) —
   dispatch test-author with the timing-claims list: screen hold/release
   timing, compose-only port charge, secondary-drain write-through timing,
   backend ordering hold.
5. **Reference traces:** audit `timing_reference_traces.md` — every memory
   trace touching a store miss is re-derived clean-room from the NEW spec
   text (they are the independent yardstick; they must move with the spec,
   not with the sim's observed behavior).
6. **Gates:** full regression green; canonical sweep green on both backends
   (25/25 — the wedge must be gone at default depth 4); **both decode
   flagships measured on DRAMSim3 (D-C)**; real-mode prefill re-run
   bit-exact. The sweep's numbers become the new flagship baselines in
   `project_status.md`.

## Phase 2 — spec rewrite (same commit as Phase 1)

- **§5.3:** allocation policy row ("allocate on any miss" → "read misses
  allocate; store misses allocate only as secondaries onto an in-flight
  same-line fill; otherwise write-around"), write-policy row, and the
  *Write miss* prose rewritten to the normative statement above.
- **§5.3.1:** store primaries removed (primaries are loads); the write-ack
  pin (reason 2) deleted; pin section reduced to the chain pin; the
  RTL-note about the pin ledger rewritten (chain-pin vector only).
- **§5.3.2:** write buffer entries become masked store records (address +
  data + byte enables); `max_outstanding_writes` and the pinning paragraph
  deleted; the read-ordering screen documented here as the qualified
  read-before-write priority; single-enqueue-port arbitration retained
  (arms: store hit, store write-around, store-secondary drain).
- **§5.3.3:** the write-ack channel and its deadlock argument deleted; the
  screen's backward edge documented; fill deferral is chain-pin-only.
- **§5.4:** the store→load closure re-argued via submission order + port
  order (the invariant in rule 4 above), replacing the residency argument.
- **§5.6.1:** write-ack synthesis deleted from the wrapper contract;
  per-beat `byteenable` becomes normative for write bursts; the
  same-address-ordering guarantee promoted from attach-note to load-bearing
  invariant (cite the TRM spike); completion/flush-read paragraph re-derived
  without acks.

Doc triggers beyond the spec: `perf_sim_arch.md` (touched files),
`trace_and_perf_counters.md` (counter deltas), `project_status.md`
(new flagship numbers; verdict register: write-around ADOPTED with the
bittern evidence; store-queue depth = measured negative; the DRAMSim3
wedge = model artifact, fixed), README if it names the write policy.
Consolidation review before the commit (multi-file, >200 lines — mandatory).

## Phase 3 — RTL: `thinly-streaming-tern` Part B is superseded by Part B′

Tern Part A (fill streaming, the install-through-drain chain-pin extension,
the 16-beat M10K skid) is **unchanged and independent** — it may dispatch
before, during, or after this plan's phases. Part B′ replaces Part B's D2:

- **`l1_pin_file`:** delete the write-ack half — the 32-deep outstanding-set
  FIFO, the 256-bit write-pin vector, the match-on-ack logic (the P20
  round-2 apparatus). The unit reduces to the chain-pin vector and its two
  query ports. P20-series refit expected to shrink materially below 8,643
  ALM and relieve the +0.058 thin margin.
- **`lsu_mem_if`:** delete the write-ack queue, the issued-write-address
  queue, and the ack channel ports; add the read screen (per-entry
  line-address equality against WRITE_Q, hold on match — qualifying the
  existing reads-first `take_wr` arbitration). WRITE_Q records per tern
  D2(b): {line addr, 4 × (256 b data + 32 b BE)}, head-hold pop.
- **`mem_bus_wrapper`:** delete write-ack synthesis; drive per-beat
  `avl_byteenable` from the record (uniform 4-beat masked burst).
- **`l1_data_array`:** the compose-only variant — a SCATTER whose array
  write is suppressed (write-around miss) with the compose-rank products
  tapped to WRITE_Q either way; LINE_READ deleted as in tern.
- **`l1_mshr`:** no structural change (the controller simply never allocates
  a store primary; secondaries keep store metadata).
- **S1 spike still gates this phase:** confirm in the TRM that per-beat
  `byteenable`, including all-zero beats inside a burst, is legal on
  f2h_sdram — and re-cite the same-address-ordering wording while in ch.12,
  since rule 4 now leans on it. If all-zero beats are illegal, fall back to
  touched-run bursts (tern D2(c) framing) and bring the divergence to the
  user.
- Refits: P20 series (pin file + mshr), P17 series (transport), P18 series
  (array, −2.0 floor). Reopened stage-1 collateral (ack-drain SVA and
  directed suites in `lsu_mem_if`) reworked, Test-Yield logged.

## Phase 4 — closeout

Verdict-register and bring-up sections of `project_status.md` rewritten in
place; `fpga_resource_budget.md` rows updated at refit harvest (pin file,
transport); memory files updated (the adoption, the wedge lesson: *a policy
change can surface request patterns the backend model never saw — model the
port contract, not just the DRAM*); `UNTESTED.md` reconciled; tern's ledger
re-checked (the write-side divergences it retires/adds are all still
accurate under Part B′).

## Escalation

- Any functional golden mismatch at any phase: stop, report.
- D-C regression on `gpt2_decode_batch_cc`: user decision before Phase 3.
- S1 spike failure: user decision on burst framing before the wrapper lands.
- Spec ambiguities surfaced by the trace re-derivation (Phase 1.5): flagged,
  never silently resolved.
