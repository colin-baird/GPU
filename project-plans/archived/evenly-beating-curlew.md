# Beat-serialized lane↔line port: 8 lanes per beat, unconditional (`evenly-beating-curlew`)

**Thesis.** Replace the timing model's single-cycle 32-lane line-extraction /
line-compose datapath with a **beat-serialized shared network: 8 lanes per
beat, an unconditional 4-beat occupancy per operation** (no early exit, no
pattern detector), and measure what it costs on the flagship benches. The
sustained LSU feed rate is already capped by address generation at
`ceil(WARP_SIZE / num_ldst_units)` = 4 cycles per warp op (spec §5.1), so a
datapath wider than 8 lanes/cycle is burst capacity only. The prize is on the
RTL side: the P11 calibration prices an arbitrary 32-lane×32-word network at
~11 K ALUT **per direction** (`resources/fpga_resource_budget.md`, P11 row —
"the L1's coalescer" is named as the next danger shape), while one shared
bidirectional 8-lane network is ~a quarter of one direction. This plan is the
perf-sim experiment that decides whether that area play is free, cheap, or
expensive in cycles.

**Decisions already taken (user, 2026-08-02):**

- **Coalescing is untouched.** The leader-election minimum-line-request loop,
  the 32-address addr-gen FIFO entry, the blocking-per-warp discipline, and
  the one-line-request-per-cycle cadence toward the cache all stay exactly as
  specified in §5.2. No incremental/8-lane coalescing, no merge-latch
  relaxation — deferred, not rejected.
- **No early exit.** Every granted operation holds the network for the full
  beat count regardless of how many lanes it actually moves — a single-lane
  secondary drain costs the same 4 beats as a fully-coalesced extraction.
  This models the simple fixed sequencer we intend to synthesize
  (timing-model-matches-target-RTL discipline); the popcount-based early
  exit was judged not worth its control complexity.
- **One shared network, both directions.** Gather (line→lane: hit extraction,
  fill extraction, secondary drain) and scatter (lane→line: store compose)
  occupy the same resource. This is the P11 share-one-network lesson applied
  from the start.

## What changes and what does not

**Unchanged:** LdStUnit / AGEN (§5.1), the addr-gen and shared-mem FIFOs, the
scheduler's LDST issue gates and `unit_busy_` spacing, the coalescer's
election and retry logic (§5.2), gather-buffer claim/release and completion
semantics (§5.2.1), MSHR allocation/chaining (§5.3.1), the write buffer's
capacity/drain rules (§5.5), SMEM (§5.7 — it has its own network), the copy
engine (§4.6.2 — it rides the memory transport and the SMEM write port, never
the L1 lane network), and the functional model everywhere.

**Changed:** the five sites where lane data crosses the lane↔line boundary,
today all effectively free-in-one-cycle:

| Operation | Today | Under this plan |
|---|---|---|
| Load **hit** extraction (`process_load` HIT path) | slots written the accept cycle, port held 1 cycle | grant on accept; network busy `B` beats; slots + `filled_count` land at the **final** beat |
| Load **fill** extraction (`handle_responses`) | one write on the fill cycle | grant on fill service; `B` beats; slots land final beat |
| **Secondary drain** (`drain_secondary_chain_head`) | one write per entry per cycle | `B` beats **per chain entry** |
| Store **hit** compose (`process_store`) | write-buffer push at accept, no timed datapath | grant on accept; `B` beats; write-buffer push at final beat |
| Store **fill** compose (write-allocate completion) | push on fill completion | fill installs the line as today, then the compose takes its own `B`-beat grant; push at final beat |

where `B = WARP_SIZE / line_port_beat_lanes` (4 at the experimental value 8,
1 at the baseline value 32).

## The model

**Knob.** `SimConfig::line_port_beat_lanes`, default **32** (`B = 1`,
bit-identical to today's behavior — this is the regression-safety property
Phase A proves). The experiment value is **8**. `WARP_SIZE %
line_port_beat_lanes == 0` is asserted at construction. No CLI flag is needed:
`bench_compare.py` A/Bs git refs, so the experiment flips the default in the
working tree.

**Occupancy state.** The existing same-tick arbitration
(`LoadGatherBufferFile::next_port_claimed_`, first-writer-wins in sweep order
FILL > secondary drain > HIT) is kept as the *grant* tiebreak. On top of it
the **cache** gains a REGISTERED occupancy countdown (`Reg<uint8_t>`
`line_port_beats_left_` plus a latched in-flight operation record). The cache
owns it because all five granted paths already run inside `L1Cache::evaluate`
/ `handle_responses`; `LoadGatherBufferFile` stays a pure apply-point.

- **Grant:** an operation may be granted only when `line_port_beats_left_ ==
  0` (committed state) and it wins the same-tick wire. Granting latches the
  operation's payload (warp, lane mask, values / composed line) and sets the
  countdown to `B`.
- **Beats:** the countdown decrements each cycle. **Back-to-back regrant:**
  the cycle after the final beat, the network is grantable again — a stream
  of coalesced hits sustains exactly one line per `B` cycles, matching the
  AGEN feed with zero bubbles.
- **Effect at final beat:** the architectural application —
  `LoadGatherBufferFile::try_write` for gathers, the write-buffer push for
  scatters — happens on the final beat, keeping §5.2.1's
  atomic-at-extraction-completion contract (the spec already blesses
  multi-cycle pipelined extraction as a conforming change, §5.3.1 read-hit
  note). At `B = 1` grant and apply coincide, reproducing today's code path.
- **Backpressure, cmd side:** while the network is busy, `process_load` /
  `process_store` refuse the staged cmd, so `next_cmd_ready()` stays false
  and the coalescer's existing retry state (`current_entry_` /
  `residual_mask_`) re-stages — no coalescer changes. Effective cmd
  acceptance is at most one per `B` cycles.
- **Backpressure, fill side:** a load fill or store compose that finds the
  network busy defers exactly like today's pinned-set deferral
  (`pending_fill_` carrier): the response is held and retried next cycle,
  ordering within its MSHR chain preserved. When the network frees, the
  sweep order gives FILL the first claim, preserving FILL > secondary drain
  > cmd priority on contended regrants.

**First-order expected effects** (to verify, not assume):

1. **+3 cycles load-to-use latency on every global load hit** at `B = 4`
   (slots land 3 cycles later; writeback arbitration follows). This — not
   bandwidth — is the main cost for well-coalesced code, and it should hide
   under 8-warp latency tolerance in the issue-bound flagships (prefill
   IPC 0.66).
2. **Coalescer occupancy ×4:** a warp touching `k` unique lines holds the
   LSU back end ~`4k` cycles instead of `k`. Fully-scattered worst case 128
   vs 32 cycles. Multi-line and scattered patterns are where regression will
   show; `unique_lines_histogram` tells us how much of each bench is exposed.
3. **Secondary-drain and fill-extract serialization** interacts with MSHR
   turnaround under DRAMSim3 — watch `mshr_stall_cycles` and
   `gather_buffer_stall_cycles` for second-order shifts.

**New counters** (Stats + `trace_and_perf_counters.md` on adoption):
`line_port_busy_cycles` (any beat active), and wait-cycle counters by
requester class — `line_port_wait_fill_cycles`, `line_port_wait_drain_cycles`,
`line_port_wait_cmd_cycles` (cmd = load-hit or store attempt refused solely
because the network was busy, distinct from today's port-loss retry). These
are what turn a flagship delta into a diagnosis. The trace stall-reason
surface gains a PORT_BUSY classification (vs today's generic cache-wait
classes) in Phase A — kickoff resolution 3.

## Touch points

- `sim/include/gpu_sim/config.h` — `line_port_beat_lanes` (default 32).
- `sim/include/gpu_sim/timing/cache.h`, `sim/src/timing/cache.cpp` — the
  occupancy Reg, the in-flight operation latch, grant/refuse logic in
  `process_load` / `process_store` / `handle_responses` /
  `drain_secondary_chain_head`, final-beat application, store-push timing.
- `sim/src/timing/load_gather_buffer.cpp` — expected: **no semantic change**
  (`try_write` stays the atomic apply-point); comment updates only.
- `sim/src/timing/coalescing_unit.cpp` — expected: **no change** (retry
  already covers a refusing cache); verify, don't assume.
- `sim/include/gpu_sim/stats.h`, `sim/src/timing/reg_stats.cpp` — counters.
- `sim/tests/` — targeted Catch2 tests (see timing claims below).
- Docs on adoption: `gpu_architectural_spec.md` §5.2.1 (port model), §5.3.1
  (Port model, read-hit, fill cadence), §5.5 (store push timing);
  `trace_and_perf_counters.md`; `project_status.md`;
  `timing_reference_traces.md` — the memory-timing reference traces are
  spec-derived, so any trace touching hit/fill/writeback timing is
  re-derived by hand from the amended spec, not patched to match the sim.

## Timing claims (enumerated now, for the adoption-phase test-author dispatch)

1. A granted lane↔line operation occupies the network for exactly
   `WARP_SIZE / line_port_beat_lanes` consecutive cycles, independent of lane
   population — a 1-lane drain and a 32-lane extraction cost identically
   (spec §5.3.1 amendment; `cache.cpp` grant logic).
2. Back-to-back grants: a new grant is legal the cycle after a final beat; a
   coalesced hit stream sustains one line per `B` cycles with no bubble.
3. Gather-buffer slots and `filled_count` become visible at the final beat;
   at `B = 4` a hit load's writeback eligibility is +3 cycles vs `B = 1`
   (`load_gather_buffer` apply timing).
4. Contended-regrant priority is FILL > secondary drain > cmd (hit/store)
   (sweep order + deferral carriers).
5. While the network is busy, a **hit or store-hit** command is refused —
   `next_cmd_ready()` false, `PORT_BUSY` reported when the network is the
   sole blocker — and the coalescer's `residual_mask_` does not advance
   (`coalescing_unit` retry contract). A **miss** command crosses no
   lane↔line boundary at accept (it allocates an MSHR) and is accepted even
   while the network is busy.
6. A store's write-buffer entry is pushed at the final beat; drain eligibility
   and `WRITE_BUFFER_FULL` backpressure follow from that cycle (§5.5).
7. A deferred fill (network busy) preserves MSHR chain order and re-attempts
   every cycle (`pending_fill_`-shaped carrier).
8. `line_port_beat_lanes = 32` is cycle-for-cycle bit-identical to the
   pre-change model (the Phase A gate, and permanently a degenerate-config
   regression anchor).

## Phases

**Phase A — model + knob (default 32, bit-identical).**
Implement the occupancy model behind the knob. Gates: full build; regression
(`cmake --build build --target check`) green; flagship benchmark outputs
byte-identical at the default (run `tests/run_workload_benchmarks.sh` before
and after on the same tree and diff the canonical output). A handful of
targeted Catch2 tests at `line_port_beat_lanes = 8` covering claims 1–5 land
with the change; the full adversarial test-author pass is deferred to Phase C
(experiment may be rejected), so the change carries an `UNTESTED.md` entry
listing claims 6–8 until then. *Outcome (2026-08-02): the Phase A authoring
pass covered claims 1–7 at unit level (`sim/tests/test_line_port_beats.cpp`,
mutation-verified against seven deliberate implementation mutations), and
claim 8 is enforced mechanically (the zero-delta A/B gate below plus two
permanent one-beat degenerate-config anchors in the same test file) — so no
`UNTESTED.md` entry is carried, and the Phase C test-author dispatch reduces
to reviewing coverage of any spec text the adoption rewrite changes.* Commit at the end of Phase A. Docs in the
Phase A commit per trigger table: `trace_and_perf_counters.md` (the new
counters and the PORT_BUSY stall class ship now); the spec's §5.3.1 note that
hit extraction is "not parameterized today" is amended to describe the
parameter with its behavior-preserving default (the full §5.2.1/§5.3.1/§5.5
beat-model rewrite waits for adoption); `perf_sim_arch.md` if any file
responsibilities shift; and the UNTESTED entry.

**Phase B — measurement at 8 lanes/beat.**
In the working tree, flip the default to 8. Clear
`tools/.bench_history.db` (dirty-tree A/B collision hazard), then
`python3 tools/bench_compare.py --baseline HEAD`. Full suite, both flagship
families (`gpt2_prefill_cc` at a long prompt, `gpt2_decode_cc` decode +
batched decode) plus the memory-facing synthetic and matmul benches. Read:
total-cycle deltas; the new `line_port_*` counters;
`gather_buffer_stall_cycles`, `mshr_stall_cycles`, `unique_lines_histogram`
for exposure context. If no existing bench exercises a badly-scattered load
pattern, add one small kernel_cc stress bench (measurement collateral, not a
gate) so the worst case is a measured number, not an extrapolation.

**Phase C — decision + closeout.**
No predetermined acceptance threshold (user decision, 2026-08-02): Phase B's
measurements — flagship cycle deltas, the `line_port_*` wait counters, and
the scattered stress bench's amplification — are presented to the user with a
recommendation, and the adopt/reject call is the user's.

- **Adopt:** flip the default to 8 permanently (knob retained —
  parameterize-everything; 32 remains the claim-8 regression anchor). Same
  commit: spec amendments (§5.2.1, §5.3.1, §5.5), `trace_and_perf_counters.md`,
  affected `timing_reference_traces.md` re-derivations, `project_status.md`
  (flagship numbers, bottleneck ranking touch, and a standing verdict that
  the 32-lane single-cycle datapath is retired in favor of the beat-serial
  network with the P11 area rationale). Dispatch test-author with the
  enumerated claims above; clear the `UNTESTED.md` entry when its tests land.
- **Reject:** record a measured-negative verdict in `project_status.md`'s
  register with the counter evidence (which benches, which patterns, how many
  cycles), restore default 32, keep the knob and Phase A tests (the model is
  strictly more expressive and costs nothing at `B = 1`), keep the UNTESTED
  entry scoped to what remains.

## Kickoff resolutions (user, 2026-08-02)

1. **Store-fill compose pays its own grant.** The write-allocate completion
   is charged a full `B`-beat compose after the fill installs, as the table
   above models — every lane↔line crossing pays.
2. **No predetermined acceptance threshold.** Phase C presents measurements
   and a recommendation; the user makes the adopt/reject call.
3. **PORT_BUSY trace stall-reason lands in Phase A** alongside the counters,
   with `trace_and_perf_counters.md` updated in the same commit (trigger
   table: new counter / stall-classification surface).

## Phase C closeout (2026-08-03)

**Decision: ADOPTED (user, 2026-08-03).** `line_port_beat_lanes` defaults to 8;
32 is retained as the one-beat regression anchor (claim-8 bit-identity stays
pinned by the two degenerate-config cases in `test_line_port_beats.cpp`).

**Measured basis for the decision.**

- *Micro-suite A/B* (vs the post-wren HEAD `89b6ed6`, DRAMSim3, dirty-tree
  protocol with `.bench_history.db` cleared): all benches within ±1% except
  `fused_linear_activation_cc` **−2.1%** (a win) and the fully-scattered
  `embedding_gather` **+20.2%** (C) / **+23.7%** (`.S`) — the accepted worst
  case, where the bottleneck migrates from the MSHRs to the port
  (`mshr_stall` 16,417 → 9,291 with the network busy ~75%).
- *Synthetic flagship benches* (same-tree A/B): prefill +0.98%, decode_gen
  +2.49%, decode_batch +1.71%.
- *Real-weights flagships* (re-measured on the new default, all gates
  bit-exact): fixed prefill 44,390,601 → 44,646,726 (**+0.58%**), batch-1
  step 10,577,624 → 10,712,963 (**+1.28%**), B=16 step 17,213,885 →
  17,494,805 (**+1.63%**); DDR3 batch-1 11,159,238 → 11,225,528
  (**+0.59%**), B=16 18,543,683 → 18,664,554 (**+0.65%**), prefill
  45,647,349 → 45,870,752 (**+0.49%**, against a same-tree one-beat
  baseline measured for the purpose — the standing 47.0M/51.5M pins predate
  the wren/40 KB follow-on) — the DDR3 arms move less because the
  serialization hides behind memory latency.
- *RTL cost validation* (probe P15, two fit rounds, ahead of the decision):
  the beat-serialized network measures 9,739 ALM / 5,349 regs / 0 M10K /
  0 DSP for both directions plus all state, against the P11-calibrated
  ~11 K ALUT for one direction of the full-width crossbar the single-cycle
  model implies. Slack −4.68 ns with the gather read cone leading; the
  timing campaign is paused on the open store-side architecture choice
  (compose-in-fabric as built vs compose-in-array via M10K byte enables).

**Closeout deltas beyond the flip itself.**

- `test_tensor_stall_coincidence` is pinned at the one-beat anchor: its
  engineered stall/completion interference tuning assumes single-cycle
  load-hit turnaround, and the 4-beat default shifts the loop harmonics so
  the coincidence it must provoke never fires (`coincidence_count = 0`).
  The test's subject — tensor completion vs. writeback stall — is
  line-port-independent, so the pin preserves the scenario rather than
  weakening coverage.
- `timing_reference_traces.md` pins its config table at the one-beat
  degenerate `32` and derives the shipped default's +3-cycle offsets in a
  standing note, rather than re-deriving every cache trace; the
  beat-serialized schedule is unit-pinned by `test_line_port_beats.cpp`.
- The Phase C test-author dispatch reduced, as Phase A anticipated, to
  reviewing the spec text the adoption rewrite changed: the §5.3/§5.3.1
  default-flip edits alter no timing claim beyond the default value itself
  (claims 1–7 remain unit-covered, claim 8 mechanical), so no new
  authoring round was opened.

**Follow-on register (not part of this plan).** The store-side RTL
architecture decision and the resumed gather-cone timing campaign; the
optional asymmetric `scatter_beat_lanes` sim experiment (stores are
latency-insensitive; 4 lanes/beat projects ≈ −2 K ALM); the full
`line_port_net` test ladder once the shape settles (UNTESTED entry carried).

**Phase A implementation notes (recorded at delivery).** Network exclusivity
is expressed as the occupancy countdown's committed+staged terms, not a claim
wire: at `B = 1` the model therefore degenerates to today's two independent
single-cycle apply ports (a load fill and a store-hit compose may still
coincide in one cycle — this is what makes bit-identity structural), while at
`B > 1` the network is genuinely exclusive across both directions, which is
the shared-hardware semantics being evaluated. Secondary *store* drains are
charged a scatter grant (every lane↔line crossing pays); the store-fill
compose is one grant (the install is free). `line_port_busy_cycles` counts
operations at `B = 1` (no exclusive resource exists there) and busy cycles at
`B > 1`. PORT_BUSY sits last in stall-reason priority (`MSHR_FULL >
WRITE_BUFFER_FULL > LINE_PINNED > PORT_BUSY`) so a ≤B-cycle transient never
masks a queue-exhaustion cause; the trace surface adds `WAIT_L1_LINE_PORT`.
