# Dual-Port SMEM: SHST Concurrent with Tensor Streaming

## Context

Today the tensor orchestrator's SMEM streamer owns the shared-memory scratchpad
**exclusively** while a TMMA weight/activation stream or TMEMLD burst is active
(spec §5.7 line 869, §4.6.1 line 467, §2.4 line 228). Both `SHLD` and `SHST`
are blocked from draining for the whole stream window, and §10 (line 1065)
documents the resulting SHLD/SHST starvation as an accepted Phase-1
characteristic. This serializes tile-fill stores against tensor compute in
exactly the kernels we care about (double-buffered matmul).

On the target FPGA, block RAMs (Xilinx BRAM/UltraRAM, Intel M20K) natively
support **simple dual-port (1R1W)** — one read port + one write port per bank
at no extra cost. The streamer only ever *reads* SMEM; `SHST` only *writes*.
So the hardware permits stores to proceed concurrently with streaming, with no
new arbitration logic beyond port classification. This change models that:

- **Streamer owns the read port** exclusively during a stream window → `SHLD`
  still blocks (the stream occupies all banks' read ports).
- **`SHST` drains via the write port** concurrently with an active stream.
- **Banking stays fully modeled**: store bank-conflict serialization
  (`bank_conflict_degree`) is unchanged; read/write ports of a bank are
  independent, so no cross-port conflict exists.
- **Read-during-write hazards are software's responsibility** (locks/barriers)
  — decision confirmed by the user. Matches the existing §5.7 "cross-warp
  races are the program's responsibility" stance and the functional model's
  program-order semantics (no functional-model change needed).

This is a targeted implementation of the §10 line-1065 future-work item for
the store half.

## Current mechanism (change sites)

| Concern | Location |
|---|---|
| The single gate blocking SHLD **and** SHST | `sim/src/timing/shared_memory_unit.cpp:183-186` (early return when `tensor_unit_->current_smem_owned() \|\| next_smem_acquire()`) |
| FIFO-head type peek | `shared_memory_unit.cpp:201-204`; `.trace.is_shared_store` used at `:222-226` |
| Streamer grant precondition (waits on `shared_mem_unit_->current_busy()`) | `sim/src/timing/tensor_unit.cpp:131-139` |
| Same-cycle acquire wire | `tensor_unit.cpp:99,136` → consumed `shared_memory_unit.cpp:184` |
| Sweep order (tensor evaluates before smem — wire validity) | `timing_model.cpp:551,555` |
| Blocked-cycles stat | `stats.h:200` (`tensor_stream_smem_blocked_cycles`), incremented `tensor_unit.cpp:228-230` |

The `SharedMemoryUnit` stays **single-in-flight** (one access-drain FSM), per
the timing-models-match-target-RTL rule: one LSU-side address/control path,
one drain counter. Dual-porting only changes *which* accesses may start while
the streamer holds its grant.

## Implementation

### 1. Config knob

- `config.h`: add `bool shared_mem_dual_port = true;` next to
  `shared_mem_banks` (line 94). Default **on** — 1R1W is the natural BRAM
  configuration; the old exclusive mode is kept for A/B comparison and to
  preserve test coverage of the exclusivity path.
- `config.cpp`: parse/serialize alongside the other smem keys (`:249-251`,
  `:336-338`). No validation needed (plain bool).

### 2. Timing model

**`SharedMemoryUnit` (shared_memory_unit.cpp / .h):**

- Replace the unconditional early-return gate (`:183-186`) with:
  - If streamer owns or is acquiring this cycle (`current_smem_owned() ||
    next_smem_acquire()`):
    - dual-port off → return (existing behavior).
    - dual-port on → peek the FIFO head; if it is a **load**
      (`trace.is_shared_load`), return; if a **store**, fall through to the
      normal pop path (bank-conflict degree, occupancy, stats — all
      unchanged).
  - Head-of-line note: a `SHLD` at the FIFO head blocks a `SHST` behind it
    (in-order FIFO, no bypass) — realistic and intentional; document in spec.
- Add a committed cross-stage accessor for the streamer's new precondition,
  e.g. `bool current_load_in_flight() const` = `busy_.current() &&
  pending_entry_ is a shared load`. Naming must satisfy
  `tools/lint_timing_naming.py` (`current_` prefix, polarity rules —
  cpp_coding_standard § Cross-stage accessor naming). Conservative detail: a
  drained load waiting in `result_buffer_` for the writeback arbiter still
  counts as read-port-busy (busy_ held until consumed) — simple, matches the
  single-FSM hardware.

**`TensorUnit` (tensor_unit.cpp):**

- Grant precondition (`:131-134`): when dual-port is on, wait on
  `shared_mem_unit_->current_load_in_flight()` instead of `current_busy()` —
  an in-flight **store** must not delay stream start (otherwise the change
  loses its point). Dual-port off keeps `current_busy()`.
- Race audit (no new logic expected, verify in review):
  - Streamer acquires cycle N while smem pops a store same cycle → fine,
    different ports; the acquire wire now only suppresses *load* pops.
  - Smem pops a load cycle N (busy_.next set); streamer at N+1 reads
    committed `current_load_in_flight()` → waits. Same one-cycle handshake
    discipline as today (§11 principle 7), no new combinational edges.

**Stats (`stats.h`):**

- Keep `tensor_stream_smem_blocked_cycles` (name stable for tooling); reword
  its meaning to "cycles the streamer holds the SMEM **read port**".
- Add `uint64_t shared_mem_stores_during_stream = 0;` — count of `SHST` pops
  that started while the streamer held its grant. Increment at the pop site
  (`shared_memory_unit.cpp:222-226` region) when the gate was held. This is
  the direct "did the overlap actually happen" observability signal.

### 3. Spec updates (`resources/gpu_architectural_spec.md`) — same commit

- **§5.7 (line 869)**: rewrite the arbitration paragraph: banks are simple
  dual-port (1R1W); streamer owns the **read port** exclusively (registered
  grant + combinational acquire wire, unchanged discipline); `SHST` drains
  concurrently on the write port when `shared_mem_dual_port` is set; `SHLD`
  remains blocked; head-of-line FIFO ordering; grant waits only on in-flight
  loads; read-during-write to a streamed location is a software-managed
  hazard (undefined data, program responsibility).
- **§4.6.1 (line 467)** and **§2.4 (line 228)**: "owns the scratchpad
  exclusively" → "owns the scratchpad **read port** exclusively (see §5.7)".
- **§10 (line 1065)**: reword the exclusion — store-side starvation fix now
  implemented via dual-port SMEM; remaining future work is load-side
  (async global→SMEM writes / SHLD bypass).
- Config table: add `shared_mem_dual_port`.

### 4. Docs — same commit (trigger table)

- `resources/trace_and_perf_counters.md`: new `shared_mem_stores_during_stream`
  entry; reworded `tensor_stream_smem_blocked_cycles`.
- `resources/perf_sim_arch.md`: one-line touch-ups for
  `shared_memory_unit.*` / `tensor_unit.*` responsibilities if their file
  blurbs mention exclusivity.
- No new files, no structure changes → README/onboarding untouched.

### 5. Tests

- **Update** `sim/tests/test_smem_stream_arbitration.cpp:457-500` — the
  same-cycle-race regression test asserts `SHST` is blocked across the owned
  window. Run it with `shared_mem_dual_port = false` to keep exclusive-mode
  coverage, and add a dual-port sibling asserting a store *does* pop on the
  acquire cycle.
- **New cases** (same file or a new `test_smem_dual_port.cpp`):
  1. SHST issued mid-stream completes during the owned window (busy rises and
     falls while `current_smem_owned()` is true); stream completion time
     unchanged.
  2. SHLD issued mid-stream still waits for stream end (unchanged latency vs
     the existing line-181 test).
  3. SHLD at FIFO head blocks a following SHST during a stream (head-of-line).
  4. Bank-conflict-heavy SHST during a stream pays full
     `bram_latency + degree` occupancy and increments
     `shared_mem_bank_conflicts` (banking still modeled).
  5. Tensor grant is **not** delayed by an in-flight SHST but **is** delayed
     by an in-flight SHLD (`current_load_in_flight` precondition, both modes).
  6. `shared_mem_stores_during_stream` counts exactly the overlapped stores;
     zero when dual-port off.

### 6. Verification

- Build: `cmake -B build && cmake --build build -j8`.
- Full regression: `ctest --test-dir build` (includes `timing_naming_lint`
  for the new accessor and the signal-diagram snapshot — re-snapshot if the
  new cross-stage accessor shows up in the extractor).
- Benchmarks: `bash ./tests/run_workload_benchmarks.sh --build-dir build`,
  then `python3 tools/bench_compare.py --baseline <pre-change ref>` to
  quantify the win — `matmul_shared_cc` (tile-fill SHST overlapping TMMA
  streams) is the expected beneficiary; `gemv_cc`/`gemv_ragged_cc` should be
  neutral. Clear `tools/.bench_history.db` first if the tree is dirty
  (known dirty-cache collision).
- Sanity: confirm `shared_mem_stores_during_stream > 0` on matmul_shared and
  that cycle counts drop or hold; exclusive mode (`shared_mem_dual_port:
  false` in config JSON) reproduces baseline cycle counts exactly.

## One atomic commit

Implementation + spec + counter docs + tests together, per Documentation Sync
rules.
