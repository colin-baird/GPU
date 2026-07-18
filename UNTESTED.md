# Untested Changes

Changes that passed regression but have not yet received targeted test coverage. Each entry should be removed once targeted tests are written and committed, or once the change is reverted.

## Format

```
### <short description>
- **Date:** YYYY-MM-DD
- **Commit:** <short hash>
- **What changed:** <brief description of the architectural/implementation change>
- **Why untested:** <"pending user decision" | "deferred" | other reason>
- **Test priority:** <high | medium | low>
```

## Entries

### Tensor-core orchestrator (TENSOR unit) — dedicated targeted tests pending
- **Date:** 2026-07-18
- **Commit:** (this change)
- **What changed:** The VDOT8→weight-stationary-tensor-core pivot's timing side — the `TensorUnit` orchestrator (FIFO + occupancy-modelled streamer/array + async per-warp counter-decrement), the scoreboard `outstanding_tensor` counter, the scheduler's tensor-FIFO occupancy gate / `TWAIT` gate / `TMEM_READ` interlock, and the SMEM-streamer ↔ `SharedMemoryUnit` ownership handshake. It passes the full regression suite (decoder, scoreboard, latency, integration, lint, signal-diagram snapshot) and its Phase-2 functional `test_tensor_memory`, but the four **dedicated** timing tests named in the plan are not yet written: `test_tensor_orchestrator.cpp` (FIFO order across warps, multi-outstanding counters, async decrement, §4.6.1 pinned constants — first-tile fill 33, back-to-back 16), `test_tensor_backpressure.cpp` (FIFO-full gate + in-flight accounting), `test_twait_interlock.cpp` (TWAIT threshold gate, TMEMRD auto-interlock, TWAIT+BARRIER handoff), `test_smem_stream_arbitration.cpp` (ownership handshake, in-flight drain, starvation window).
- **Why untested:** deferred — the interrupted phase brought the timing model to green against the existing regression suite; the four adversarial tensor test files are a scheduled follow-up task (test-authoring pass).
- **Test priority:** high

### BARRIER × writeback-stall-freeze interaction
- **Date:** 2026-05-31
- **Commit:** (this change)
- **What changed:** The all-warp `BARRIER` issue gate (`WarpScheduler::barrier_arrived_`, release/park/arrival logic). All barrier logic sits after the scheduler's writeback-stall early-return and rides the same gated `commit()`, so on a stalled cycle the barrier state must neither mutate nor latch (it freezes in lockstep and re-evaluates idempotently once the stall clears).
- **Why untested:** deferred — the freeze is asserted by a private `WritebackArbiter` Wire with no setter, and the `WarpScheduler` unit fixture wires no arbiter (no existing scheduler test exercises the freeze). The interaction is structurally guaranteed (the barrier code is unreachable on a frozen `evaluate()`, and `barrier_arrived_` is a plain `Reg` enrolled in `register_state`, so its commit gating is identical to every other scheduler register) and is exercised indirectly by the full-`TimingModel` barrier integration tests, but there is no *targeted* freeze-coincides-with-barrier case.
- **Test priority:** low
