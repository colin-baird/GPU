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

### BARRIER × writeback-stall-freeze interaction
- **Date:** 2026-05-31
- **Commit:** (this change)
- **What changed:** The all-warp `BARRIER` issue gate (`WarpScheduler::barrier_arrived_`, release/park/arrival logic). All barrier logic sits after the scheduler's writeback-stall early-return and rides the same gated `commit()`, so on a stalled cycle the barrier state must neither mutate nor latch (it freezes in lockstep and re-evaluates idempotently once the stall clears).
- **Why untested:** deferred — the freeze is asserted by a private `WritebackArbiter` Wire with no setter, and the `WarpScheduler` unit fixture wires no arbiter (no existing scheduler test exercises the freeze). The interaction is structurally guaranteed (the barrier code is unreachable on a frozen `evaluate()`, and `barrier_arrived_` is a plain `Reg` enrolled in `register_state`, so its commit gating is identical to every other scheduler register) and is exercised indirectly by the full-`TimingModel` barrier integration tests, but there is no *targeted* freeze-coincides-with-barrier case.
- **Test priority:** low

### `Stats::tensor_fifo_occupancy_histogram`
- **Date:** 2026-07-18
- **Commit:** (this change)
- **What changed:** Added the `tensor_fifo_occupancy_histogram` field promised by spec Appendix B.3 (`std::array<uint64_t, 17>`, occupancy 0..16). Incremented once per non-frozen cycle in `TensorUnit::commit()` (bucket = `fifo_.current_size()`, clamped into the last bucket), and wired into `Stats::report`/`Stats::report_json`.
- **Why untested:** every existing tensor test exercises `TensorUnit::commit()` and therefore increments this histogram as a side effect (so a regression that removed the increment entirely, or made it fire on a frozen re-evaluation, would likely surface as an unrelated-looking discrepancy elsewhere), but no test asserts the histogram's bucket VALUES directly against a hand-derived occupancy trace. Implemented by the implementation agent, which does not author tests; left for the test-authoring pass.
- **Test priority:** low
