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

### JOIN multi-merge drain × writeback-stall-freeze interaction
- **Date:** 2026-07-19
- **Commit:** (this change)
- **What changed:** The iterative JOIN multi-merge drain in `ALUUnit::evaluate()` (spec §2.6/§4.2): an N-entry `JOIN_MERGE` holds the ALU N−1 extra cycles via the `join_drain_remaining_`/`join_drain_warp_` countdown, deferring the shadow-clear to the final pop. The countdown's advance is gated on `!next_writeback_stall()` and its Regs commit UNCONDITIONALLY (ahead of the stall-gated `commit_all()`), so a writeback stall that coincides with the JOIN's first resolve cycle — or with any drain cycle — must freeze the drain in lockstep and fire `join_merges` / the shadow-clear exactly once.
- **Why untested:** deferred — no B5-analog targeted test exists (mirroring the BARRIER × writeback-stall gap above). A writeback stall requires a load-gather writeback colliding with a fixed-latency writeback (D2/B5), which the `RefTrace F5-multi` test (single-warp ragged loop, no loads) never produces, so its multi-merge drain is never held across a stall. The interaction is reasoned through in the `ALUUnit` member/evaluate comments (the arm rides the first non-repeat evaluation and commits unconditionally so a stalled first resolve cannot drop it; the advance is stall-gated so side effects fire once), and single-cycle-merge/branch dedup across a stall is covered by the existing B5-style reasoning, but the multi-cycle drain-across-stall case has no dedicated construction.
- **Test priority:** low

### `Stats::tensor_fifo_occupancy_histogram`
- **Date:** 2026-07-18
- **Commit:** (this change)
- **What changed:** Added the `tensor_fifo_occupancy_histogram` field promised by spec Appendix B.3 (`std::array<uint64_t, 17>`, occupancy 0..16). Incremented once per non-frozen cycle in `TensorUnit::commit()` (bucket = `fifo_.current_size()`, clamped into the last bucket), and wired into `Stats::report`/`Stats::report_json`.
- **Why untested:** partially covered — `test_tensor_mixed_contention.cpp` asserts the histogram's upper bound (zero cycles recorded above `tensor_fifo_depth`, checked exhaustively for both depth 2 and 16 across ~4.6k-cycle storms), so gross miscounting or over-depth sampling now fails a test. Still open: no test asserts individual bucket VALUES against a hand-derived occupancy trace.
- **Test priority:** low
