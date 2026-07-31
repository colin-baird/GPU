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

### matmul_shared_cc re-tile: num_warps ∈ {1,2,3} general staging path + bench shape rejection
- **Date:** 2026-07-21
- **Commit:** (stage 2 of project-plans/archived/boldly-rebasing-heron.md)
- **What changed:** The 64×128 re-tile gives the kernel two staging paths: the line-aligned fast path (n_blocks==4, i.e. num_warps 4/8 — the benchmarked configs) and a general per-unit path for num_warps 1–3. The bench also gained shape/warp-count validation (accepts {1,2,3,4,8}, rejects 5–7; M % 32·m_bands, N % 32·n_blocks, K % 64).
- **Why untested:** deferred — the general path and the validation rejections were verified by hand (implementor ran nw=1/2/3 at legal shapes bit-exact, and confirmed the nw=5/6/7 rejection message), but no ctest-registered case exercises them; the registered bench runs the default 8-warp shape only.
- **Test priority:** medium

### gpt2_model.py weights-dependent subcommands
- **Date:** 2026-07-22
- **Commit:** (Phase 0 of project-plans/precious-tumbling-melody.md)
- **What changed:** New `tools/gpt2_model.py`: safetensors loader, BPE tokenizer, float reference forward, V3 fixed-point forward + quant study, artifact/golden emitter with round-trip gate.
- **Why untested:** partially covered — `gpt2_model_selftest` (CTest) exercises the quantize+forward paths on a synthetic no-weights config, and the weights-dependent subcommands (`check`/`quant`/`emit`/`verify-artifacts`, plus `decode` added 2026-07-23 for quietly-caching-heron Phase 0 — its pure trace/agreement helpers ARE selftest-covered) carry their own hard gates but require the real 550 MB checkpoint in `models/gpt2/`, which is never committed, so CI cannot run them. They were verified manually (all PASS, twice independently) on 2026-07-22 (`decode`: 2026-07-23, agent + orchestrator re-runs byte-identical). The tokenizer/loader/float-forward paths have no synthetic CTest coverage.
- **Test priority:** low (the weights-dependent gates re-run automatically whenever a developer with the checkpoint touches the tool; Phase 4's synthetic-small bench will add CI coverage of the recipe end-to-end)

## Skew-dip linker ASSERT (negative case)
- **Date:** 2026-07-22
- **What changed:** `gpu_kernel.ld.in` gained `ASSERT(__bss_end <= 0x03FC0000 - 7168, ...)` guarding the per-warp arena set-skew's worst-case dip (warp 7's arena extends 7 KB below the stack region into top-of-DMEM headroom).
- **Why untested:** the assert's *passing* side is exercised by every kernel link; the *failing* side (a kernel whose .bss grows into the reserved 7 KB) has no negative link test — CTest has no expect-link-failure harness. Priority low: the assert is declarative and fires loudly at build time.
- **Commit:** (stage A of project-plans/archived/evenly-lining-egret.md)


### Fused MM_WARP_SPEC variants lack standalone real-K CTests
- **Date:** 2026-07-26
- **Commit:** (stork Phase 2)
- **What changed:** matmul_fused_{plain,gelu,resid}_wspec ELFs are CI-gated only via the synthetic prefill chain (K=128) plus a scratchpad A/B harness at the real K=768 shapes (all outputs byte-identical to the default fused builds, not committed).
- **Why untested:** matmul_shared_cc_bench has no fused-mode path — a pre-existing gap shared with the egret fused-shadow variants; a fused-capable bench mode is a test-author item.
- **Test priority:** low (Phase 3 landed: `gpt2_prefill_cc_real` now runs the fused wspec ELFs at real K=768 by default when weights are present; the gap remains only for weightless CI checkouts)

### Tensor boundary trace: STALL stream / logical→real map has no targeted test
- **Date:** 2026-07-30
- **Commit:** (this change)
- **What changed:** The `--tensor-boundary-trace` capture's `STALL` record stream (one record per writeback-stall-frozen cycle, real time base) and the stall-idempotency mechanism (a frozen cycle's staged records are dropped in `begin_cycle()` and re-staged identically on the re-evaluation), including any `ANCHOR real != logical` case.
- **Why untested:** deferred — `sim/tests/test_tensor_boundary_trace.cpp` covers every logical-time stream against a committed golden plus schema-invariant assertions, but its fixture never produces a global writeback stall (that needs a co-scheduled load-gather vs fixed-latency writeback collision coincident with tensor activity — the `test_tensor_stall_coincidence.cpp` contention recipe — and keeping the golden's cycle numbers stable while inducing it is a separate fixture-design problem). The stream is exercised untargeted: workload dumps containing `STALL` records were byte-identical across repeated runs and `--jobs` in validation, and the stall-freeze path itself is pinned by the existing tensor stall-coincidence tests.
- **Test priority:** medium (load-bearing for Phase 1 replay — the comparator re-injects the recorded stall pattern; the Phase 1 harness work should either add the targeted case or subsume it via its mutation-check gate)

### RTL tensor_seq: SYNTH-PENDING at the cluster fit (no standalone probe by design)
- **Date:** 2026-07-31
- **Commit:** (this change)
- **What changed:** `rtl/core/tensor_seq.sv` — the tensor orchestrator's stream sequencer (beat-run generation, start scheduling, take rules, descriptor handoff). Tier 1 fully green (L0 lint/smoke, L1 directed + SVA + 10 mutants, L2 replay against all three captures, L3 lockstep).
- **Why untested:** the unit instantiates no storage and its only physical question is the cross-module combinational index leg into `tensor_stage`'s SELECT stage, which a standalone fit cannot measure — per the plan it folds into the `rtl-tensor-cluster` fit (oriole Phase 4). `SYNTH-PENDING` until that fit is harvested; note `tensor_stage`'s own P9 margin is thin (+0.067 ns), so the combined path is the watch item.
- **Test priority:** high (cluster fit is a Phase 4 gate, not optional)

### RTL tensor_array: DSP-headroom re-check owed when multiply unit/SFU land
- **Date:** 2026-07-30 (150 MHz waiver RESOLVED by MAC-pipeline adoption — closes the 2026-07-30 "150 MHz waived" item)
- **Commit:** (this change)
- **What changed:** The fit-proven 3-stage MAC pipeline (`prim_mult8_s_p2` DSP in/out registers + a fabric product re-register, `tensor_pe.sv`'s `prod_r_q`) is now the shipped mainline (`rtl/core/tensor_pe.sv`/`tensor_array.sv`; the former synthesis-only `array_pipe` probe is retired — P4 now fits the real unit directly). L4 fit confirmed on the shipped `tensor_array`: 112/112 DSP, 0 M10K, 8,576 ALMs, 26,138 registers, worst setup slack **+0.338 ns — 150 MHz CLOSED** at all four corners. `tensor_array/expected.json` now asserts `worst_setup_slack_ns >= 0`. Latency shifted to entry→commit 35 / tile completion S+51, matching spec §4.6.1 and the sim's `TensorUnit::compute_completion()` (both already realigned by commit ad56208); dataflow correctness re-verified by the same oracle TB (`rtl_tb_tensor_array_x0`/`xunique`) now driving the pipelined mainline directly.
- **Why untested:** one accepted-open item, user-owned: the fit is 112/112 — zero DSP headroom until the scalar multiply unit + SFU exist to pressure the fitter toward the proven 86-block floor; a combined fit must re-confirm then.
- **Test priority:** medium (re-check at multiply-unit/SFU bring-up)
