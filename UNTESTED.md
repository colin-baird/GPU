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

### RTL SMEM successor datapath (butterfly_net / smem_route_detect / smem_serial_drain / smem_unit / smem_bank_array / tensor_smem_cluster): prototype at L0 + smoke, no fit
- **Date:** 2026-08-02
- **Commit:** (this change)
- **What changed:** The scratchpad's SIMT datapath is rebuilt around a **fixed bank→slot mapping**. New: `rtl/common/butterfly_net.sv` (a generic 5-stage 2:1 routing network, parameterized on payload width, merge semantics and `PIPE_MASK` pipeline cuts), `rtl/core/smem_route_detect.sv` (the per-bit XOR/force routability verdict + network controls, computed at the FIFO's input and carried on the queued record) and `rtl/core/smem_serial_drain.sv` (one word-serial election as two combinational halves — a GATHER naming the leader word and a SERVE naming the lanes carrying the consumer's REGISTERED copy of it; the highest-lane store winner is elected a rank later, in `smem_unit`). Reworked: `smem_unit` (fast path = one bank cycle through the two butterflies; slow path = the same datapath run serially, one distinct word per two-cycle election; occupancy `shared_mem_bram_latency_cycles + n` with **four** service counts — fast store 1, fast load 2, slow store `2W + 2`, slow load `2W + 3` — because an election is split across two cycles, the slow path's result passes through two registered delivery ranks before it touches the banks, and BOTH butterflies carry `PIPE_MASK` register rows (write 2, read 1); new `ENG_WRITE_CLIENT` parameter putting the copy engine on the write network as a client), `smem_bank_array` (read side now ONE shared row + per-bank enables; write side unchanged at a row per bank), `smem_pkg` (verdict/control types, the 41-bit write record; the FIFO record is the bare 2,089-bit entry, the verdict travelling beside the queue in `smem_unit`'s 4-slot verdict sidecar). Deleted: `smem_conflict_drain.sv` and the shared 32:1 crossbar. `tensor_smem_cluster` re-plumbs its engine edge to the client shape.
- **Why untested:** **This is a prototype-for-fit phase, by agreement.** Verification scope is deliberately L0 + one smoke TB per module: `rtl_lint_*` / `rtl_yosys_smoke_*` for every affected top (including both `ENG_WRITE_CLIENT` values via the probe), plus `tb/butterfly_net/`, `tb/smem_route_detect/` (gated against the sim's `smem_fixed_mapping_fast_path()`), `tb/smem_serial_drain/` (gated against `smem_distinct_word_count()`), a reworked `tb/smem_unit/` smoke suite and the updated `tb/smem_bank_array/`. **What is NOT here:** the scratchpad's SVA pairs (`smem_unit_sva`, `smem_conflict_drain_sva` — deleted with the datapath they described), its mutation gates, its L3 lockstep round (`lockstep_smem_unit.cpp` — deleted), and the SIMT-face L2 replay (still deferred to LD/ST bring-up regardless). The tensor-facing rungs are untouched and green: the composed `tb/tensor_smem_cluster/` L1 suite and `replay_tensor_smem_cluster` over all three captures both run against the new datapath.
- **SYNTH-PENDING (round 5: the P13b re-probe):** four rounds are harvested (`rtl/synth/probes/results/rtl-smem-p13{a,b}/`). **Round 1:** both variants **place and route cleanly** — the P11 routability failure mode is gone — at 12,756 / 12,097 ALM (P13a / P13b: the shared write network is 659 ALM cheaper, confirming the client form), `m10k == 32` held and the FIFO stayed in flops; but **timing failed** at −15.2 / −16.3 ns, every reported failing pair in one family: the slow-path election cone (`residual_q`/`pend_word_q` → serial-drain election → write network → bank write ports, ~22 ns asked of one cycle). The registered delivery stage was the adopted fix. **Round 2 (P13b, 12,295 ALM / 13,919 regs):** slack **−6.76 ns** — the election cone came off the bank path. **Round 3 (P13b, 12,058 ALM / 16,782 regs / 32 M10K / 0 DSP): slack −4.68 ns.** The write network's SEGMENTS now CLOSE — the two `PIPE_MASK` rows did their job — and the remaining failing families are three, all of them source cones rather than the network itself: (a) the election serve loop `residual_q`/`pend_word_q` → `residual_q` at ~10.7 ns (leader priority select → 30-bit leader-word gather → 32 × 30-bit compares → serve → residual update); (b) the read capture `bank_rd_data_q` → `res_data_q` at ~10 ns, five routed mux hops from the 32 M10K columns; (c) the issue-enable fans `residual_q` → bank read port / write-net cut registers, ~9.7–9.9 ns of source cone, dominated by the 32-input `|residual_q` fold feeding all 32 records. **Round 4** answered those, one response per family: (a) the election SPLIT ACROSS TWO CYCLES, the leader word registered between `smem_serial_drain`'s gather and serve halves; (b) ONE `PIPE_MASK` cut in the read butterfly (after stage 2) with an alignment rank behind the capture stage; (c) the two direction-selected fast bits and a `just_popped_q` qualifier POP-REGISTERED, so no bank port or network input reads the residual fold. **Round 4 (P13b, 11,947 ALM / 17,768 regs / 32 M10K / 0 DSP): slack −1.634 ns** — a 3 ns recovery, and the shape of the remaining failures changed. The worst family (~8.1 ns) is now the **DETECTOR VERDICT CONE**: active-mask / lane-address bits → `smem_route_detect`'s disagreement folds → the verdict field of the FIFO record's registers, i.e. one push-cycle cone whose endpoint is spread across the 4 × 2,109 b queue array. The second tier (−0.78 .. −0.92) is high-fanout pop-cone terms into the 1,024 `res_data_q` registers plus routing-dominated slices around the two network cuts; the −0.84 on the E1 gather (`residual_q` → `lw_word_q`) is expected to close under reduced pressure and was left alone. **Round 5 is the shape now shipped**, and it is structural plus microsurgery: (a) the **verdict SIDECAR** — the FIFO record reverts to the bare `smem_fifo_entry_t` and the detector registers its verdict into a 4-slot × 20 b bank of `smem_route_ctrl_t` addressed by mirror push/pop pointers, so the fold's endpoint is twenty flops the fitter can place beside it; its per-slot ready bit trails the verdict by a cycle and gates the pop; (b) `res_data_q` is cleared on the pop-registered `just_popped_q` rather than on `fifo_pop`, taking the pop cone's fan-in off 1,024 register enables. P12 (the composed cluster fit) stays on hold behind the gate.
- **The accepted load +1, and the lever held in reserve:** the read-network cut costs one cycle on EVERY scratchpad load, fast and slow, which is a user-accepted cost taken to close timing. Sim-projected impact (from the sim experiment, not measured on hardware): GPT-2 prefill **+5.26%**, softmax **+8.4%**. The registered recovery lever is **back-to-back pops** — allowing two accesses in flight so a successor's service overlaps its predecessor's capture tail, which would reduce the cost to the latency-only term rather than a full extra cycle of occupancy per load. Not implemented; it is a second in-flight slot plus the ordering rules that go with it, and it is worth doing only once the fit gate passes.
- **Spec (updated 2026-08-02):** `gpu_architectural_spec.md` §5.7 now specifies the **phased fixed bank→slot service** as the architectural model, at the new **16-bank default** (`WARP_SIZE / banks` = 2 lane phases, low phase first; per-bit XOR/force family with per-phase row-uniform loads; word-serial drain otherwise; the highest-merged-lane store winner is now spec text, with the low-phase-first order carrying it across phases). The sim's `shared_mem_fixed_mapping` charge is **default-on** with the idealized phased costs — fast = `WARP_SIZE / banks` service cycles, slow = `W` distinct words — and `TMEMLD`'s burst and the tensor fill length are geometry-derived. **This RTL remains the 32-bank prototype**, and its round-5 pipeline terms are still registered small-divergences against the idealized charge: the two-cycle election and two delivery ranks (slow `2W + 2` store / `2W + 3` load vs. the sim's `W`), the read-network cut (fast load `+1`), and the **FIFO-admission +1** (a head poppable at push + 2 because the verdict sidecar's ready bit trails its verdict by a cycle — the divergence most likely to disappear on its own: the detector is drawn to migrate into the AGEN stage at LD/ST bring-up). The narrowed 16-bank RTL rebuild re-derives those terms (the halved fan cones are expected to need fewer cuts), and the post-convergence realignment folds whatever survives into the sole charge model. Until then the RTL replay capture fixtures pin `GPU_SIM_SHARED_MEM_BANKS=32` in their environment, so tier 1 keeps comparing the shipped RTL against a same-geometry sim.
- **Test priority:** high — the full ladder rebuild (L1 SVA + mutation, L3 lockstep, recaptured L2) is the first work item after a GO.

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

### Tensor realignment pass: mutant copies regenerated — realignment complete
- **Date:** 2026-08-01
- **Commit:** (this change)
- **What changed:** The timing model adopted the four RTL-true schedule terms the cluster timing campaign produced (divergences D2–D5, `resources/project_status.md` § RTL Bring-Up Status): a move's write-present and completion at `S+2` (`kMoveCompletionOffset`) split from the `S+1` chain point the next op's order bound reads (`kMoveChainOffset`, matching `tensor_seq`'s `comp_cnt_q` hold on a move commit), the array's beat-bus input register (`tensor_array_input_stage_depth`, so `tmma_completion_offset()` = S+55), the fill decide/act split (reads at decide+1..decide+4, the SMEM grant window extended to span the decide cycle), and the 3-deep staging read-out (`tensor_stage_readout_depth`, mirrored as the residency lookahead's clamp). Spec §4.6.1/§5.7, `timing_reference_traces.md` Group E, `perf_sim_arch.md` and `trace_and_perf_counters.md` are updated in the same changeset, and `sim/tests/data/tensor_boundary_golden.trace` is regenerated.
  **RTL-harness half (2026-08-01).** Every harness layer is re-derived from the
  shipped RTL's module headers and the spec, and **every compensation shim is
  deleted**: `propagate_rtl_schedule()` and `kArrayInStage` (replay_schedule),
  the drain replay's `g_move_write_present_shift`, the cluster replay's and
  cluster lockstep's `g_move_completion_shift`, and the six
  `--mutate=no-move-shift` CTest arms that mutated them. Replay timing now comes
  from the capture verbatim. The layers retargeted: the four C++ contract models
  (`tensor_stage_model.h` rewritten for the decide/act fill, the write-side §2.2
  normalization and the 3-stage keyless read-out; `tensor_seq_model.h`
  `rd_lead` 3 / `tmma_lat` 55; `tensor_drain_model.h` `array_lat` 36,
  `tmma_lat` 55, `P = S-(RD_LEAD-1)`, drive at `P+1+lookahead+i+L`), their
  scenario suites, `tb_tensor_array.cpp` (`kLat` 36), the bound SVA
  (`tensor_stage_sva` fill shadow now staged through `sh_go_q` with the
  residency countdown loaded at `FILL_LEN` and a 3-deep read-out shadow;
  `tensor_array_sva` re-anchored on the PORT valids with `LAT` 36), the seven
  replays, and the seven locksteps.
- **Why untested:** the SIM half is fully covered — every pinned expectation in `test_tensor_orchestrator.cpp`, `test_timing_components.cpp`, `test_smem_stream_arbitration.cpp`, `test_tensor_stage_buffer.cpp`, `test_tmem_parity_gate.cpp`, `test_reference_traces.cpp` and `test_tensor_boundary_trace.cpp` was re-derived and the whole non-RTL suite is green, including every GPT-2 bit-exact gate. The RTL half was covered next (213 green / 3 red at that point), leaving the **mutant copies** under `rtl/tb/*/mutants/` as the last stale layer.

  **Update 2026-08-01 — mutant half resolved; this entry's untested claim is
  discharged.** All four copies are regenerated from the current
  `rtl/core/<unit>.sv` and the mutation sets re-chosen against the shipped
  microarchitecture: `tensor_cmd_fe` 5 arms (unchanged — the unit did not move),
  `tensor_stage` 13 (was 8), `tensor_seq` 14 (was 10), `tensor_drain` 12
  (unchanged in count, re-derived onto `LEAD_D = ARRAY_LAT`). Added arms cover
  the campaign's new load-bearing clauses: the fill decide/act split on both its
  address-port and its admission side, the write-side §2.2 key staging, the
  INDEX CAPTURE register, the ownership request's start-cursor qualifier, the
  three-cycle commit lead, the move commit gate, the descriptor cycle
  `P = commit + 1`, and the move chain point `S + 1` (the D2 resolution). Every
  arm is verified: each named scenario FAILS through `expect_tb_failure.sh` and
  all four mutant baselines PASS. The whole `^rtl_` sweep is **229/229 green**
  (was 216 with 3 red), L0 40/40, both `--x-assign` modes identical.

  A new mechanical gate, `rtl_mutant_drift_<unit>` (`rtl/tb/mutant_drift_guard.py`),
  now makes staleness self-reporting: it collapses each copy's `ifdef MUT_*`
  constructs to their `else` arms and diffs the result against the unit
  character for character, so the next campaign that edits a unit without
  regenerating its copy goes red instead of leaving vacuous gates. Proven by
  deliberate break — a one-line comment added to `rtl/core/tensor_drain.sv`
  turns the gate red with a diff naming the line; reverted.

  **Coverage hole reported, not covered:** `tensor_seq`'s `start_gap` output has
  no L1 observer at all (the seq TB neither samples nor models it), and
  `tensor_stage`'s emulated sequencer asserts its `start_gap` input for the
  single take cycle only, never for a multi-cycle commit lead with a TMEMLD
  behind it. A mutation that DROPS the `!start_gap` qualifier from the ownership
  request's TMEMLD clause therefore passes every stage scenario, so no such arm
  is registered; `MUT_REQ_START_GAP_INVERTED` pins the term's presence and
  polarity instead. Closing it needs a seq-side observer for `start_gap` and a
  stage-side driver that holds it across a lead — scenario-suite work, for the
  test-author round rather than the mutant round.
- **Test priority:** resolved for the mutant half; the residual `start_gap` L1
  scenario gap above is medium (covered at L2/L3 by the cluster replay and the
  lockstep against the sim's own `TensorUnit`)

### RTL tensor_seq: cluster fit harvested; verification realignment deferred

**Update 2026-07-31:** the `rtl-tensor-cluster` fit is harvested — the index leg was the dominant family at −0.924 ns and the INDEX CAPTURE stage (`TENSOR_RD_LEAD` 3) eliminated it; the cluster is gated at 133 MHz (150 MHz residual = the global stall broadcast). The physical question this entry deferred is answered; what remains is the realignment-pass work shared with the entries below.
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

### A-operand reuse removed from the SMEM streamer — fit re-confirmed; RTL directed coverage deferred
- **Date:** 2026-07-31 (re-fit harvested 2026-08-01: −0.666 ns at the 150 MHz overconstraint, gate assertion green with 0.167 ns margin, resources exactly as pinned — the SYNTH-PENDING half of this entry is resolved)
- **Commit:** `b202585`
- **What changed:** The staging buffer's activation-refetch skip is gone end to end. `rtl/core/tensor_stage.sv` loses the `A_REUSE` parameter, the `a_res_valid_q`/`a_res_base_q`/`a_res_slot_q` residency registers, `a_hit`, `fill_reuse_q` and every reuse leg; the fill is always `FILL_READS = 2*FETCH_PER_TILE` reads (B rows then A rows, ascending), the lookahead has one compile-time lead index, and the read-out window guard shrinks to two scalar checks. The separately pointered activation store collapsed onto the pair-slot pointer (`str_a_slot` is unchanged as a port and now carries the pair slot). `tensor_core_cluster.sv`, `synth/probes/tensor_cluster/`, `formal/tensor_stage_{sva,bind}.sv` and the mutant copy carry the parameter removal. Sim side: `buffered_a_`/`BufferedTile`, `FillEntry::a_reused`, `FillRecord::a_reused`, the `tensor_stage_a_reuse` `SimConfig` knob and the `tensor_stage_a_reuse_hits`/`_misses` `Stats` counters are deleted.
- **Why untested:** two open items. **(a) SYNTH-PENDING:** the removal deletes an address comparator, three residency registers and a round-robin pointer from `tensor_stage`, so the harvested P10 cluster fit's resource equalities and −0.661 ns slack are stale until the next `rtl-tensor-cluster` fit confirms them (`fpga_resource_budget.md`'s P10 row carries the same flag). **(b) RTL directed coverage deferred:** three L1 mutation arms and two directed scenarios were deleted outright because the behavior they discriminated no longer exists. `REUSE_FETCHES_A` mutated the skip itself. `NO_KEY_FORWARD` and `NO_BYPASS` mutated the read-during-write forwarding path and its §2.2 key forward, whose ONLY observable window was a reuse fill's beat-0 index cycle — with every fill four reads long, no operand beat is ever muxed while its row is still on the SMEM return bus, so both mutants now pass the scenario and their expect-fail arms would report red for a defect that has become unobservable by construction (the shipped unit has carried no bypass since the read-out went three-deep). The surviving scenario was renamed `scenario_read_out_tightest_lead` — it still pins that a weight run begun on the first `str_ready_next3` cycle returns every row, which is the claim that outlives the bypass. The remaining RTL harnesses were only carried through mechanically — they are part of the standing red set awaiting the single realignment pass, so no RTL test currently asserts the always-refetch behavior. Sim-side coverage IS in place: `sim/tests/test_tensor_stage_buffer.cpp` pins `fetch_cycles == 4 × fills` including a repeated-`a_base` pair, `test_smem_stream_arbitration.cpp` pins the grant window equal for repeated and distinct bases, and the `test_tensor_boundary_trace.cpp` golden records both back-to-back same-`a_base` fills at their full four reads.
- **Test priority:** high (the cluster refit is the gate; the RTL directed case lands with the realignment pass)

  **Update 2026-08-01 — clause (b) resolved.** The realignment pass re-derived the always-refetch behavior into the RTL harnesses: `tensor_stage_model.h`'s fill length is the compile-time `fill_reads()` with no residency compare, `scenario_fill_read_order` (renamed from `..._cold`, which was meaningless once reuse went) pins the four-read B-then-A walk from `decide + 1`, and `scenario_start_gate`'s second arm re-runs the whole gate window on a fill whose activation base repeats the previous one's. The read-out has no bypass and the model carries none.

### RTL tensor_stage: fill decide/act pipeline + §2.2 key replication — fit confirmed; realignment deferred

**Update 2026-07-31:** clause (a) is resolved — the refit shows the `head_data_q -> w_rd_sel_q` admission family GONE (was −1.63 ns) and the key-broadcast family reduced −0.99 → −0.28 ns; final cluster fit −0.661 ns at 150 MHz / gated 133 MHz. Clause (b) remains.
- **Date:** 2026-07-31
- **Commit:** (this change)
- **What changed:** `rtl/core/tensor_stage.sv` — two timing-closure changes aimed at the two violating families of the cluster fit. (1) The fill decision is split from its action: the whole admission cone resolves at cycle k into `fill_go_q` plus the fill descriptor, and the first scratchpad read, its address and the read-out bypass compare all happen at k+1 off registers alone. Admission timing (`seq_take`, the admit push, the `str_*` view, the TMEMLD block, back-to-back fill spacing) is unchanged; every fill read, `slot_ready_q`, the readiness lookahead and any residency-bound tile start move by exactly one cycle. (2) The §2.2 crossbar key is replicated one copy per crossbar output chunk under a Quartus `DONT_MERGE_REGISTER` attribute, with the original kept for the read-side bypass XOR.
- **Why untested:** two open items. **(a) SYNTH-PENDING:** the whole point of the change is slack in the `rtl-tensor-cluster` fit, and nothing is physically true until that fit says so — the cluster refit must confirm the `head_data_q -> w_rd_sel_q` family and the `fill_wr_key_q -> wbuf_q/abuf_q` family both clear, and that the +24 replicated key registers cost nothing that matters. **(b) Verification realignment deferred:** the directed TBs (`rtl_tb_tensor_stage*`), the bound SVA's fill shadow (`p_fill_read_addr` and its family, which model the fill read as landing on the admit cycle), the L2 replays (`rtl_replay_tensor_{stage,seq,cluster}`, whose expectations come from the timing model's own fill cycles) and the lockstep cosim all pin the undivided fill timing and are red on the one-cycle offset alone. Retargeting them — and deciding how the harnesses carry the term — is a single realignment pass held until the fit result is in, so the tree does not pay for a shim it may not keep. Interim evidence that the red set is a shift and not a break: all 22 directed-TB failures carry one identical signature (on the fill's decide cycle the expected `rd=1@<b_base>` is absent while `take`, `req`, the `str_*` view, the slot allocation and the ready flags are bit-identical), and a boundary observation of two back-to-back TMMAs shows both admits on their original cycles, all six fill reads at decide+1 in the pinned order with the correct addresses, `str_ready` at decide+fetch+1, and the grant released one cycle after the last read.
- **Test priority:** high (the cluster fit is the gate this change exists for; the realignment pass follows it)

  **Update 2026-08-01 — clause (b) resolved.** The decide/act split is now the harnesses' own shape: `tensor_stage_model.h` carries `fill_go_`, the SVA fill shadow carries `sh_go_q` (so `p_fill_read_addr` and `p_no_stray_read` state that the decide cycle drives NO address), the residency countdown loads `FILL_LEN` at the decide cycle, and the stage/seq/cluster replays reconstruct a TMMA's admit cycle as `first fill read - 1`.

### RTL tensor orchestrator: registered index leg / `TENSOR_RD_LEAD` 3 — fit confirmed; realignment deferred

**Update 2026-07-31:** clause (a) is resolved — the refit shows the index round-trip family (worst −0.924 ns) eliminated; no design cone remains in the violators (the residual is the global stall CE broadcast plus two sub-0.3 ns fanout tails). Cluster gated 133 MHz under the 150 MHz overconstraint: a control fit at a relaxed 7.5 ns constraint regressed to ~7.79 ns achieved (the fitter converges just-short of any target), so the gate is encoded as a slack floor against the 6.667 ns constraint — `worst_setup_slack_ns ≥ −0.833` — which the harvested fit passes (−0.661, 0.17 ns margin; assertion run green). Clause (b) remains.
- **Date:** 2026-07-31
- **Commit:** (this change)
- **What changed:** The staging read-out is three stages instead of two and the sequencer leads by three. `rtl/core/tensor_pkg.sv` `TENSOR_RD_LEAD` 2 -> 3. `rtl/core/tensor_stage.sv` gains an **INDEX CAPTURE** register on the read port's enable/slot/row, so `w_rd_*`/`a_rd_*` have no combinational consumer other than those flops and the SELECT decode starts from registers on both sides; the readiness lookahead becomes `str_ready_next3`, asserting from fill read index `fill_last_idx - (RD_LEAD - 1)` clamped at 0. The **read-during-write bypass is DELETED** — the deeper read-out slides a reuse fill's start off the one bus-only cycle it served, so every window is now a flop read (two margins exactly 0). That removes 8 x 128-bit AND-OR terms, the 3-bit key XOR and the read-side key copy from the `w_rd_sel_q`/`w_rd_byp_q` endpoint the fit was failing on. An **elaboration-time guard** re-derives the window arithmetic from the elaborated parameters and fails the build if any beat would again be muxed on a bus-only cycle; it is an instance of a deliberately undeclared module (`tensor_stage_read_out_window_requires_bypass`), the only static-assert idiom that is legal on all three frontends when untaken and fatal on both authorities when taken. `rtl/core/tensor_seq.sv`: commit at `S - 3`, an `RD_LEAD`-deep take shift register, cadence/completion countdown loads derived as `DIM + RD_LEAD - 1` / `L_TMMA + RD_LEAD - 1`, TMEMZ residual-lead clamp range 0..3, `start_gap` one cycle wider at the take end. `rtl/core/tensor_drain.sv`: lead-pipe depth `LEAD_D` `ARRAY_LAT - 1` -> `ARRAY_LAT`, compensating the descriptor cycle P moving from `S-1` to `S-2` so every TMEM-facing event keeps its absolute cycle. `tensor_core_cluster.sv` and `synth/probes/tensor_stage/` carry the port rename; the array->TMEM alignment identity is re-derived and unchanged. **Array-facing timing relative to a start S is identical**, verified beat by beat.
- **Why untested:** two open items. **(a) SYNTH-PENDING:** the change exists to clear the P10 cluster fit's violating family (`tensor_seq` counters -> `tensor_stage.w_rd_sel_q`/`w_rd_byp_q`, −1.128 ns at 150 MHz / −0.337 ns at 133 MHz). Nothing is physically true until a refit says so; the refit must confirm that family clears and that the deeper read-out did not move the worst path elsewhere. Quartus Analysis & Elaboration on `tensor_stage` at the new shape passes on the worker (0 errors), so L0 is green on the physical frontend too; the FIT is what remains. **(b) Verification realignment deferred:** the directed TBs, bound SVA, L2 replays and lockstep cosim all hardcode a two-cycle read-out (the C++ models carry their own `RD_LEAD = 2`; the SVA bind files named `str_ready_next2`), so those targets are red — the port rename has since been carried through the harnesses, binds and mutant copies, so they build and fail at runtime on their stale cycle arithmetic rather than breaking the build. All 40 L0 gates plus `no_plan_refs_lint` pass. The two `mutants/*_mut.sv` copies carry the renamed port but are otherwise **stale copies of the pre-change logic**, and since they read `tensor_pkg::TENSOR_RD_LEAD` their baselines are red too — their result no longer speaks for the shipped units either way. This all joins the same single realignment pass already deferred for the fill decide/act split. Interim evidence that the red set is a shift and not a break, taken from an out-of-tree build that aliases the port name back: `rtl_tb_tensor_seq_x0` fails 26 of 32 cases with ONE signature (`obs.str_take == want.str_take`, the DUT take one cycle later than the harness's `RD_LEAD = 2` arithmetic wants) and no SVA firing, no X, no hang; `rtl_tb_tensor_stage_x0` fails 22 of 26 — the SAME 22 with the SAME pre-existing decide/act signature, i.e. this change adds no new stage failure (the readiness change is masked, since every scenario aborts at the earlier decide-cycle mismatch). A cluster boundary probe over three TMMAs, a TMEMZ at residual lead 3, a TMEMZ at residual lead 0 and a TMEMLD confirms every hand-derived cycle: W beat 0 at S, A beat 0 at S+1, the 16-cycle back-to-back cadence, descriptors at S-2, accumulate reads at S+1+i+L, completions at S+55, the TMEMLD burst still bound to its own S, and 48/48 weight beats plus 48/48 activation beats byte-exact against the §2.2-swizzled golden — including both exact-zero-margin cases, the cold A-lo beat and the reuse B-lo beat that WAS the bypass at read-out depth 2.
- **Test priority:** high (the cluster refit is the gate this change exists for; the realignment pass follows it)

  **Update 2026-08-01 — clause (b) resolved for everything but the mutants.** `RD_LEAD = 3` is carried by every harness layer (`tensor_seq_tb::Params::rd_lead`, `tensor_drain_tb::kRdLead`, the replays' own `RD_LEAD`, the SVA's `tensor_pkg::TENSOR_RD_LEAD`), the descriptor cycle is stated as `P = S - (RD_LEAD - 1)` everywhere it appears, and the drain's drive offset is stated as `1 + parity_lookahead` so the `S + 1 + i + L` accumulate identity is RD_LEAD-invariant by construction. The two `mutants/*_mut.sv` copies are still stale and their baselines still red.

### RTL tensor_array: 20-bit in-array partial sum — fit confirmed; realignment deferred

**Update 2026-07-31:** clause (a) is resolved — the cluster refit measured 36,027 regs / 15,559 ALM (−3,600 / −1,237 vs the pre-narrowing fit) at unchanged 54 M10K / 112 DSP. Clause (b) remains.
- **Date:** 2026-07-31
- **Commit:** (this change)
- **What changed:** the array's partial-sum datapath narrows from 32 to `TENSOR_ARRAY_PSUM_W = 2*ACT_W + clog2(DIM) = 20` bits, sign-extended to INT32 at the array exit. `rtl/core/tensor_pkg.sv` adds `TENSOR_ARRAY_PSUM_W` / `TENSOR_ARRAY_OUT_ROW_BITS` (320) with the bound derivation; `tensor_pe.sv` narrows the psum ports and the accumulate adder (the product stays 16 bits and is sign-extended into it); `tensor_array.sv` narrows the north injection, the 256 PE psum columns, the de-skew triangle, the output capture and `out_row_data_q`; `tensor_core_cluster.sv` sign-extends each of the 16 lanes to INT32 as pure wiring at the array -> `tensor_mem` edge. `tensor_mem` and the INT32 TMEM contract are untouched. The narrowing is bit-exact: the array emits the raw tile, so every psum is bounded by `DIM * 16384 = 2^18`.
- **Why untested:** two open items. **(a) SYNTH-PENDING:** the expected ~4.7 K fewer registers, ~1.5 K fewer carry-chain ALMs and the slack the shorter carry chain should return are geometry arithmetic (`fpga_resource_budget.md`); only the owed `rtl-tensor-cluster` / P4 refit makes them physically true. DSP and M10K are predicted unchanged, so `tensor_array/expected.json` stands as written. **(b) Verification realignment deferred:** the array's harnesses read the output row as 16 INT32 words and the bound SVA declared `out_row_data_q` at 512 bits. The width has since been carried through — the SVA takes `TENSOR_ARRAY_OUT_ROW_BITS`, and the three array harnesses unpack 20-bit lanes and sign-extend (the shared `rtl_replay::unpack_array_out_row()`, duplicated locally in the standalone unit TB) — so the whole tree builds again and the three `rtl_replay_tensor_array_*` scenarios are green, confirming the values end to end. This joins the same single realignment pass already deferred above.

  **The realignment pass's red set is empty** as of the mutant-regeneration
  round: the whole `^rtl_` sweep is 229/229 green (the three stale mutant
  baselines that were its last red entries are regenerated — see the tensor
  realignment entry above), no build or link failure, no crash, no
  `--x-assign 0` vs `unique` behavioural difference, L0 40/40. Interim evidence that the
  array's values are unchanged by the 20-bit narrowing: a standalone Verilator
  probe drives whole tiles through the array, sign-extends the 20-bit lanes and
  compares all 256 outputs against the sim oracle `execute_tmma_tile()` — four
  random tile pairs, the all-(−128)·(−128) corner (every lane +262,144, the value
  signed 19 bits cannot hold), the all-(−128)·(+127) corner (every lane −260,096)
  and an alternating-extreme tile that puts both saturating ends in adjacent
  packed lanes — all bit-exact, 0 mismatches. The three
  `rtl_replay_tensor_array_*` scenarios and both `rtl_lockstep_tensor_array_*`
  arms now confirm the same end to end over the workload corpus.
- **Test priority:** high (the cluster refit is the gate; the harness realignment follows it)
