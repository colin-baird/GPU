# Registered Writeback Stall — Implementation Plan

**Status:** APPROVED FOR IMPLEMENTATION 2026-08-24 (owner review done; §7 records the three decisions). Supersedes the 2026-08-24
design draft that previously occupied this file (its §1 motivation and edge inventory are
carried forward below, with every row re-verified by a read-only investigation pass on
2026-08-24; where the draft was wrong the correction is stated in place).

**The decision being implemented:** convert §4.7's combinational-backward writeback stall into a
**registered** stall consumed one cycle later by the entire freeze domain, with a one-rank skid at
each fixed-latency unit's writeback face. Spec-documented schedule change, sim + RTL co-change,
one atomic commit. Authorized by the project owner 2026-08-24 after the first whole-SM fit.

**Why (carried from the draft, still the case):** the P48 whole-SM fit (`rtl-sm-top-a9`) placed but
could not route with `wb_stall` (21,013 endpoints) on general fabric; promoting it to a global
routed it, and every one of the 100 worst paths (TNS −834K) is the one family exec-unit completion
→ `wb_stall` → `reconv_stack` resolve → redirect → decode compare → fetch pick → `im_raddr`. The
copy-engine (P30 −0.65 floor) and tensor-cluster (133 MHz gate) campaigns both named the stall
broadcast as their residual. A combinational cone cannot be register-duplicated; a registered
stall can.

---

## 0. Decisions (settled by the investigation; objections welcome at review)

| # | Decision | One-line rationale |
|---|---|---|
| D1 | The stall equation is **unchanged**; only its consumption moves one edge later. `wb_stall_q(w) = s(w−1)` where `s = ldst_present && (fixed_present ∨ div_due)` over the *selected* faces (D3). | No "stay frozen while LDST holds" term is needed: while an LDST holds the port a due is necessarily still pending, so `s` re-asserts by itself. |
| D2 | **One register stage, replicated, never re-registered.** The arbiter emits `STALL_REPL` `dont_merge` copies of one flop whose D-inputs share the combinational `s`. Any consumer taking a *second* rank would be a two-cycle lag and break the depth-2 bound. | How `s` reaches the replicas (fabric vs. a global) is a QSF-level routing choice made at fit time, not an RTL decision (owner, 2026-08-24). |
| D3 | **Skid = a second rank `fxs_*_q` ← `fx_*_q` on every unfrozen edge; each unit presents `fxs_*_q` while `wb_stall_q=1` and `fx_*_q` while it is 0 on one selected face (`fx_*`).** (The select sits at the source: the arbiter-side form put three extra 1,024-bit arms into the GPRF write-port region and cost routability — P48 rounds 4–5.) No take pins, no pop exemption, no priority encoder, no drain-order rule. | Port schedule is cycle-identical to today's; the fixed one-hot invariant stays exact on the selected set (proof in §1.3). The FIFO-with-pop alternative needs all four of those extras for the same schedule. |
| D4 | **Divide keeps its single completion slot**; its `dv_take` clear (`dv_valid_q`/`dv_due_q`/`busy_q`) becomes exempt from the freeze enable. | A held due divide can now be granted on a frozen cycle; a gated clear re-presents it (double drain) and wedges the scheduler on `dv_busy_q`. |
| D5 | **Dedup keys on a second rank `was_frozen_q ← wb_stall_q`** (first-cycle idiom preserved). Today's `was_stalled_q` *is* the new `wb_stall_q` bit-for-bit; leaving the dedup on it would silently move every redirect / JOIN merge / `bs_clear` / `dv_push` to the *last* cycle of a hold. `alu_unit` and `reconv_stack` must consume the same rank. | Uniform +1 shift; §4.2's dedup text and trace B5 re-derive by a pure shift. (The last-cycle idiom is logged as a candidate simplification, §8.) |
| D6 | The arbiter **exports only `wb_stall_q` (+ `was_frozen_q`)**; the combinational `wb_stall` port is deleted, and every consumer pin is renamed `wb_stall_q`. | A mixed landing (one member on the raw event) inverts the §4.3/§7.1 parity verdict and breaks the shims' consume-once proof; deleting the port makes a straggler an elaboration failure instead of a review item. |
| D7 | Fixed-vs-due-divide coincidence is **allowed only while `wb_stall_q=1`** (held fixed in `fxs_*` + a divide that came due in the lag cycle); the existing lattice (fixed over divide) resolves it in two cycles with no starvation path. Assertion softened accordingly. | Walked in §1.3; the divide always gets the first LDST-free cycle of a frozen stretch or the post-thaw cycle (whose `fx_*` is its own bitmap slot, hence empty). |
| D8 | A reserved `SHLD` landing in its slot at a stall boundary **may preempt a held-over due and assert the stall** (§4.3/§4.7 carve-out). No withholding logic. | Sim and RTL both present it at the same real cycle; values unaffected; counted by the existing preempt counter. |
| D9 | Issue-boundary-trace `WB_STALL` records the **frozen** cycle (= `wb_stall_q`), matching the tensor/copy `STALL` records, the replay harness's pin, and the schema's "no ISSUE can land" meaning. The arbitration event stays a counter (`fixed_writeback_preempted_cycles`, already present). | Replay and logical-time derivation both consume the frozen cycle. |
| D10 | Sim: `PulseReg<bool>` for the stall, accessors `current_writeback_stalled()` / `current_was_frozen_last_cycle()`; **every consumer samples the registered value at the top of its `evaluate()`** and gates `commit()` on the sample. Arbiter keeps sweep position #1 (still needed for `next_busy()` and the trace window). | Keeps "commit order is traceability-only" true; the ALU already has this shape (`alu_unit.cpp:68`). |
| D11 | Build the skid on **all three** fixed units uniformly, with an informational assertion that MUL/SFU's `fxs_*` and `fx_*` are never both valid. | At default geometry only the ALU can fill a second entry (MUL spacing 8, SFU 24, holds ≤3), but the cadence argument is too fragile to be the only guard; drop to ALU-only if the fit says the ~2.1K flops matter. |
| D12 | Physical scaffolding: the stall's distribution is equation → one global network → the per-consumer replica bank (`sm_top/setup.tcl` promotes the kept `wb_stall_d`; `rst_n` keeps its global). | Measured (P48 round 7): this shape fits and routes with the stall out of the worst family; the flop-on-a-global shape also routes but keeps the stall flop at the head of the frontend family. |

## 1. The contract (normative for every work package)

### 1.1 Notation
- `s(w)` — the stall *equation* at real cycle `w` (combinational over registered faces, as today).
- `wb_stall_q(w) = s(w−1)` — the registered stall. **Every domain member holds its state at the edge ending cycle `w` iff `wb_stall_q(w)=1`.**
- `was_frozen_q(w) = wb_stall_q(w−1)` — "the previous edge was frozen" (dedup rank).
- `T(w)` — the domain's logical (bitmap) time: `T(w+1) = T(w) + [wb_stall_q(w)=0]`.
- `fx_*` (per fixed unit) — today's result rank, unchanged: overwritten on every unfrozen edge ("the overwrite is the consume"). `fxs_*` — the skid rank: `fxs_* ← fx_*` on every unfrozen edge, valid copied **unconditionally**, payload under `fx_valid_q`.
- Selected face (in the arbiter): `sel_* = wb_stall_q ? fxs_* : fx_*`. `fixed_present = |sel_valid`.

### 1.2 The freeze domain (unchanged membership)
ALU (all ranks + JOIN drain advance), MULTIPLY, SFU, DIVIDE (except the `dv_take` clear, D4), TENSOR cluster (all six sub-units via `tick_en`), COPY engine (`cp_stall`), opcol (rank + GPRF read enables), warp scheduler (TOTAL: bitmap, `logical_cycle_q`, countdowns, `ift_q` increments, verdict planes), reconv_stack (shadow pipe + walk advance), the `sm_top` TMEMRD return rank, the `issue_cluster` `u_tmrow_delay` rank, and the three dispatch shims as **dedup gates** (`take = sel && !wb_stall_q`, their `pipe_delay` enables). Exempt and unchanged: `lsu_cluster`, `lsu_gather_file`, `smem_unit`, `smem_front`, `scoreboard`, the front end, the arbiter's own committed rank.

### 1.3 Why depth 2 is exact and the lattice is unchanged (the argument the TBs assert)
1. **Arrival.** A fixed result can enter `fx_*` only on an unfrozen edge; the §4.3 bitmap admits at most one due maturation per logical cycle, so at most one across all faces per unfrozen edge.
2. **Skid liveness.** `fxs_*` is presented at `w` only if `wb_stall_q(w)=1`, i.e. `s(w−1)=1`: a due was preempted at `w−1` on the selected face. If `wb_stall_q(w−1)=0` that face was `fx_*` and the edge `w−1→w` advanced, so `fxs_*(w) = fx_*(w−1)` = the preempted entry. If `wb_stall_q(w−1)=1` the face was `fxs_*` and the edge was frozen, so it still holds. A stale `fxs_*` copy (of an already-consumed `fx_*`) is never presented: consumption of `fx_*` at `w` implies no LDST at `w`, so `s(w)=0` and `wb_stall_q(w+1)=0`.
3. **Bound.** While `wb_stall_q=1` only `fxs_*` faces (≤1 valid) and the divide are visible; every new maturation sits invisible in `fx_*` until the thaw cycle, which by (2) carries no live skid. So the arbiter never sees two fixed clients, the selected set stays one-hot-or-zero, and the only new coincidence is skid-fixed vs. `dv_due` while frozen (D7).
4. **Schedule.** Collision at `N`, LDST present through `M−1`: today freezes `N..M−1`, drains the loser at `M`; registered freezes `N+1..M`, drains the loser at `M` from `fxs_*`, the next due at `M+1` from `fx_*`, the one after at `M+2`. Port cycle-for-cycle identical; the domain runs logical `N` at real `N` instead of `N+1`.
5. **Divide (D4/D7).** Due divide preempted at `N`: at `N+1` (`fxs_*` invalid) it wins the first LDST-free frozen cycle, its clear exempt from the freeze. Held fixed `X` in `fxs_*` + divide due at `N+1`: `X` at the first LDST-free frozen cycle, the divide at the following cycle (its own logical slot ⇒ `fx_*` empty). No fixed stream can starve it because a pending divide reaches an unfrozen cycle only through that boundary case.
6. **Shims.** "The face advances at an edge iff `!wb_stall_q`, so exactly one cycle of any hold has it low" — indifferent to registration as long as producer (opcol) and consumer key on the same net (D6). Walked for 1-0-1 patterns: every packet fires once.

### 1.4 Measured premise (2026-08-24, fixed backend, 8 warps)
Stall duty: `gpt2_prefill_cc` 1.08 %, `gpt2_decode_gen_cc` 0.74 %, `gpt2_decode_batch_cc` 0.83 %; 98.7 % of runs length 1, max run 2, **no run ≥3 in ~5 M traced cycles**; 1-0-1 stall/retry/stall patterns exist only in the fused attention-head kernel (44/prefill run, 88/batch run). Highest-duty kernels: `requant_epilog_cc` 4.1–5.7 %, `layernorm_lite_cc` 4.6 %, `attn_ctx_epilog_cc` 3.2 %, `resid_add16_cc` 2.8 %. Pessimistic bound on the lag's cost = the duty; 60–90 % of stall runs are followed by an ISSUE, so the late freeze mostly delays one instruction by one cycle rather than losing a slot. `Stats::fixed_writeback_preempted_cycles` == `WB_STALL` count on every run (verified). Commands: §5.3.

## 2. Interface contract (the coordination surface for parallel agents)

**RTL names (fixed; do not improvise):**
| Item | Name / shape |
|---|---|
| Arbiter output, the freeze | `output logic [STALL_REPL-1:0] wb_stall_q` — `(* dont_merge *)` replicas, D = `s`; consumers take one index each (wiring owner: WP-R1). `parameter STALL_REPL` on `wb_arbiter`, default = number of top-level consumer instances (≈12); Verilator-identical for any value. |
| Arbiter output, the dedup rank | `output logic was_frozen_q` (`<= wb_stall_q[0]`), replaces `was_stalled_q` everywhere. |
| Consumer pin rename | every `wb_stall` → `wb_stall_q`, every `was_stalled_q` → `was_frozen_q` (`cp_stall`/`stall` pins on copy/tensor keep their names; their headers reclassify to REGISTERED backward). |
| Fixed-unit skid faces | `fxs_valid_q`, `fxs_warp_q`, `fxs_dest_q`, `fxs_mask_q`, `fxs_data_q` per unit, packed client-major into the arbiter exactly like `fx_*` (`dispatch_pkg::FIXED_ALU/MUL/SFU`). |
| Arbiter fixed tier | `sel_valid = wb_stall_q[0] ? fxs_valid_q : fx_valid_q`; `w_fixed_h = (!ldst && !wb_stall_q[0]) ? fx_valid_q : '0`; `w_fixed_s = (!ldst && wb_stall_q[0]) ? fxs_valid_q : '0`; the winner AND-OR gains three `fxs` arms (6 → 9); `fx_nz` computed for both sets. `fx_take` stays exported as observability only. |
| Divide | unchanged faces; internal clear `if (dv_take) … else if (!wb_stall_q) …` on `dv_valid_q`, `dv_due_q`, `busy_q`. |
| Top-level export | `sm_top`/`sm_outer_cluster`/`issue_cluster` export `wb_stall_q[0]` under the name `wb_stall_q` (harness/TB observable) and `was_frozen_q`; no raw event port. |

**Sim names (fixed):**
| Item | Name |
|---|---|
| Registered stall | `PulseReg<bool> writeback_stalled_` in `WritebackArbiter`; `bool current_writeback_stalled() const`. The equation stays a private `Wire<bool>` (`next_writeback_stall_event()` for the counter/tests only). |
| Dedup rank | `Reg<bool> was_frozen_last_cycle_`; `current_was_frozen_last_cycle()` (replaces `current_was_stalled_last_cycle()`). |
| Skid | `Reg<WritebackEntry> skid_buffer_` per fixed unit; `current_has_result()` / `consume_result()` return the selected entry (`wb_arbiter_->current_writeback_stalled() ? skid : result`); interface otherwise unchanged (`consume_result()` stays a pure read). |
| Consumer idiom | `const bool frozen = wb_arbiter_->current_writeback_stalled();` sampled at the top of `evaluate()` into a member; `commit()` gates on the member. |
| New counter | `Stats::writeback_frozen_cycles` (issue-side: cycles with `current_writeback_stalled()`), printed beside `fixed_writeback_preempted_cycles`. |

## 3. Work packages

Legend — **Dep**: must land before; **Par**: parallel group (same letter = may run concurrently in one tree; files disjoint). **Model** = staffing suggestion (mechanical → cheaper model; semantic → strongest).

| WP | Scope | Files | Dep | Par | Model |
|---|---|---|---|---|---|
| **WP-0** | Contract + spec text: §4.7 rewrite, §4.3/§4.2/§4.6.1/§4.6.2/§5.7 edits, `timing_discipline.md` rows 16/17/20 + new REGISTERED-backward worked example, `cpp_coding_standard.md` exemplar swap, `AGENTS.md` Principle 6 | docs only | — | 0 (first) | strong (orchestrator) |
| **WP-R0** | `wb_arbiter.sv`: register + replicas, `was_frozen_q`, `fxs_*` faces, selected fixed tier, 9-arm mux, softened assertion, header | `rtl/core/wb_arbiter.sv` | WP-0 | A | strong |
| **WP-R1** | Wiring + pin renames across the composition; delete raw port; harness invariant re-key; `STALL_REPL` fan-out; `tm_row` rank; `u_tmrow_delay` | `sm_top.sv`, `sm_outer_cluster.sv`, `issue_cluster.sv`, `opcol_wb_cluster.sv`, `opcol.sv`, `warp_scheduler.sv` (pin + 2 comments), `scoreboard.sv` (comment), `lsu_dispatch.sv`, `tensor_dispatch.sv`, `copy_dispatch.sv`, `copy_engine.sv`/`copy_mem_smem_cluster.sv`/`tensor_*.sv` (headers only), `rtl/harness/sm_top/sm_top_harness.cpp:399`, `ws_sb_pair.sv` | WP-R0 (port list) | B | mechanical |
| **WP-R2a/b/c** | Skid rank in ALU / MUL / SFU (one agent each): `fxs_*` rank + ports, pin renames, `was_frozen_q` (ALU), header rewrite, panic-drain occupancy includes `fxs_valid_q`, D11 assertion | `alu_unit.sv` / `multiply_unit.sv` / `sfu_unit.sv` | WP-R0 (face names) | B | mechanical (ALU: strong — row-14 arm + TMEMRD path) |
| **WP-R3** | Divide: pin rename, exempt `dv_take` clear (D4), header (`:84-89` saturated tail now reachable, `:143` contract) | `divide_unit.sv` | WP-R0 | B | mechanical |
| **WP-R4** | Reconv: pin renames (`wb_stall_q` ×6, `was_frozen_q` ×2), headers `:22-28, :289-294, :305-310, :942-947` | `reconv_stack.sv` | WP-R0 | B | mechanical |
| **WP-R5** | Copy engine hardening (no logic change): `OUTPUT_REG==0` elaboration guard on the line-buffer file; header reclassification | `copy_engine.sv` | — | B | mechanical |
| **WP-S0** | Sim arbiter: `PulseReg` stall, `was_frozen_last_cycle_`, accessors, assertion softening (D7), `WB_STALL` on the frozen cycle (D9), new counter, `flush()`/`reset()` | `writeback_arbiter.{h,cpp}`, `stats.{h,cpp}`, `issue_boundary_trace.*` | WP-0 | A | strong |
| **WP-S1** | Sim consumers: accessor swap + evaluate-sample idiom in scheduler, opcol, ALU (dedup on the new rank), MUL, SFU, divide (`next_drain_` apply moves above the gate), tensor, copy, LDST; skid buffers in ALU/MUL/SFU; `timing_model.cpp` comments; `discard_writeback_results()` covers the skid | `sim/src/timing/*.cpp`, headers | WP-S0 | B | mechanical |
| **WP-S2** | Sim tests re-derivation (list §5.2) + reference traces B5/D2 + `test_tensor_stall_coincidence` phase re-measure | `sim/tests/*`, `timing_reference_traces.md` | WP-S1 | C | mechanical, strong review |
| **WP-T1..T7** | RTL TB re-derivation, one agent per TB group: T1 `wb_arbiter`; T2 `alu_unit`+`multiply_unit`+`sfu_unit`; T3 `divide_unit`+`reconv_stack` (new cases i–iii); T4 `opcol_wb_cluster`+`issue_cluster`; T5 `sm_outer_cluster`+`sm_top`+harness smoke; T6 shims (`lsu/tensor/copy_dispatch`, add 1-0-1 arm each); T7 `warp_scheduler`/`opcol`/tensor/copy TBs (rename-only pass) | `rtl/tb/**` | WP-R1 + R2/3/4 | C | mechanical |
| **WP-V** | Validation (§5): tier 1 whole, e2e gates, flagship `--rtl` bit-exact, `s14` discrimination re-check, cycle-parity snapshot, bench A/B for the sim's +1 lag | — | all above | D | validate agent |
| **WP-P** | Physical: delete `GLOBAL_SIGNAL` for `wb_stall` in `synth/probes/sm_top/setup.tcl` (+ VIRTUAL_PIN rename), P48 round 4 submit; P33/P34/P44 probe capture folds for the renamed/added ports; P30 + tensor-cluster re-fits (the stall broadcast was their named residual) | `rtl/synth/probes/**` | WP-R1 | D | mechanical + owner harvest |
| **WP-D** | Doc sync: `rtl_arch.md` (~40 passages), `perf_sim_arch.md`, `trace_and_perf_counters.md` (§4.8 semantics per D9), `onboarding.md:136,146`, `project_status.md` (header, verdicts, Test-Yield Log rows, SYNTH-PENDING), `UNTESTED.md` (reopen ALU/MUL/SFU/spine windows with `SYNTH-PENDING`; new entries §6) | docs | WP-V | D | mechanical |

### 3.1 WP-0 — spec and discipline text (orchestrator, first)
Replace §4.7's "Combinational-backward writeback stall" bullet with the registered contract of §1 (draft wording in the superseded design doc §3, corrected: no drain-order rule; the skid is a *rank selected by the stall register*; "no winner-exemption" becomes "the divide's completion-slot clear and the arbiter's own rank are outside the freeze; a held due is drained from the skid rank while the domain is frozen"). Consequential edits: "Per-unit writeback buffer" (single rank + skid rank); delete "arbiter sequenced first / visible same-cycle"; §4.3 "reserved `SHLD` never triggers the stall" → carve-out (D8) and "at most one due per cycle" → "…per *logical* cycle; at a stall boundary the skid rank may present a held due beside a divide that came due in the lag cycle"; §4.2:504 dedup paragraph → "the arbiter's registered *previous-edge-frozen* bit"; §4.6.1/§4.6.2 "honor the global stall" → "consume the registered stall; a pulse already registered stands and is consumed on a frozen cycle exactly once"; §4.7 LDST line: the LDST unit's share of the freeze is the dispatch shim's dedup gate (its walk never freezes — see Q1); issue-to-writeback table unchanged. `timing_discipline.md`: move row 16 to the REGISTERED back-pressure class, row 17 → `was_frozen_q`, row 20 unchanged, delete the stall from the top-of-evaluate Wire table, replace the COMBINATIONAL worked example with `ALUUnit::next_redirect()` and add the registered stall + skid as the REGISTERED-backward worked example, fix `:66-70, :306-309, :349-357, :523-526, :542-612, :650-658, :764-782`. `cpp_coding_standard.md:437,469`: swap the exemplar to `L1Cache::next_stalled()`. `AGENTS.md` Principle 6: add the REGISTERED-backward sentence ("a stall computed this cycle and consumed next cycle, with a skid at every face a not-yet-frozen producer can reach during the lag").

### 3.2 WP-R0 — `wb_arbiter.sv`
Lines from the investigation: equation `:136` becomes the D of the replica bank in the never-frozen block `:235-243` (today's `was_stalled_q <= wb_stall` at `:241` **is** replica 0 — rename it); add `was_frozen_q <= wb_stall_q[0]`; new `fxs_*` inputs packed like `:74-78`; fixed tier `:149` → the two selected forms of §2; AND-OR `:211-218` gains the `fxs` arms; `fixed_present :130` over `sel_valid`; contract comment `:145-148` restated ("one-hot-or-zero on the selected set; `sel_valid && div_due` legal only while `wb_stall_q`"); header `:27-34, :43-47` rewritten; port `wb_stall` deleted. TB-visible runtime checks (`--assert`): `$onehot0(sel_valid)`; `(|sel_valid && div_due) |-> wb_stall_q[0]`. Do **not** assert `!(|fxs_valid_q && |fx_valid_q)` on the arbiter — a stale skid copy may legally coexist with a fresh `fx_*`. Reset every new flop (x-assign gate).

### 3.3 WP-R2 — skid rank per unit
ALU (`alu_unit.sv`): rank after `:959`: `if (!wb_stall_q) begin fxs_valid_q <= fx_valid_q; if (fx_valid_q) fxs_{warp,dest,mask,data}_q <= fx_*; end`; enables at `:408,:416,:615,:623,:746,:754,:844,:853,:940,:948` are textual renames; `:826 side_fire = e2_valid_q && !was_frozen_q`; the row-14 arm `:840-856` stays exempt (argument unchanged: a first evaluation may still be a frozen cycle); headers `:73-86` ("the overwrite is the consume" now says the skid rank catches the preempted entry); panic occupancy `:162-164` adds `fxs_valid_q`. MUL (`multiply_unit.sv`): rank after `:389`, enables `:151,:178,:253,:272,:290,:324,:363,:375`, header `:57-63`, occupancy `:70-72`. SFU (`sfu_unit.sv`): rank after `:1736`, the ~19 enables listed in the investigation (`:962 … :1722`), header `:325-337`, occupancy `:353-354`. D11 assertion in MUL/SFU: `!(fxs_valid_q && fx_valid_q)` informational (`$warning`-class in the TB, not `--assert` fatal) — it is a unit-local cadence claim, distinct from the arbiter-level non-invariant of §3.2.

### 3.4 WP-R3 / R4 / R5 — divide, reconv, copy
Divide: `:627 dv_valid_q`, `:675 dv_due_q`, `:642 busy_q` → `if (dv_take) clear; else if (!wb_stall_q) …` (push/take cannot coincide with `dv_take` by the busy gate); `dlc_q :656` stays gated; headers `:84-89, :100-104, :142-144`. Reconv: `:293,:422,:432,:438,:444,:549` → `wb_stall_q`; `:294,:459,:460` → `was_frozen_q`; no logic change. Copy: `copy_engine.sv:902` pins `OUTPUT_REG(0)` — add an elaboration-time guard (generate-time `$error` on `OUTPUT_REG != 0`) because `prim_ram_sdp`'s `OUTPUT_REG=1` read rank has no clock enable and would silently reopen the formatter-freeze defect; reclassify `:375-379` and cluster/dispatch headers.

### 3.5 WP-S0 / S1 — sim
Arbiter `writeback_arbiter.cpp`: `:62-70` keep the Wire reset; `:148` also `writeback_stalled_.set_next(true)`; delete the moot gates `:153-159`; `:220` → `was_frozen_last_cycle_.set_next(writeback_stalled_.current())`; asserts `:121-127` → `count_fixed_selected <= 1`, `!(fixed_selected && div_due) || writeback_stalled_.current()`; `WB_STALL` staged when `writeback_stalled_.current()` (D9); `stats_.writeback_frozen_cycles++` there. Consumers: `warp_scheduler.cpp:269,1122`, `operand_collector.cpp:71`, `alu_unit.cpp:68-69,:149,:325`, `multiply_unit.cpp:84`, `sfu_unit.cpp:61`, `divide_unit.cpp:189` (hoist `:196-199` above the return), `tensor_unit.cpp:901`, `copy_engine.cpp:111,427`, `ldst_unit.cpp:52,135`. Skid: `skid_buffer_.set_next(result_buffer_.current())` unconditionally in each fixed unit's `evaluate()` (guarded copy allowed only if guarded on `h.valid || sk.valid`); `current_busy()` adds `skid.valid`; `flush()` resets it; `execution_unit.h:381-399` comment ("pure read" stays true). `timing_model.cpp:1037-1048, :1179-1198` comments: drop the stall rationale for arbiter-first, keep the `next_busy()` one.

### 3.6 WP-T — RTL testbench re-derivation (what each pins today → what changes)
- T1 `tb_wb_arbiter.cpp:175-310, :376-482`: `compute_stall` unchanged; check `wb_stall_q == prev_stall`, `was_frozen_q == prev_prev`; `check_input_legal :102-114` over the selected set; new cases: held loser drains from `fxs_*` on the frozen cycle; alternating 1-0-1; skid-fixed vs divide-due while frozen; stale skid never presented.
- T2 `tb_alu_unit.cpp:652-760` (drive `wb_stall_q`/`was_frozen_q` as a pair; `X` appears on `fxs_*` while frozen, `fx_*` shows the successor); `tb_multiply_unit.cpp:244-300` ("hold-until-take" → "moves to `fxs_*`"); `tb_sfu_unit.cpp:946-1004`.
- T3 `tb_divide_unit.cpp:624-703` (+ take-during-freeze case); `tb_reconv_stack.cpp` (**zero stall coverage today**) add: (i) JOIN first-presented on a frozen cycle, (ii) walk final pop on the arbitration cycle then frozen, (iii) walk pop deferred by a freeze.
- T4 `tb_opcol_wb_cluster.cpp:23-30, :236-248, :345, :376, :417, :507` (model freezes on the registered stall; unit models gain the skid; pick uses the selected face); `tb_issue_cluster.cpp:555-642, :921-1008, :1161-1218, :1218-1280` (a pop CAN coincide with the assertion cycle; cycle-exact expectations re-key).
- T5 `tb_sm_outer_cluster.cpp:459-462, :494, :645, :1250-1283`; `tb_sm_top.cpp:271-274, :292-294, :366, :411`; `rtl/harness/sm_top/sm_top_harness.cpp:399` ("a warp issued on a frozen cycle" keys on `wb_stall_q` — **blocking for every `--backend=rtl` gate**).
- T6 shim TBs: rename; add one 1-0-1 arm each against a producer that advances on the same pin.
- T7 rename-only: `tb_warp_scheduler.cpp` (15 refs) + `ws_sb_pair.sv`, `tb_opcol.cpp`, tensor/copy TBs (port semantics preserved: "pin high ⇒ frozen this cycle").
Every T-pass appends a Test-Yield Log row (zero-yield included).

## 4. Sequencing and staffing

1. **Phase 0 (serial, orchestrator):** owner review of this plan → WP-0 spec text (the contract every agent reads) → WP-R0 + WP-S0 (the two producers of every name in §2). Gate: `rtl_lint_wb_arbiter`, sim builds (`rtl_tb_wb_arbiter` red is expected until T1).
2. **Phase 1 (parallel, one tree, disjoint files):** WP-R1, R2a, R2b, R2c, R3, R4, R5 ‖ WP-S1. Each agent gets §1–§2 verbatim plus its WP paragraph; none edits another WP's files. Gate: `rtl_lint_sm_top`, `rtl_yosys_smoke_sm_top`, sim build.
3. **Phase 2 (parallel):** WP-T1…T7 ‖ WP-S2. Gate: all `rtl_tb_*_x{0,unique}`, all sim tests, lints (`no_plan_refs_lint`, `timing_naming_lint`, `signal_diagram_ast_snapshot`).
4. **Phase 3 (serial, validate agent):** WP-V (§5). Hard gate: nothing lands red.
5. **Phase 4:** consolidation review over the full diff (≥5 files, ≥500 lines → strongest model); WP-D; the atomic commit; WP-P submission (tier 2, asynchronous — P48 r4, P30, tensor cluster; then P33/P34/P44 with the renamed captures).

Mixed-landing rule (D6) means Phases 1–2 are **one commit**: the tree is not buildable with the raw port deleted until every consumer is renamed, which is the intended forcing function.

## 5. Validation

### 5.1 Tier 1 (all must be green before the commit)
`cmake --build build --target check`; explicitly: `ctest --test-dir build -R 'rtl_lint_|rtl_yosys_smoke_'`, `-R 'rtl_tb_'`, `rtl_harness_smoke_x{0,unique}`, `rtl_e2e_self_check`, `rtl_e2e_compliance` (46/46), `rtl_e2e_backend_diff` (14/14 incl. `s14_cpasync_wbstall`), `rtl_replay_*` (fixtures regenerate their captures at ctest time; STALL streams shift with the sim — no manual step), `rtl_lockstep_*` (stimulus-driven; unchanged shape), the sim suite, the three lints.
**Guard-discrimination check:** temporarily revert `copy_engine.sv`'s `fmt_step` `!stall` term and confirm `s14_cpasync_wbstall` still goes red under the registered stall (its stall/priming coincidences move; it must not silently become a non-guard). Record the result in the Test-Yield Log.

### 5.2 Sim tests to re-derive (WP-S2)
`test_instruction_latency.cpp:555-960` (freeze lands at `freeze_cycles+1`; probe indices shift; dedup case uses the new rank; harness reads `current_*` after commit), `test_timing_components.cpp:1369-1569`, `test_writeback_arbiter_dual_ldst.cpp` (rename + read-after-commit only), `test_variable_latency_divide.cpp:493-701` (+ held-due drains on the frozen cycle), `test_divide_completion_slot.cpp:231,286,401,523,560` ("3-way impossible" → legal while frozen), `test_warp_scheduler.cpp:795-887`, `test_scoreboard_ungated_commit.cpp:140-165,351,464`, `test_tensor_stall_coincidence.cpp:185,289-298` (frozen tick = preempt delta + 1; re-measure `kTensorPhasePrologue`), `test_copy_engine.cpp:583-623`, `test_shared_memory_unit.cpp:918-1240` (rename; exemption unchanged), `test_set_pending_rule.cpp`, `test_sfu_timing.cpp`. Reference traces: B5 `:682-704` and D2 `:1180-1210` re-derive (+1 on the frozen cycle; totals unchanged); P5.4 `:305` / C1 `:735` wording only; A/P traces unchanged. Goldens: `tensor_boundary_golden.trace`, `memory_boundary_golden.trace`, `copy_boundary_golden.trace`, `issue_boundary_golden.trace` all carry **zero** stall records → expected unchanged; if `test_tensor_boundary_trace.cpp:410` moves, copy the produced file as documented in `trace_and_perf_counters.md:1053`.

### 5.3 End-to-end and performance
- Flagship `--rtl` bit-exact: `build/tests/gpt2_prefill_cc/gpt2_prefill_cc_bench --rtl`, `…/gpt2_decode_gen_cc_bench --rtl`, `…/gpt2_decode_batch_cc_bench --rtl` (18/164/270 launches). Wall time is unrecorded (estimate: minutes) — **measure once in WP-V** and record it before naming them a gate.
- Cycle parity snapshot: `GPU_SIM_LAUNCH_DUMP=1` per-launch sim vs RTL cycles on the three chains, before and after — the RTL/sim ratio must not move except on stall cycles (D8's extra stall is the only admitted new divergence); file the numbers in `project_status.md`'s ratio table.
- Sim A/B: `python3 tools/bench_compare.py --baseline <pre-change-ref>` after clearing `tools/.bench_history.db` (uncommitted-tree collision rule); expected inside the duty envelope of §1.4 (flagships ≤ ~1 %, `layernorm_lite_cc`/`requant_epilog_cc` the largest movers).
- Duty re-measure: `GPU_SIM_ISSUE_BOUNDARY_TRACE=<prefix> <bench> --memory-backend=fixed` (per-launch `<prefix>.<n>.trace`; hook-less micro-benches via `gpu_sim --issue-boundary-trace=`), count `WB_STALL` lines; confirm `writeback_frozen_cycles == fixed_writeback_preempted_cycles` on every run (equal by construction: one frozen edge per event).

### 5.4 Tier 2 (asynchronous, owner-harvested)
P48 round 4 (`./submit_sm_top.sh`, job `rtl-sm-top-a9`) on the post-change tree with the `wb_stall` global deleted: the questions are (a) does the route close without a global, (b) the whole-SM worst family — expected to become the frontend tail measured at −12.5 ns by round 3 (§8), (c) ALM/register delta of the skid ranks + 9-arm mux + replicas. P30 (copy engine, −0.65 floor named the stall broadcast) and the tensor cluster (133 MHz gate named it) re-fit. P33/P34/P44 with renamed captures. All `SYNTH-PENDING` until harvested. P48 round 3 (single global, in flight 2026-08-24) is the pre-change proxy; its numbers are folded into §8 when the owner points to them.

## 6. Documentation triggers (walk before the commit)
`gpu_architectural_spec.md` (WP-0) · `timing_discipline.md` (WP-0) · `cpp_coding_standard.md` (WP-0) · `AGENTS.md` Principle 6 (WP-0) · `rtl_arch.md` (~40 passages: arbiter, ALU/MUL/SFU/divide freeze rows, shims' "last cycle" derivation, freeze-asymmetry text, P48 narrative) · `perf_sim_arch.md` (scheduler/opcol/ALU/SFU/LDST/arbiter/copy/tensor entries; test descriptions) · `trace_and_perf_counters.md` (§4.8.1/4.8.2/4.8.5, the `WB_STALL` schema row per D9, the counter rows) · `timing_reference_traces.md` (B5, D2, wording at P5.4/C1) · `onboarding.md:136,146` · `project_status.md` (As-of header; RTL bring-up rows for the arbiter/fixed units/divide; verdict register: "stall broadcast" entries superseded; Test-Yield Log rows per T-pass and per bug; SYNTH-PENDING set) · `UNTESTED.md` (reopen `alu_unit`/`multiply_unit`/`sfu_unit`/spine windows `SYNTH-PENDING`; new entries: reconv zero stall coverage until T3 lands, `copy_mem_smem_cluster` stall seam covered only end-to-end, MUL/SFU skid never-occupied assertion informational, `zero_start` hold-until-accepted latent) · `fpga_resource_budget.md`: no `rtl/prim/` change → no update (the skid is fabric flops). The design draft's "−14 ns" residual figure is retired in favour of §8.

## 7. Owner decisions (2026-08-24)

Q1 → **(b)** ledger the sim `LdStUnit` freeze divergence as a follow-on (spec anchor lands in WP-0; no sim LdStUnit change in this commit). Q2 → **(b)** re-derive + one directed case per new mechanism (§3.6). Q3 → the parameterized replica bank, per-consumer default. Also confirmed: no added latency in the unstalled case — `fxs_*` only shadows what the overwrite would have discarded, and is presented only while `wb_stall_q` is high.

The questions as put, for the record:

**Q1 — Sim `LdStUnit` freeze posture (found, not caused, by this work).** The sim's `LdStUnit` freezes its AGU walk and FIFO pushes on the stall; the RTL's `lsu_cluster` never freezes (its only share of the freeze is the dispatch shim's dedup gate). This sim-vs-RTL divergence is registered nowhere and is masked because the gates are bit-exact, not cycle-exact. Options: (a) fold the fix into this co-change as an independent WP — gate only `accept()` on the registered stall, un-freeze the walk/pushes/`fifo_total_pushes_`, delete the push gate; re-derive the LdStUnit tests in `test_timing_components.cpp`, `test_coalescing.cpp`, `test_memory_path_composed_timing.cpp`; or (b) register it in the divergence ledger now and fix it before the owed LSU L2/L3 collateral. **Recommendation: (b)** — it keeps this commit to one schedule change, and the §4.7 text lands the spec anchor either way; (a) is cheap to add if you prefer one realignment.

**Q2 — Test-authoring posture for the reopened windows.** The arbiter, ALU, MUL, SFU and divide were settled (windows CLOSED); this reopens them. The rule permits mechanical re-derivation and forbids substantial new authoring during a window. Options: (a) re-derive only (existing TB cases shifted; no new scenarios) — cheapest, but the skid face, the frozen-cycle divide grant, the 1-0-1 pattern and reconv's three freeze cases would land with zero directed coverage; (b) re-derive + **one directed case per new mechanism** as listed in §3.6 (my recommendation — it is the "smoke TB per new module" equivalent, ~10 cases total, logged as an update pass); (c) treat the arbiter + fixed units as settled after the r4 fit and run the full ladder rebuild now.

**Q3 — Scope of the replica bank.** `STALL_REPL` default: one replica per top-level consumer instance (≈12, each with `dont_merge`) vs. a single flop and let the fitter/global handle distribution (the routing mechanism is a fit-time question; the RTL hook is still a choice). Recommendation: ship the parameterized bank defaulting to per-consumer replicas — Verilator-identical, and P48 r4 then measures the registered design at its intended physical shape rather than a shape we expect to change.

Everything else in §0 is stated as decided; say so if you want any of D1–D12 reopened (D5 dedup phase and D9 trace semantics are the two where a reasonable person could choose the other way).

## 8. Out of scope / follow-on register
- **Frontend tail (unchanged by this work):** after the stall head (8.8 ns incl. ~7.9 ns of P48 r2's double global) is removed, the surviving family is ≈12 ns of tail behind the redirect merge (`rdr_target` mux → decode compare → fetch eligibility/rotate/pick → `im_raddr`) launched from reconv's walk/answer flops (`wk_active_q`, `nxt_q`, `sp_q`) and the ALU's `e2_*` rank via `jn_switch` — measured at **−12.5 ns** by P48 round 3 (the stall-free reconv-launched tail; worst overall −13.2 with 12.9 ns of consumer logic after the stall lands), to be re-measured by round 4 on the registered shape. Remedies pre-named: walk arm presented from a rank (reserve the channel a cycle ahead off the ALU's e1 rank); ALU arm needs the P47 predicate precompute or a redirect rank (a §4.2 schedule change — owner decision). P43/P46/P47 stay parked.
- Dedup idiom B (fire on the last cycle of the hold, one idiom tree-wide with the shims; kills the stale re-presented `jn_*` footgun at `reconv_stack.sv:305-310`) — candidate simplification, re-phases redirects.
- `tensor_mem` `zero_start` hold-until-accepted (a pulse on a frozen cycle is dropped; unreachable today since the sweep runs from machine-idle) — SVA assumption or one-flop hold.
- COPY exemption from the freeze entirely (every crossing tolerates it) — only if P30's re-fit still shows the enable fan-out binding.
- Q1(b): the sim `LdStUnit` freeze-posture divergence — register in the divergence ledger (`project_status.md`) in WP-D; fix before the owed LSU L2/L3 collateral. **Resolved 2026-09-01:** the sim adopted the RTL posture (only `accept()` gated on the registered stall; walk, pushes and push counter ungated), with a directed Catch2 case in `sim/tests/test_timing_components.cpp`.
- Physical: if P48 r4 shows the replica bank insufficient, the global-network variant on the `s` net into the replicas is the pre-named alternative (owner, 2026-08-24).

## 9. Edge inventory (final verdicts)

| # | Edge / consumer | Draft | Final | Basis |
|---|---|---|---|---|
| 1 | `alu_unit` ranks + JOIN face | A | **A + skid (B)** | all enables one net; row-14 arm exemption stands with `was_frozen_q` |
| 2 | `multiply_unit`, `sfu_unit` | A | **A + skid (B)** | one completion per op; D11 |
| 3 | `opcol` | A | **A** | no ungated state |
| 4 | `warp_scheduler` | A | **A** | every ungated element is idempotent or fed by an exempt/co-shifting producer; `logical_cycle_q` advancing at N is D8's corner |
| 5 | `divide_unit` | A | **A + exempt take-clear** | D4; slot stays single |
| 6 | fixed-unit buffers | B | **B (rank-select skid)** | D3 |
| 7 | `wb_arbiter` | B/C | **B** | 9-arm mux, replicas, `was_frozen_q`, softened assertion; lattice order unchanged |
| 8 | `reconv_stack` | A/C | **A** | dedup rank rule (D5); zero TB coverage → T3 |
| 9 | front end | D | **D** | no pin; consumes redirects when presented |
| 10 | dispatch shims | C | **A** | consume-once proof is net-agnostic; D6 |
| 11 | `copy_engine` | C | **A** | every frozen↔free crossing tolerates arbitrary freeze placement; add the `OUTPUT_REG` guard |
| 12 | `tensor_core_cluster` | C | **A** | level `tick_en` everywhere; parity counts enabled edges both sides; mixed landing forbidden |
| 13 | `sm_top` TMEMRD rank | A | **A** | five ranks on one enable |
| 14 | ALU not-gated arm | C | **resolved** | exemption stays; key shifts to `was_frozen_q` |
| 15 | `scoreboard` | D/C | **D** | sums compose; comment "stalled" → "frozen" |
| 16 | `lsu_cluster`/gather/`smem_unit` | D | **D** | no pin; uneven fan-out stays |
| 17 | sim mirror | A/C | **A + skid + D10 idiom** | §3.5; plus Q1 |
| 18 | physical | — | **D12** | — |
