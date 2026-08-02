# SMEM Fixed-Mapping Datapath — RTL Alignment Plan (`surely-routing-swallow`)

## Context

P11 fit-refuted the single-cycle arbitrary lane↔bank SIMT scatter datapath on the 5CSEBA6:
the full-width form measured 42.7 K ALM (102%, unplaceable), and the adopted relation-matrix +
single-shared-crossbar redesign placed at 27.1 K ALM (65%) but was unroutable at placement
effort 2 (peak regional interconnect 78%). Reports:
`rtl/synth/probes/results/rtl-smem-fail-{fullwidth,xbar-redesign}/`. P12 (composed
`tensor_smem_cluster` fit) is on hold behind the successor decision. What placed cleanly: the
banks, the grants/FIFO/schedule FSM, and the tensor-fill / engine-row-write paths — the refuted
element is exactly the arbitrary single-cycle permutation.

The successor architecture is now decided and **validated in the simulator** (design sessions of
2026-08-01/02; measured evidence below). This plan brings `/rtl/` in line with it, honoring the
agreed process: **prototype RTL → reasonable fit FIRST → only then the spec §5.7 rewrite, sim
realignment, flagship re-baseline, and test-ladder rework.** Intermediate steps get L0 and smoke
coverage only; the full ladder is rebuilt once against fit-confirmed RTL.

**Evidence base (all sim-measured, single-pass flagship kernels):**

- Access-pattern census (`smem_access_pattern()` classifier, committed `6c23f0b`): fast-path
  share 100% (prefill T=256, decomposed attention), 92.2% (batch decode), 90.1% (prefill T=64,
  fused attention), 85.5% (decode-step incl. KV-init). Rotation and padded-stride idioms:
  unobserved. XOR routing: pervasive. Multi-row traffic: stores only.
- Charge-model A/B (`shared_mem_fixed_mapping` / `GPU_SIM_SMEM_FIXED_MAPPING=1`): full-redesign
  cost **+0.61%** on the prefill@64 chain, **+0.50%** on the batch-decode chain (batched
  tensor-arm steps +0.00%). Standalone worst cases: `attention_head` +3.77%,
  `mlp_forward` +19.66% (repack transpose; not in the GPT-2 chains; kernel-retune candidate).
  Zero-delta on 100%-fast kernels confirms fast charge ≡ old degree-1 charge.

Verdict carried into this plan: **no second drain channel and no FIFO fast-bypass** at current
workloads; both remain registered fallback levers only.

## Target architecture (module level)

One SIMT scratchpad unit built from: 32 × 1R1W banks, an AGEN-style routability **detector**, a
**read butterfly** (32 lanes × 32 b), a **write butterfly** (32 lanes × ~40 b: data + per-lane
row), and a **word-serial drain FSM**. The tensor streamer and copy engine keep their §5.7 grant
contracts unchanged.

**Fast path (1 bank cycle).** An access is fast iff its lane→bank mapping is in the per-bit
XOR/force family — for every bank-index bit *k*, over active lanes, either all `t(l) = bank(l)^l`
agree on bit *k* (XOR stage control) or all `bank(l)` agree on bit *k* (force-to-constant) — and:

- **Loads**: all active lanes lie in ONE bank row (the read side drives a single shared row
  address broadcast to all banks). Row-uniform + family implies degree 1.
- **Stores**: bank-conflict degree == 1; rows may differ per lane, because the write butterfly
  carries each lane's row bits alongside its data and each bank takes its write-port row from
  the delivered record. (No separate per-quad row muxing needed — the network IS the per-bank
  row delivery.)

**Slow path = the fast datapath run serially.** One DISTINCT word per cycle: residual-mask
priority encode → leader's address broadcast on the shared address bus, one bank enabled →
reads return through the read butterfly in **broadcast mode** with capture-enable on every
same-word lane (broadcast merge free); stores route the winning lane through the write butterfly
in **XOR mode `s = l ^ b`**. Same-word store winner remains the **highest-indexed merged lane**
(the functional model's ascending lane sweep — the §5.7 clarification owed since the last
bring-up round lands in Phase 3).

**Occupancy** = `bram_latency + (fast ? 1 : distinct_word_count)` — the schedule shape of the
current `smem_unit` header (pop at `t`, service cycles `t+1..t+n`, capture one behind, `wb`
first readable at `t+n+2`) with `n = fast ? 1 : W` replacing the conflict degree `d`.

**Detector** (~350–500 ALUT est.): computed per access from the 32 lane addresses — per-bit
family fold (`(t_disagree & bank_disagree) == 0`), row-uniformity compare, store degree-1 check
— yielding the fast verdict plus the 10 network mode/select bits and the shared row. The sim
computes it at the pop; the RTL owns it inside the unit at the FIFO input register stage for
now (no LD/ST RTL exists yet), packaged as a separable module so it can migrate to the real
AGEN stage at LD/ST bring-up. Detection never sits combinationally in the bank-access path:
verdict bits ride the FIFO record.

**Butterflies.** 5 stages of 2:1 word muxes; per stage a 2-bit global control
{mode ∈ XOR/force, value}; per-position selects are 2-LUT functions of the control and the
hardwired position bit. Read network: bank→lane, 32 b, SIMT-only — the tensor streamer is NOT
routed through it (its fill is an identity wire run into the staging buffer; the §2.2
un-swizzle stays a 3-bit XOR on the staging-buffer read index, and `TMEMLD` is architecturally
linear). Write network: lane→bank, data+row, with the **copy engine as a second client** behind
a 2:1 input mux (preferred variant P13b): engine TILE rows are in-family by descriptor legality
(quad-XOR distribution + per-chunk rows), its selects come from walker state, and the existing
write-port grant already time-serializes engine vs `SHST` — zero throughput cost by
construction. The dedicated engine write path is the fallback variant (P13a) if the shared
network congests routing.

**What is deleted** vs the refuted design: the shared 32-output 32:1 bidirectional crossbar
(~11 K ALUT), the relation matrices, and the per-election leader logic of
`smem_conflict_drain`. What is kept: the banks (`prim_ram_sdp`, 32 × 256×32), the decoupling
FIFO (`fifo_reg`, 4 × ~2,089 b + ~20 new verdict bits), the grants/acquire handshakes, the
loser-holds writeback buffer, the no-`stall` structural freeze exemption, and
`store_path_quiescent_q`.

Estimated unit total: **~6–8 K ALM** (FIFO-register floor ~5.7 K dominates; detector + two
butterflies + drain FSM ≈ 5–6 K ALUT of logic). Nothing is physically true until P13 says so.

## Phases

### Phase 0 — Predicate finalization + sim lock (small, sim-side)

The RTL and sim must share the EXACT fast-path predicate before any capture or lockstep exists.
One open decision: the store-side degree-1 check. Options:

- (a) collision-group row-compare: lanes sharing a bank (determined by the force bits) must
  agree on row — the faithful realization of `degree == 1` given family membership;
- (b) restrict the store fast path to (all-XOR bijective mapping — no force bits — with rows
  free) OR (row-uniform) — degree 1 by construction, simpler hardware, slightly narrower.

Decide by writing both in RTL sketch form and comparing LUT depth; mirror the chosen predicate
in `smem_fixed_mapping_fast_path()` if it is (b); re-run the Phase-A/B benches (expected: no
measurable delta — every measured fast store is either bijective or row-uniform). Exit:
predicate frozen, sim green, one commit.

### Phase 1 — Prototype RTL (L0 + smoke only, per the agreed process)

New and reworked files (all names final, `rtl_arch.md` updated in the same changeset):

| File | Action |
|---|---|
| `rtl/common/butterfly_net.sv` | NEW generic 2:1-stage routing network (parameterized width, stage count, per-stage mode/value control; direction-agnostic). Pure logic → `rtl/common/` per the reuse rule. |
| `rtl/core/smem_route_detect.sv` | NEW detector: family fold + row compare + store check → verdict, mode/select bits, shared row. Pure combinational; instantiated at the FIFO input stage. |
| `rtl/core/smem_serial_drain.sv` | NEW word-serial drain FSM: residual mask, priority encode, leader address mux, served-word compare → capture/collapse masks, highest-lane store winner. Replaces `smem_conflict_drain.sv` (deleted). |
| `rtl/core/smem_bank_array.sv` | REWORK: read port takes one shared row + per-bank enables; write port takes per-bank (data, row, enable) records from the write network. `prim_ram_sdp` instantiation unchanged. |
| `rtl/core/smem_unit.sv` | REWORK: wire detector → FIFO → fast/slow service paths → butterflies → banks; schedule per the occupancy formula; crossbar and election state deleted; grants, FIFO, writeback buffer, quiescent tracking preserved. |
| `rtl/core/smem_pkg.sv` | REWORK: verdict record type, network control type, drain state; geometry unchanged. |
| `rtl/core/tensor_smem_cluster.sv` | TOUCH: engine write edge re-plumbed to the write-network client port (P13b form); streamer read edge unchanged. |
| `.f` lists | `smem_bank_array.f` / `smem_unit.f` / `tensor_smem_cluster.f` updated for the new leaves; `butterfly_net` joins the common set. |

Verification in this phase: **L0 (verilator --lint-only -Wall, both packages) plus one smoke
directed TB** per new module (a handful of vectors: one fast load, one fast multi-row store,
one slow drain with broadcast merge, reset). No SVA rework, no lockstep, no replay — those are
Phase 4, against fit-confirmed RTL. Exit: L0 clean, smoke green, `rtl_arch.md` + budget notes
updated, `UNTESTED.md` entries tagged `SYNTH-PENDING`.

### Phase 2 — P13 fit probes (the GO/NO-GO gate)

Extend the probe register (`rtl/synth/probes/README.md`) and submit via the `submit_common.sh`
flow on the Quartus worker:

| Probe | DUT | Expected | Question |
|---|---|---|---|
| **P13a** | `smem_unit`, dedicated engine write path (write network SIMT-only) | M10K == 32, DSP == 0, fitter Successful, setup slack ≥ 0 at 150 MHz | Does the whole successor unit fit and route with margin? ALM against the ~6–8 K estimate; the two butterflies' select fan-out and the detector cone are the named timing suspects. |
| **P13b** | `smem_unit` + engine write-network client mux (preferred variant) | same | Does sharing the write network hold up in routing? Delta vs P13a prices the consolidation; regional interconnect peak is the number to watch (P11's failure mode). |

Notes pinned in the probe entries: (1) the M10K == 32 equality must be re-argued — the old
claim rested on per-bank independent addresses/enables blocking same-control packing; the new
read side shares one row address, so if the fitter packs banks across blocks (the TMEM 64→52
mechanism) the count DROPS and the budget row changes — a fit-report finding, not a failure;
(2) the FIFO stays flop-based (`fifo_reg`) — any M10K above 32 is a rule-2 violation, same as
P11.

**Decision gate with the user.** GO ⇒ Phase 3. NO-GO ⇒ fallback ladder, in order: drop the
force modes from the networks (broadcast served slow; re-price with the sim — the A/B says
broadcast-heavy softmax would pay), drop the engine share (P13a form), add a mid-network
pipeline register (occupancy unchanged, +1 result latency — a
small-divergence-policy candidate, sim knob `shared_mem_bram_latency_cycles`), and only then a
narrower datapath discussion. Each fallback is one probe re-run, not a redesign.

### Phase 3 — Spec + sim realignment (post-GO only)

1. **Spec §5.7 rewrite**: replace the bank-conflict serialization section with the fast/slow
   architecture — the per-bit family definition, load/store row asymmetry, the word-serial
   drain with broadcast merge, the occupancy formula, the schedule, and the duplicate-store
   winner (highest merged lane — promoting the sim-defined behavior to spec). §4.6.1/§4.6.2
   cross-references updated (streamer/engine contracts unchanged in substance; the engine's
   write path described as a write-network client in the P13b form). Grant/ownership text
   survives as-is.
2. **Sim**: make fixed-mapping the sole SIMT charge model (retire the config flag; keep
   `bank_conflict_degree` and its histograms as observability, per the classifier's role);
   delete the flag's env hook; `smem_access_pattern` gains the exact-predicate subclass if
   Phase 0 chose (b).
3. **Re-baseline**: full flagship sweep via `bench_compare.py` against the pre-change ref
   (clear `tools/.bench_history.db` first — dirty-cache collision), numbers recorded in
   `project_status.md` (rewritten in place: verdict register gains "single-cycle scatter
   REFUTED → fixed-mapping successor ADOPTED, fit-confirmed P13x"), bottleneck ranking
   re-checked (attention_head's +3.8% standalone may move it).
4. **Docs**: `fpga_resource_budget.md` SMEM row → fit-confirmed; `timing_reference_traces.md`
   only if an SMEM reference trace states degree-based cycles (audit; ambiguities flagged, not
   silently matched); `trace_and_perf_counters.md` counter semantics follow the sim change.

### Phase 4 — Full verification ladder on production RTL

Rebuild the 282-test suite's SMEM portion against the frozen design:

- **L1 (spec-derived, adversarial — test-author):** new SVA for `smem_route_detect` (verdict ⟺
  family membership — including a SymbiYosys bounded-equivalence check against an
  assertion-only golden function, the one rung that can catch an error the sim shares),
  `butterfly_net` routing correctness per mode, drain no-loss/no-dup/highest-lane-winner,
  schedule properties (busy window, wb-readable cycle), grant contracts carried over from the
  existing `smem_unit_sva` (acquire race, port-busy predicates, quiescent), X/reset discipline,
  both `--x-assign` modes.
- **L2:** SIMT-face replay remains **deferred to LD/ST bring-up** (unchanged standing note —
  the boundary trace carries no SHLD/SHST stream). The streamer/engine faces stay covered by
  the cluster-level tensor boundary traces, recaptured AFTER Phase 3 realignment.
- **L3:** lockstep vs the realigned C++ `SharedMemoryUnit` (fixed-mapping now the only model):
  constrained-random address vectors weighted toward family boundaries (single-bit offsets,
  carry offsets, force/XOR mixes, partial masks), backpressure storms, grant contention.
- **L4:** the P13 result stands as the unit's fit assertion; re-run only if Phase 4 changed
  logic. `UNTESTED.md` `SYNTH-PENDING` entries cleared.

### Phase 5 — P12 unhold + closeout

Composed `tensor_smem_cluster` fit with the new unit (P12's expected.json re-derived: M10K
86 or lower per the packing question; the three cross-module legs it names — fill address out,
fill data back, acquisition round trip — re-measured). The known tensor-half residual (the
global `stall` CE broadcast gating 150 MHz) stays a separate, already-registered item. Then:
`project_status.md` closeout rewrite, this plan → `archived/`.

## Companion items (non-blocking, tracked here for visibility)

- **Kernel retune of the repack transposes** (`mlp_forward`, `attention_head` P-repack) to
  family patterns under the new cost model — software, post-Phase-3, owns the residual
  +3.8%/+19.7% standalone deltas.
- **LD/ST + AGEN RTL bring-up** eventually relocates the detector to true AGEN time and lights
  up SIMT-face L2 replay; the detector module boundary in Phase 1 is drawn for that move.

## Risks

| Risk | Mitigation |
|---|---|
| Routability recurrence at the write-network hub (P11's failure mode) | P13a/P13b probe pair isolates the delta; fallback ladder is pre-agreed and single-probe-cheap. |
| Detector cone too deep for one cycle at 150 MHz | Verdict computed at the FIFO input stage, never in the bank-access path; worst case it gets its own pipeline cycle inside the existing envelope (FIFO push-side latency, not occupancy). |
| M10K count shifts under shared-address packing | Not a failure — a budget-row correction; pinned as an explicit probe question so it can't pass silently. |
| Mid-network pipeline register needed (Fmax) | Occupancy is unchanged; +1 latency is a small-divergence-policy candidate with an existing sim knob; flag to user before adopting. |
| Sim/RTL predicate drift | Phase 0 freezes one predicate in one place on each side before any capture exists; L1's formal equivalence check is the standing guard. |

## Staffing

Staffing per the Orchestration Model in `CLAUDE.md` (shaped to this plan): implementation
phases (1, and the Phase-3 sim/doc mechanical edits) go to implementation subagents; the
validate agent runs the L0 gates, probe submission/polling, and bench sweeps; test-author
writes Phase 4's L1 adversarially from the rewritten spec, never from RTL behavior. The
non-mechanical audit points reserved for direct review: the Phase-0 predicate decision, the
P13 GO/NO-GO reading, and the §5.7 rewrite.
