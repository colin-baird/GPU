# Epilog overlap: relaxed TMEMRD interlock + double-buffered TMEM

**Thesis.** Delete the `TMEMRD` auto-interlock (a hardware guarantee) in favor of the
software `TWAIT` wait-group discipline (a contract), double `tmem_rows` 256 → 512 so
each warp owns two accumulator parities, and restructure `matmul_shared`'s fused
epilogs to run in the shadow of the next tile's TMMAs. This attacks the largest
remaining prefill bottleneck: **epilog serialization inside the matmul launches,
~875k cycles/layer above the array floor** (measured 2026-07-26 post-copy-engine;
per-layer matmul class 2.644M vs a 1.769M pure-array floor, `twait` 10.7M of the
48.1M-cycle prefill).

**Why now.** The copy engine (`swiftly-ferrying-osprey`) closed the operand side —
the four per-layer matmuls run at 95–96% of array peak *during their compute
windows*, and the lm_head narrow-M step (commit 49aad39) closed the padding side.
What remains on the matmul stages is output-side: results cannot leave TMEM while
the same warp has tensor ops in flight, so every fused epilog costs a full
`gpu_twait()` drain with the array idle. The fc1 GELU epilog alone is ~483k
cycles/layer of MUL/SFU work — units that are otherwise near-idle during matmul
stages and could run entirely under the array.

## Locked decisions (user, 2026-07-26)

1. **Relaxed `TMEMRD`**: legal at nonzero outstanding-tensor count. Software must
   structure `TWAIT imm` so it never reads a row with a pending same-warp write.
   Rationale: the orchestrator FIFO's per-warp program-order retirement (spec
   §4.6.1, already a recorded RTL obligation from the wait_group work) makes
   `outstanding == k` mean exactly "all but the newest k ops have retired" — a
   precise row-safety predicate for regular loops. This mirrors the copy path's
   `CPWAIT` philosophy verbatim (§4.3: the copy counter "gates nothing else").
2. **TMEM 256 → 512 rows, cost accepted.** Per-bank 256×32b (one M10K) becomes
   512×32b (two M10Ks): TMEM 32 → 64 M10Ks, budget ~190 → ~222 of 557. **No ISA
   change**: the row immediate is already 12-bit with `& 0xFFF` wrap and a defined
   clamp at `tmem_rows` (§7.1); only the config default and clamp bound move.
3. **`TMEMST` is REJECTED** (recorded analysis, this conversation): its drain rate
   is no better than the register path (~1 row/cycle either way); the row-reuse
   sequence `TMMA(N) → TMEMST(N) → TMMA(N+1, same rows)` puts the burst on the
   array's critical path; and the epilog math must happen in registers regardless,
   so TMEMST forces a TMEM→SMEM→`SHLD`→GPRF round trip plus write-port contention
   against the copy engine's absolute priority. Its only advantage — avoiding the
   TMEM capacity cost — is moot once decision 2 pays that cost. Do not resurrect
   without new evidence (e.g. TMEM capacity becoming binding for wider n_blocks).
4. **Warp specialization not pursued** — same TMEM-area cost as decision 2 with a
   much larger kernel rewrite; it remains the fallback if issue-bandwidth
   contention (risk 1) caps the same-warp overlap.

## Contract change (spec deltas, Phase 1)

- **§4.3 scoreboard gates**: delete the `TMEMRD` clause ("ineligible while its own
  warp's counter is nonzero"). Replace with: `TMEMRD` issues like any ALU op; a
  `TMEMRD` of a row targeted by any of the issuing warp's *own* not-yet-retired
  tensor ops returns an **UNPREDICTABLE** value (contract language mirroring
  engine-written SMEM under `CPWAIT` discipline). Cross-warp rules are unchanged
  (TWAIT→BARRIER idiom, §2.5/§9.1).
- **§7.1 TMEM**: sole-reader paragraph updated (auto-interlock reference →
  software discipline); read-during-write of a *different* row is defined and
  already exercised cross-warp today; `tmem_rows` default 512.
- **§8 counters**: outstanding-tensor counter semantics unchanged; note that it is
  now the *only* mechanism ordering same-warp reads (via `TWAIT`).
- **RTL obligation (new)**: TMEM banks must service one orchestrator write and one
  `TMEMRD` read per cycle to *different* rows (1R1W BRAM — already implied by
  cross-warp traffic; now load-bearing for same-warp overlap). Same-row
  simultaneous read/write may return anything (matches UNPREDICTABLE).
- `kernel_cc_programming_model.md` + `gpu.h` HARDWARE TRUTHS: the new discipline,
  with the parity idiom as the worked example.

## The sim hazard checker (Phase 0 — the safety net)

The failure mode of a contract violation is **silent numerical corruption in RTL
that the simulator would never show**: the functional model executes in program
order, so a kernel that reads a pending row still gets the "right" answer in
simulation. That is exactly the model-drift shape the tensor bank census guarded
against, and it gets the same treatment:

- Timing model tracks, per warp, the set of TMEM rows with enqueued-but-unretired
  writes (orchestrator FIFO entries expand to row ranges: TMMA = 16 rows from its
  effective row, TMEMLD/TMEMZ = 1). On `TMEMRD` issue, if the row is in the
  issuing warp's pending set, count `tmemrd_hazard_violations` (Stats) and, under
  a config flag (default ON in tests), **fail loudly** (panic-equivalent).
- This is simulator-side observability, NOT hardware: RTL keeps only the counter.
  The checker is the permanent regression guard that shipping kernels honor the
  contract.
- Phase 0 lands it observation-only *with the interlock still in place*: the count
  must be zero everywhere (the interlock makes violations impossible), proving the
  checker itself is quiet before it becomes the enforcement mechanism.

## Phases

### Phase 0 — hazard checker + baselines
Checker (observation-only) + `tmemrd_hazard_violations` counter + a
`tmemrd_issued_nonzero_count` counter (must be 0 today: every shipping kernel
drains before reading — this is the inertness proof for Phase 1). Capture
baseline workload RESULT lines + real prefill/decode-step numbers.
- **Gate:** zero on both counters across ctest + all 23 workload benches; benches
  cycle-identical (counters only). Docs: `trace_and_perf_counters.md`.

### Phase 1 — kernel drain discipline, then interlock removal

**AMENDED after the Phase-0 finding (2026-07-26).** The original premise —
"every shipping kernel TWAITs to 0 before TMEMRD, so gate deletion is inert" —
is **false**. The Phase-0 checker, run with the gate experimentally disabled,
measured 453 `tmemrd_issued_nonzero_count` / 386 `tmemrd_hazard_violations` on
`matmul_shared_cc_bench` alone: the kernels *lean on the auto-interlock as
their drain mechanism*, exactly as `gpu.h`'s hardware-truths taught ("no
explicit `gpu_twait()` is needed before a same-warp readback"). Deleting the
gate without kernel changes would trip the fatal checker across the tensor
benches. The phase therefore splits:

**Phase 1a — explicit drains, interlock still in place.** Insert
`gpu_twait()` (or the tightest correct wait-group) immediately before every
same-warp TMEMRD sequence in every TMEMRD-using kernel: the `kernel_cc`
examples (matmul_shared incl. all MM_FUSE/MT16 variants, gemv, fla,
mlp_forward, attention_head, attention_decode, gemv_ragged if applicable) AND
the `.S` reference kernels / `tests/common/tensor_isa_macros.inc` (the parity
canaries must honor the new contract too). Rewrite the `gpu.h` hardware-truth
and `kernel_cc_programming_model.md` guidance: the drain before readback is
now SOFTWARE'S obligation. Semantically redundant under the existing
interlock, so outputs are bit-exact by construction; the extra TWAIT issue
slots may shift cycles marginally.
- **Gate:** full ctest green; all benches bit-exact; `bench_compare` deltas
  reported and accepted only if ≈0 (a few cycles per epilog site).

**Phase 1a result (2026-07-26): COMPLETE.** Drains inserted at 9 sites
(4 kernel_cc epilogs incl. both matmul_shared epilog macros; 4 `.S`
references; attention_head verified already-drained by its phase-closing
`gpu_twait()`s — comment recorded). All other kernels grepped clean of
TMEMRD. Gate-off experiment (throw-on-nonzero-count, dominating both
counters): **zero across every bench, and gate-on vs gate-off cycle counts
bit-identical across all 20 benches** — the interlock is dead logic; 1b is
provably inert. ctest 128/128 incl. the three real GPT-2 gates. Deltas ≤0.5%
(matmul_shared_cc −48, mlp −97, `.S` refs +75/+10 — nothing to hide under
the drain there). **Placement finding for Phase 3:** a drain at the epilog
*call site* cost +293 cycles; moving it after the per-column bias/M loads
(immediately before the first TMEMRD) turned −48 — the drain's shadow must
swallow the epilog's own DRAM loads. **1b scope widening:** three more test
files construct TMEMRD-at-nonzero-count and need rewriting alongside
test_twait_interlock.cpp: `test_warp_scheduler.cpp:195`,
`test_reference_traces.cpp:610`, `test_twait_wait_group.cpp:295,346`.

**Phase 1b — interlock removal + contract.** Delete the gate
(`warp_scheduler.cpp:103–110`); spec deltas above; checker's fatal-under-test
mode ON everywhere. Rewrite the affected `test_twait_interlock.cpp` cases:
"TMEMRD right after a TMMA (no TWAIT) is held at issue" becomes (a) TMEMRD to
a **disjoint** row issues immediately at nonzero count and returns the
committed value; (b) TMEMRD to a **pending** row trips the checker (fatal and
non-fatal modes). New test: wait-group partial drain then read of the retired
prefix. Targeted unit tests for the tracker (positive path now exercisable);
remove the Phase-0 `UNTESTED.md` entry.
- **Gate:** full ctest green; all benches **cycle-identical to Phase 1a**
  (post-1a, every read follows an explicit drain, so the gate is dead logic —
  verified by `tmemrd_issued_nonzero_count == 0` across the suite with the
  gate deleted); doc walk.

**Phase 1b result (2026-07-26): COMPLETE.** Gate deleted; checker fatal by
default (`--tmemrd-hazard-fatal=false` is the opt-out). Spec §2.2.1/§4.3/
§7.1/§8 + Appendix A carry the UNPREDICTABLE contract and the new 1R1W TMEM
bank RTL obligation; spec greps clean of "interlock". Four test files
rewritten to the new semantics + new `test_tmem_hazard_tracker` (6 unit + 2
end-to-end cases; positive path covered, UNTESTED entry removed);
`timing_reference_traces.md` E4 re-derived both ways (no-gate disjoint-row
issue; TWAIT-supplied ordering). Gates: ctest **129/129** incl. real GPT-2;
23/23 workloads **cycle-identical to Phase 1a**; counters zero suite-wide.
**Deferred hygiene (Phase 5):** pre-existing E1 drift in
`timing_reference_traces.md` — doc derives single-TMMA completion C=40, test
asserts 44 via the operand staging buffer's 4 fetch cycles; the doc's E1
predates the staging buffer (not an egret artifact).

### Phase 2 — `tmem_rows` 512
Config default + validate bound; clamp tests extended to the 511/512 boundary
(`test_tmembase.cpp`); `fpga_resource_budget.md` TMEM row (32 → 64 M10Ks, total
≈222/557).
- **Gate:** cycle-identical everywhere (rows 256–511 untouched by any kernel);
  budget doc updated.

**Phase 2 result (2026-07-26): COMPLETE.** `tmem_rows` 256 → 512; every
consumer already read config (no hardcode stragglers); clamp-boundary tests
added at the shipping default (test_tmembase 13 cases, tracker 9); spec
§3/§5.1/§7.1/§9.1/§10 updated (upper 256 rows described as the reserved
second parity, unused by the single-parity kernel form); budget doc TMEM
32 → 64 M10Ks, total ≈222/557 (~40%), with a new "why this doubling is NOT
free" subsection. Gates: ctest 129/129; 23/23 workloads cycle-identical to
Phase 1b; counters zero. **Deferred hygiene (Phase 5):**
`perf_sim_arch.md`'s unit-test table is missing rows for 16 pre-existing
test files (incl. test_tmembase, test_twait_wait_group, the five
test_panic_*).

### Phase 3 — `matmul_shared` shadowed epilog (the deliverable)
Per-warp TMEM area doubles: `gpu_set_tmem_base(64*w)`; accumulator parity = row
offset +32, flipped per SM-tile (mirroring the SMEM parity in `a_off`/`b_off`
bit 13). Round-loop restructure, building on the existing cross-tile pipeline
(which already pre-stages tile N+1's round-0 operands during tile N's last
round): after tile N's last TMMA batch, enqueue tile N+1's `TMEMZ`+round-0 TMMAs
into the other parity, `gpu_twait_group(<count of tile-N+1 ops in flight>)` —
which guarantees every tile-N op has retired — then run tile N's fused epilog
(TMEMRD from the retired parity + requant/GELU/resid + stores) while the array
executes tile N+1. Behind an `MM_SHADOW_EPILOG` DEFINES toggle, default OFF until
Phase 4; composes with MM_FUSE 0–3, MM_MT16, MM_SIMT_STAGE (build matrix in the
CMake variant list, CTests per combination actually shipped).
- **Gate:** bit-exact in every registered config (the bench self-checks + the
  hazard checker fatal); `bench_compare` — hard gate is no-regression on every
  bench, the matmul default shape and workload shape reported with the
  tensor-idle / twait / MUL+SFU-busy deltas. REQUIRE_SPILL_INTERLEAVE must stay
  clean (register pressure is risk 2; a bail fails the build loudly).

**Phase 3 result (2026-07-26): COMPLETE — and the PAUSE POINT (risk 1) FIRED.**

The shadowed epilog is implemented, correct, and **ships default-OFF**:
`MM_SHADOW_EPILOG=1` builds for classic/MT16/SIMT/fused-plain/gelu/resid, all
bit-exact (8 new matmul CTests + 2 prefill-synth CTests + real prefill both
ways, argmax 262), hazard violations 0 everywhere, `=0` `.text` byte-identical
to pre-change, REQUIRE_SPILL_INTERLEAVE clean, largest shadow ELF 77% of IMEM.

*Parity mechanism as landed* (deviates from the plan's fixed-wrap-immediate
sketch, which is unsound — the previous parity's displacement alternates in
SIGN as the base flips, so no single literal serves both): the base register
always names the parity being ACCUMULATED (round loop, TMEMZ, and epilog keep
literals 0..31 unchanged — zero epilog duplication); only the tile-boundary
launch names the other parity (±MM_PAR_ROWS, warp-uniform branch on q&1);
`mm_set_tmem_base_q()` is a 16-arm literal switch. Negative row literals are
now a sanctioned §2.2/§7.1 idiom (gpu.h hardware-truth 4).

*Measured outcome:* overlap delivered **0% of the ~10.5M ceiling** — shadow=1
REGRESSES: real prefill 48.115M → 48.446M (+0.69%), standalone +0.7–2.8%,
even though `twait` fell 17–53%. Mechanism (measured, not inferred): at 8
resident warps, cross-warp switching ALREADY hides the per-warp drain; the
above-floor time in the matmul class is the fused epilogs' own MUL/SFU/issue
work plus A-staging fetch. Holding a second tile in the orchestrator FIFO
deepens occupancy (+23–43% fifo-full stalls), interleaves warps' TMMAs more
finely, and collapses the streamer's SINGLE-ENTRY A-tile reuse 58% → 35%
(+17k stage-fetch cycles on fc1), landing directly on tile-cycles (~97% of
total at production shapes). The plan's premise — that the 875k/layer above
floor is drain serialization — is falsified for the 8-warp regime.

*Recorded levers, in order:* (1) **streamer A-tile buffer depth** (per-warp or
2-entry) — the concrete hardware prerequisite this measurement exposes for
same-warp pipelining ever paying; (2) warp specialization (locked decision 4's
fallback); (3) accept ~48.1M and attack attention/LN instead. USER DECISION.

*Scope additions accepted by the orchestrator:* (a) `divergence_pass.py`
span-estimate fix — line-counting → machine-WORD counting — after a
reproduced SILENT MISCOMPILE: GAS relaxes a far `.insn b` SETRPC (>4 KiB) by
inverting funct3 5→4, which decodes as TWAIT 0, plus an unconditional `j`
past the bracketed region (all-zero output, no panic). The pass's span check
now errs high; the false "assembler B-fixup overflow is the backstop"
docstring corrected; 18/18 pass tests; no false positive across the repo.
(b) `--shadow-matmul` prefill-chain plumbing (the only bit-exact gate for the
fused shadow ELFs). *Deliberate duplication recorded:* the non-shadow round
loop keeps its staging inline — consolidating through the shared macro
perturbs -O1 allocation and breaks `=0` byte-identity (comment in kernel).

### Phase 4 — flagship propagation + default flip
**NOT EXECUTED — obviated by the Phase-3 pause point.** The flip condition
("iff every bench holds") is decisively unmet; the fused shadow ELFs exist
and stay gated by the synth-chain CTests as regression armor. Real-mode
decode gates for shadow=1 are moot while the toggle is off.
Rebuild the fused ELF variants with `MM_SHADOW_EPILOG`; real GPT-2 gates: prefill
logits bit-exact (argmax 262), decode-step 111 stage gates + 32-step trace exact;
perf capture fixed + dramsim3. Flip the toggle default if and only if every bench
holds or improves; record the per-stage before/after (qkv/fc1/fc2/proj) and the
new prefill bottleneck ranking.
- **Gate:** ctest full, 23/23 workloads, real modes bit-exact, `bench_compare`
  clean; README/CLAUDE.md/onboarding numbers refreshed.

### Phase 5 — consolidation + closeout
Consolidation review over the range; deferred-hygiene log; plan result sections
filled; memory updates.

**Phase 5 result (2026-07-26): COMPLETE.** Consolidation review over
3f83a41..HEAD: no blockers, no dead code from the gate deletion, CMake lists
clean, UNTESTED handled correctly, all three deliberate-duplication
justifications verified to hold. Applied: 5 stale-interlock/geometry comment
fixes (warp_scheduler, test_scoreboard, gpu.h row-literal range — now states
the sanctioned −2048..2047 with the wrap idiom — matmul_shared header, spec
§10 "default 128" pre-existing drift), the MM_STAGE_ROUND comment correction,
divergence-pass docstring latent-gap TODO, and the missing
`matmul_shared_simt_shadow_w1` CTest (suite → 140). The deferred
reference-trace debt was re-derived clean-room (not egret's drift — it
predates the staging buffer): E1 completion 40 → 44 (each hop spec-cited,
flags E-a/E-b restructured with the sum-not-split correction), E5's concrete
C/ADDI numbers, E6 rewritten to the 5-cycle fill-window ownership contract,
stale E4 summary rows (43 → 48), plus an honesty note that the re-derivation
was post-hoc, downgrading "resolved" to "consistent with". perf_sim_arch's
unit-test table gained the 16 missing rows.

**Deferred hygiene (recorded, not done):** the ~127-line TensorFixture/
encoder block now exists in 3 sim test files (test_twait_interlock /
test_twait_wait_group / test_tmem_hazard_tracker) with a TWAIT()-signature
drift between the first two — hoisting must first reconcile
rv32_encode.h:13's file-local-mnemonics rationale. Two cosmetic
reference-trace nits (P2's "see E2" naming, E1's legacy "E-follow-on"
phrase).

## Final state

All six phases committed. The architecture carries the relaxed-TMEMRD
contract permanently (spec, checker, kernel discipline, tests); TMEM is 512
rows; MM_SHADOW_EPILOG exists, is fully gated, and ships OFF. Prefill
remains 48.1M cycles (the egret range is perf-neutral by design: every
phase gate was cycle-identity except 1a's ≤0.5% drain shifts). The effort's
measured verdict: same-warp epilog overlap does NOT pay at 8 warps because
warp switching already hides the drain and deeper FIFO occupancy poisons
the streamer's single-entry A-tile reuse. THE recorded next levers:
(1) streamer A-tile buffer depth (hardware, prerequisite for any same-warp
pipelining payoff), (2) warp specialization (software, large rewrite),
(3) accept and attack attention/LN instead. User decision.

## Measured expectations (report, don't promise)

Ceiling: ~875k/layer × 12 ≈ **10.5M cycles** of epilog-above-floor, of which the
overlappable share is bounded by (a) issue bandwidth — the epilog stream now
competes with staging-descriptor issue and TMMA enqueue in the same warps — and
(b) MUL/SFU throughput (GELU: ~221k MUL + ~129k SFU busy per layer, against units
mostly idle in matmul windows today, so (b) should not bind). Honest outcome
range: prefill 48.1M → ~40–45M. The attention stages (10.2M, 3% tensor-busy) and
LN (3.4M) are untouched by design and become the next ranking.

## Risks & pause points

1. **Issue-bandwidth contention eats the overlap.** If Phase 3 measures < ~30% of
   the per-layer ceiling, PAUSE and write up — the recorded fallback is warp
   specialization (locked decision 4), not ad-hoc issue-width hardware.
2. **Register pressure.** The shadowed epilog holds parity state + epilog
   temporaries live across the TMMA-enqueue region in a kernel already at the
   allocatable budget. REQUIRE_SPILL_INTERLEAVE bails loudly; the mitigation
   toolbox is the file's existing discipline (rematerialize swizzles, branchless
   selects, pinned walk state).
3. **Checker false positives** on the parity `TMEMZ` burst (tile N+1 zeroing rides
   the FIFO while tile N's epilog reads the other parity — disjoint rows by
   construction; the checker validates exactly this).
4. **Barrier interaction.** The staging visibility barriers (CPWAIT→BARRIER) are
   all-resident-warp; a warp deep in its epilog delays co-warps' next staging
   round. The round structure already tolerates this shape (epilogs were longer
   before fusion); Phase 3 reports `barrier` stall deltas.
5. **Decode/MT16 variants.** MT16's 16-row sub-tile parity is +16 rows; decode's
   M-padded launches inherit whatever the fused ELFs do — Phase 4 gates cover it.

## Non-goals

- **`TMEMST`** (rejected, decision 3 — keep the analysis, not the option open).
- **Warp specialization** (fallback only, via pause rule).
- **ISA changes** — no new instructions, no encoding changes; `imm12` already
  spans 4096 rows.
- **Attention/LN restructure, row-masked TMMA / narrow-M hardware** — separate
  efforts (the latter's case is decode, per the lm_head DDR3 wall measurement).
