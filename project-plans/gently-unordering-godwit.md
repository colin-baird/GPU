# Undefining same-byte store collisions: the priority merge becomes an AND-OR (`gently-unordering-godwit`)

**Status: EXECUTED 2026-08-09 — contract landed and corpus-proven (25/25
benches + 38/38 flagship gates clean under the fatal collision checker);
merge rewritten to the order-free AND-OR; all refits pass. THE AREA THESIS
BELOW IS FIT-REFUTED: the AND-OR is area-neutral at composed scope (P23
−182 / P27 +233, noise band; standalone +519) — the ALM's fracturable 6-LUT
folded the priority gating nearly free, and both the geometry model and the
yosys directional carried the wrong sign. What the change measurably bought
is timing (P18 floor −1.712 → −1.204, the binding compose family relieved
to second place) and the simpler order-free contract. USER DECISION: the
AND-OR datapath is KEPT on those grounds. The projected-recovery framing
below is retained as the planning record; the verdict register carries the
refutation.**

**Thesis.** `l1_data_array`'s per-byte 8-way priority merge is the memory
system's largest single network — ~54% of the unit's combinational ALUTs
(~6,000 of 11,040, ~4,650 ALM) — and almost all of that pays for the
*last-wins ordering*: each lane's contribution term carries the negated hit
terms of every higher lane. The new architectural rule deletes the ordering:
**when two or more active lanes of one warp store name the same byte, the
stored value is UNDEFINED — unless every colliding lane writes the same
value for that byte, in which case that value is stored.** The hardware
becomes a flat per-byte AND-OR (the gather cone's structure, ~0.34 LUT per
bit-term), which satisfies the carve-out inherently (OR of equal values is
the value) and costs ~2,100–2,500 ALUT against today's ~6,000. Projected
recovery ≈ 2,700–3,000 ALM: the data array → ~6K, the LSU → ~14K (~33% of
device), built clusters → ~93%. Same-byte collisions are an anti-pattern in
the kernel corpus (validated below, not assumed); non-colliding behavior —
different bytes of one word, cross-beat ordering, byte enables — is
untouched.

## The contract (spec §5.2, replacing the highest-lane rule)

- Two or more active lanes of one store naming the same **byte**: the
  stored value for that byte is **undefined** — it need not equal any
  lane's written value (an OR can fabricate a byte nobody wrote) — unless
  **all** colliding lanes write the same value for that byte, in which case
  that value is stored. The rule spans the whole warp store, within and
  across beats.
- Lanes writing different bytes (of the same word or line) are not a
  collision; all land exactly.
- The functional model remains deterministic (ascending lane order —
  highest lane wins), which is one legal outcome under the contract, and
  gains a **fatal hazard checker**: a same-byte collision with differing
  values faults at store execution (the TMEM-readback precedent — the
  anti-pattern becomes software's stated obligation, never a silent
  sim-vs-RTL divergence). The timing model is data-free and unchanged.
- §5.7's shared-memory scatter pins the same highest-lane rule with its own
  winner-tree hardware; extending this contract there is a **named
  follow-on, out of scope here** — the SMEM unit is settled with a full
  authored ladder, and its winner-tree share should be decomposed (the
  l1_data_array method) before reopening it. §5.7 gains a forward note
  only.

## Scope

**Part A — sim + spec + corpus proof (one agent):** the §5.2 rewrite (and
the §5.3 *Write hit* / compose-rule text that restates the winner
convention); the functional-model hazard checker + its Catch2 coverage; the
kernel_cc programming-model contract sentence; and the **corpus sweep** —
the full workload benchmark suite plus the GPT-2 flagship gates run with
the checker armed, proving zero collisions in every shipped kernel. A trip
is an escalation (kernel fix or rule revisit), not something to absorb.

**Part B — RTL + TB re-derivation (one agent):** the FABRIC-B per-byte
merge rewritten priority → AND-OR (data side; the enable OR is already
order-free), zero schedule change — a combinational swap inside the same
stage; the `l1_data_array` header re-derived, **including the fill-mux
misalignment fix** the decomposition found (the header claims the fill
write port carries "no mux on the data"; the code carries a line-wide 2:1 —
correct the prose, the datapath itself is out of scope); the three smoke
suites' same-byte collision cases re-derived to the new rule (equal-value
collisions land; differing-value collisions mask the colliding byte from
comparison while asserting every adjacent byte and every other lane exact —
the undefined byte must not become an untested line).

**Part C — refits + closeout:** P18 (the data array — floor gate −2.0
retained; the ALM recovery is the headline, and the historically-worst
compose family should shorten), P23 and P27 (composed numbers), docs,
consolidation review, commit. **Explicitly deferred, named for later:** the
compose-rank revisit (a 2-level AND-OR may no longer need the mid-cut —
a schedule change, its own campaign), the fill write-port mux (~890 ALM),
the `payload_q` residency, and the §5.7 SMEM extension.

## Expectations to hold the refits against

Merge ~6,000 → ~2,300 ± 400 ALUT; entity ~8,546 → ~5,600–6,000 ALM; regs
unchanged (no rank moves); 32 M10K / 0 MLAB / 0 DSP unchanged; slack at or
better than the −1.31..−1.71 noise band (the AND-OR is shallower than the
priority chain the band was measured against). A regression in any
untouched family is a finding.
