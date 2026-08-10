# Banked L1 lane↔line port — RTL adoption (`quietly-quartering-quail`)

## Context

The `abundant-enchanting-rocket` study measured the 4-bank / 8-lane single-bank L1 line
port at **zero cycle cost suite-wide** under the floored charge, and its fixed-phase
follow-up measured the **phased** beat formation (fixed lane phases 0–7/8–15/16–23/24–31,
one beat per touched bank per phase, no early exit, beats = Σ_p max(1, banks(p)) ∈ [4,16],
quarter mapping mandatory) at +0.2–0.4% on the GPT-2 flagships — the entire cycle value of
the dynamic beat-packing hardware being `embedding_gather` +8.7% and `attention_head`
+1.1%. The user adopted **banked + phased + quarter** (2026-08-09). This campaign makes it
the architecture: sim defaults flip, spec §5.2/§5.3/§5.3.1 are rewritten, and the RTL
lane↔line datapath is narrowed to the one-quarter-slice port. The ALM saving is the
motivating hypothesis and is priced only by fit (P18-refit lesson: never price a mux
network by gate arithmetic).

Vocabulary: the RTL uses **quarter** (`QUARTERS = 4`, quarter id = `off[6:5]`) for the
new address-level concept; `l1_bank_array`'s per-word "banks" are an unrelated structure
and keep their name. The spec defines the architecture as four 32-byte quarter banks.

## Design decisions

1. **Sequencer** (`l1_data_array`): at grant, a mask-qualified 4×4 quarter-presence
   matrix (`pres[p][b]` = any active lane of phase p with `off[6:5] == b`) is registered
   at the grant edge, outside the `cmd_stall` cone. Walk state = phase one-hot
   `sel_ph_oh_q` (keeps the 4:1 operand-mux role) + `rem_q[3:0]` remaining quarters of
   the current phase. Each beat serves the lowest remaining quarter; a phase advances
   when none remain; an empty phase still costs its one beat (no early exit);
   `sel_last = sel_ph_oh_q[3] && phase_done`. **FILL loads identity presence** (phase p →
   quarter p, fixed 4 beats — a mask-derived presence would be empty and break the skid
   pop contract).
2. **Walk order is normative**: phases ascending, quarters ascending within a phase
   (cross-beat overwrite order is observable at the Avalon face for §5.2-undefined
   bytes).
3. **Riders** `qsel` / `srv` (served lanes = phase lanes ∩ served quarter) / `last` ride
   the existing sel→bg→md delay chain; the compose-stage quarter one-hot `md_q_oh_q`
   replaces `md_oh_q` at the fill-BE and store write-enable sites.
4. **Datapath narrowing**: gather = shared 4:1 quarter select of the held line
   (`rd_src[255:0]`) + per-lane 8-way word AND-OR (was 32-way over 1,024 b — the
   P23/P27 violator family); store compose merges 32 bytes × 8 lanes into
   `q_data`/`q_be`, written `{QUARTERS{q_data}}` with byte enables placed by
   `md_q_oh_q` (the fill's replicate-and-enable shape). Result rank gains per-lane write
   enables. Tap port shape unchanged (narrowing it is a deferred follow-on).
5. **Controller becomes shape-agnostic** (`lsu_l1`): new array output `tap_last_q`; the
   `TAP_LAST` tap counter is deleted, replaced by `tap_seen_q` (first-tap detect) and a
   launch on `ar_tap_valid_q && ar_tap_last_q`. RDW/conflict terms are stage-occupancy
   held and self-extend over the variable window.
6. **`parameter bit BANKED = 1` on `l1_data_array` only**, legal only at the quarter
   shape (BEATS==4, BEAT_LANES==8, LINE_WORDS==32). BANKED=0 is today's unconditional
   walk — the sim's OFF anchor. Single-source sequencer; only the two datapath cones
   generate-split. Lint variants: `l1_data_array_one_beat` gets `-GBANKED=0`; a new
   `l1_data_array_unbanked` variant + TB build anchors the OFF shape at default geometry.

## Phases and gates

**Phase 1 — adoption contract (sim + docs).** Sim defaults flip to
banked+phased+quarter (env knobs and the OFF path kept; default-assuming tests pinned
explicitly); the UNTESTED-L18 priority test (FILL > secondary drain > cmd under mixed
beat counts) is authored; spec §5.3 *Read hit* / §5.2 compose note / §5.3.1 *Port
model*, write-around, and chain-drain text rewritten (walk order pinned);
`timing_reference_traces.md` line-port pin note re-derived; `project_status.md` adoption
verdict + flagship footnote; UNTESTED L18 update. **Gate:** full build; `check` green;
same-tree env A/B sweep — OFF env byte-identical to pre-change, default sweep matches
the Phase B phased record.

**Phase 2 — tap-termination refactor (behavior-neutral RTL).** `tap_last_q` added
(fixed-walk derivation), controller counter deleted, cluster wiring, TB/probe
pin-throughs, `rtl_arch.md`. **Gate:** L0 tree-wide all variants; every existing TB
green unchanged, both `--x-assign` modes.

**Phase 3 — the banked walk + datapath narrowing.** Design decisions 1–4 + 6; `lsu_l1`
header timelines rewritten in terms of N (constants exact when each phase stays in one
quarter; fill constants unchanged); CMake variants; TB survival scope per the
exploration-window policy (schedule-aware reference in `tb_l1_data_array` + six new
smokes; `tb_lsu_l1` `make_cmd` → packed identity offsets + one 8-beat-store case;
cluster TB constants verified + one scattered smoke); UNTESTED window entries
(`l1_data_array` REOPENED), `fpga_resource_budget.md` pending-requirement block,
Test-Yield Log rows. Consolidation review over the full diff before the commit.
**Gate:** L0 incl. unbanked/one_beat/wide_beat; all TBs both x modes.

**Phase 4 — fit rounds (tier 2, async).** New rounds of **P18 / P22 / P23 / P27** (P22 because `lsu_l1`'s tap termination changed in Phase 2)
(pre-registrations updated before submit; hard equalities m10k 32/40/85, mlab 188,
dsp 0; P18 slack ≥ −2.0 stays the live gate; ALM is the measurement). SYNTH-PENDING
entries at submit. **On harvest: user checkpoint on the ALM verdict** (accept / iterate
/ revert — revert is cheap via BANKED=0 + the sim OFF path). Post-verdict commit:
harvest annotations, budget fit-confirmed numbers, status verdict, SYNTH-PENDING clears.

**Phase 5 — settle & window close (not executed here).** Timing closed + fit harvested
+ the one-time sim realignment ⇒ full ladder rebuild (directed walk suites, SVA,
mutation arms, L2 recapture — needs the coalescer↔cache boundary capture, which does
not exist yet — L3 lockstep vs the banked sim model) and the timing-claims test-author
dispatch against the final shape.

## Falsifiable timing claims (for the settle-phase test-author dispatch)

Claims 1–10 of `abundant-enchanting-rocket.md` § *Falsifiable timing claims* carry over
with the charge fixed to the phased form, plus:

11. The walk visits phases in ascending order and quarters in ascending order within a
    phase; each beat's served lanes are exactly (phase lanes ∩ active ∩ served quarter).
12. An empty phase costs exactly one beat with an all-clear tap (store) / no result-rank
    write (load).
13. `tap_last_q` asserts on exactly the final tap beat of every scatter, and
    `mem_wr_req_valid_q` launches on it, for every N ∈ [4,16].
14. FILL presence is identity regardless of `ar_mask_q`: every install run is exactly 4
    beats / 4 skid pops.

## Risks / watch items

- **Area may refuse to fall** (P18 AND-OR precedent: an apparent win landed +1,529
  ALUT). Wide pre-registration; the user checkpoint owns the verdict.
- **Timing direction uncertain**: gather depth roughly neutral (4:1 + 8:1 ≈ 32:1);
  watch `rd_src` (the 256-bit quarter slice) fan-out, the presence-load cone at the grant edge, and the extra
  LUT level in `sel_last` against the 0.8 ns cushion above P18's −2.0 floor.
- **[4,16] occupancy**: write-record occupancy stretches to N+6; a fill can wait behind
  a committed 16-beat op (matches the sim — no preemption). Fill runs are immune via
  identity presence; the skid underrun trap covers regressions.
- **X-discipline**: presence mask-qualified; `sel_qsel` defaulted on empty beats;
  `rem_q`/`pres_q` no-reset, qualified by `sel_valid_q`; both x-assign modes must agree
  on every checked observable.
- `tb_lsu_l1`'s random-offset `make_cmd` is the most schedule-affected collateral (its
  14 timeline equalities all assume 4 beats); the identity-offset switch preserves every
  pinned constant.

## Verification

1. Phase gates as listed above; nothing lands red.
2. The sim is the cycle reference throughout: the RTL walk must reproduce
   `l1_fixed_phase_beat_count` beat-for-beat (floor 4, fill fixed 4, FILL > secondary
   drain > cmd at every regrant).
3. Nothing physical is claimed until the Phase 4 harvest.
