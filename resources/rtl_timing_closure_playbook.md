# RTL Timing-Closure Playbook

> **Read this first.** This playbook was distilled from campaigns on the
> Cyclone V, when a single SM on the DE-10 Nano was the target and Quartus
> the gate. The project's only target is now the AWS F2 and the gate is
> Vivado at 4.000 ns / 2.222 ns (`rtl/CLAUDE.md` rule 7). **What carries
> over is the method:** the campaign contract, the round loop, census-first
> verdicts, the peel-versus-structural rhythm, staffing, verdict discipline
> and the failure modes. **What does not** is everything tied to the tool or
> the fabric: the 150 MHz gate, Quartus report names and effort knobs,
> `tools/quartus_compare.py`, ALM-denominated lever prices, and §11's area
> contract toward the DE-10 Nano fit. A Vivado campaign reads
> `rtl/synth/vivado/README.md` (the whole-SM Fmax rounds there are the
> worked example) for the equivalent reports and levers. The text below is
> unchanged from the Cyclone V era and is not maintained against it.

A repeatable procedure for driving one RTL unit (or cluster) from a red
Quartus STA report to its 150 MHz gate — or to a priced, user-decidable
structure decision — with most of the work done autonomously by agents.

It is distilled from the campaigns that have closed or nearly closed units
on the Cyclone V target: the warp scheduler (P43, 29 rounds, −19.5 → −0.88 ns
standard / −0.69 raised effort), the ALU (P35, closed +0.113), the SFU (P40,
closed +0.105), the divide unit (P39, closed +0.435), the multiply unit (P36,
closed +0.494) and the fetch unit (P46, −4.63 → −3.45, parked on a
user decision). Round-by-round evidence lives in each probe's
`rtl/synth/probes/<unit>/expected.json` prose, in
`resources/project_status.md`, and in the plan docs under `/project-plans/`;
this document carries only the method and the verdicts that generalize.

Physical authority and tooling are as `rtl/CLAUDE.md` and
`resources/quartus_synthesis_worker.md` define them. Nothing here relaxes the
Tier-1 gates or the primitive-wrapper rule.

§11 applies the same loop to the **area** axis — the DE-10 Nano fit — with
the contract additions, lever tiers and census that differ when the metric
is ALMs rather than nanoseconds.

---

## 1. The shape of a campaign

A timing campaign runs at **two speeds**, and the biggest single lesson of
the scheduler effort is that both are needed and that the switch between
them must be deliberate:

- **Peel rounds** — one lever, one fit, cycle-identical, chosen from the
  current worst path. Each retires one path *class*. They rarely move the
  headline much on their own (the next family is usually within 0.1–0.4 ns),
  but they are the only way to make the report legible: the binding family
  cannot be seen until the families in front of it are gone.
- **Structural rounds** — a fresh reading of the whole cone from the report
  and the RTL, with every prior "at the floor" verdict declared
  non-binding, producing a ranked set of changes to *how the quantity is
  computed* (what state is kept, where a read happens, whether a
  rotate/encode/decode round-trip exists at all). These are where the
  multi-ns wins came from: −5.1 → −3.4 (the scan network replaced),
  −1.9 → −0.9 (four structural levers plus a fold relocation).

Peel rounds expose; structural rounds pay. An agent left to itself runs peel
rounds until it declares a floor — that declaration is the signal to run a
structural round, not to stop. Every one of the scheduler's structural
rounds was started by the user, not the agent ("the subagent is looping on micro
optimizations… get to a stable state and pause, we will scheme up an
approach"; later "don't take prior conclusions about what paths are at
their limit as necessarily binding"). §7 exists so that the next campaign
schedules them itself.

---

## 2. Before round 1: the campaign contract

Settle these **in the plan doc** before the first fit. Every one of them was
needed by the scheduler campaign, and the ones settled late cost rounds.

1. **Gate posture per probe.** Leaf unit: 150 MHz *hard*, standard effort,
   `--parallel=1` (`QUARTUS_PARALLEL=1` in the submit script's environment). Composed cluster: resources hard, timing *informational*
   (the P23/P27/P34/P44 precedent). Write it in `expected.json`.
2. **The cycle-identity contract.** The default lever class is
   *cycle-identical*: every TB passes unchanged in both `--x-assign` modes
   and the full `ctest -R '^rtl_'` subset stays green. A lever that changes
   the cycle schedule is a *divergence* and needs the user (see 4).
3. **Pre-registered watch classes.** Name the cones you expect to bind (the
   widest conjunction, the indexed reads, the modular arithmetic, the
   popcount-equality) and the schedule-free remedies you intend to try
   first, in order. The scheduler plan listed W1–W5 and remedies (1)–(4);
   the report then confirmed or refuted each, which is much faster than
   discovering the taxonomy per round.
4. **The pre-authorized schedule budget.** Ask the user up front how many
   pipeline ranks (stage insertions / anchor moves) may be spent without
   further consultation, and what conservative-only divergence classes are
   acceptable (e.g. a one-entry occupancy margin, one-cycle-stale
   producer-freed gates). Record the answers as ledger entries. This is what
   let rounds 2–5 spend two ranks and the endgame pre-spend a third without
   a blocking question each time — and what let the agent say "this needs a
   fourth rank: user call" cleanly at round 18.
5. **The adoption rule.** State it once: *cycle-identical + its target path
   class retired from the census → adopt onto the mainline, even if the
   headline did not move.* Headline-only adoption would have rejected rounds
   12, 13, 19, 21 and 27, all of which were load-bearing in combination.
6. **Test-authoring posture.** During the window, no new structure-coupled
   collateral (`rtl/CLAUDE.md` § Test-authoring timing). TB edits are
   limited to retimes and observation shims that keep every CHECK line
   byte-identical; if a lever forces expectation changes it is a divergence,
   not a lever.
7. **Sim realignment timing.** Realignment happens once, at convergence,
   after the user signs off the final RTL shape — never per round.
8. **Latency is cheap, throughput is sacred.** The standing user posture:
   a rank costs one cycle of issue latency the workloads barely see
   (flagships moved ≤ 1.8 % per adopted rank); an issue-interval or
   bandwidth cut is a last resort and is always flagged as such. An
   implementer that finds a spec unsatisfiable without halving throughput
   (round 3's "register eligibility before select") must refuse and say
   why — that refusal produced the 2-deep head face.
9. **Experiments carry no doc churn.** Until a shape is adopted, a round
   ships RTL + the `expected.json` paragraph + an UNTESTED bullet and
   nothing else ("don't touch the docs initially, it would be wasteful to
   churn on an experiment we may not end up accepting"). Adoption triggers
   the full trigger-table obligations in one pass.

---

## 3. The round loop (mechanical)

Every round, single-agent or parallel, runs this loop. Automate every step
that has a script.

1. **Worktree per round.** `git worktree add -b <unit>-rN
   /workspace/.claude/worktrees/<unit>-rN <base>`; configure the build in the
   background immediately (`cmake -B build`; the RISC-V compliance ELFs are
   per-tree — `cd tests/riscv-isa && make` — or `rtl_e2e_compliance` fails
   in 0.01 s).
2. **Same-tree, same-N baseline.** If the mainline has moved since the last
   harvest, refit the base before the variant. Never compare a round against
   an older harvest: four unrelated commits cost the scheduler ~0.5 ns
   between harvests, and an unharvested result set was sitting on disk.
3. **Read the report** (§4; for the resource axis, `tools/quartus_compare.py`
   per §11.3) and pick **one** lever (§5). Write down, before
   the fit, what the lever targets, the expected delta (bottom-up
   arithmetic per segment, honestly: "~7–8 ns against an 11.7 ns deficit —
   they do NOT close it"), and *what a negative result would mean* — the
   `expected.json` PRE-REGISTERED paragraph. One lever per fit: a bundled
   round that regresses costs a revert-only round to clean the scorecard
   (round 3 → 4), and a bundled round that wins leaves every lever's credit
   confounded (round 6). The exception is a parallel structural round,
   where each lever gets its own fit anyway.
4. **Implement cycle-identically.** The equivalence argument goes in the
   round report and the commit message; the RTL carries at most one line
   naming the invariant relied on (`resources/rtl_coding_standard.md`
   § Comments). Where the rewrite is
   arithmetic or a folded predicate, ship an exhaustive identity check
   (all `count × imm × inc`, all `fin × x`) as part of the round and state
   the count.
5. **Gates.** `verilator --lint-only -Wall` on every `.f` that instantiates
   the unit (including the probe's and `sm_top.f`); the unit/cluster TBs in
   both X modes with the *exact* expected pass strings; the full `rtl_`
   ctest subset (`-LE real_long`). Nothing submits red.
6. **Submit to a variant job dir** (`P43_JOB=rtl-warp-scheduler-rN` on the
   submit script — every probe should carry this override; add it to a
   script that lacks one), `QUARTUS_PARALLEL=1` (→ `--parallel=1`) for any
   number that will be compared. The submit script blocks until the
   flow returns; run it in the background and watch for the launcher's
   `.flow.done` (or its own "finished" line). Pipeline the loop: write round
   N+1's RTL while round N fits.
7. **Harvest only after the flow returns** (`harvest.sh` refuses otherwise —
   believe it). The flow is map → fit → sta → sta with `report_paths.tcl`;
   the fit summary and the first STA pass appear minutes before the
   path reports exist.
8. **Census, then verdict** (§4, §6). Rewrite the `expected.json` paragraph
   in place with the harvested numbers and the reading; update the
   `UNTESTED.md` SYNTH-PENDING bullet and the status doc's probe row; add
   the Test-Yield Log row ("no test change, yield none" is a valid row).
9. **Adopt or drop** by the adoption rule. Adopt = commit on the branch
   (one commit for the change, one for the harvest verdict is the house
   idiom), copy `results/` (gitignored) into the main tree, fast-forward
   onto the mainline, remove the worktree. Drop = revert the RTL, keep the
   prose (a measured negative is a verdict, not waste — the three-way
   bracket in §6 was built from two of them).

---

## 4. Reading the report

The report set per corner: `<rev>.paths_full_<corner>.rpt` (100 worst paths,
full detail) and `<rev>.paths_pairs_<corner>.rpt` (5,000 launch→endpoint
pairs, summary), both at 100 °C and −40 °C, plus `.sta.summary` /
`.fit.summary`. Read **both corners** — they frequently have different
binders, and a lever that ties one corner and wins the other is a win.

### 4.1 The census

Three levels, in this order, every round:

1. **Headline** — worst setup slack per corner.
2. **Family census** — group the top-100 (and the 5,000 pairs) by endpoint
   register with `[index]` and `~DUPLICATE` suffixes stripped, counting
   paths and the worst slack per family (sort slack numerically — the
   string sort bit the scheduler campaign once). Then re-group
   *functionally*: which families are the recurrence's captures, which are
   the previous rank's verdict registers, which are storage set/clear,
   which are observability.
3. **Path #1 anatomy** — data delay, number of logic levels, interconnect
   vs cell split, and every hop as `wire N.NNN → node` / `cell N.NNN
   f<fanout> node`, suppressing wire hops below ~0.35 ns. Name each segment
   ("head 2.4 of which 1.17 is one fanout-2 net; middle 4.3; tail 1.9").
   Map every fitter node name (`Add15`, `LessThan5`, `Mux41~3`, `WideOr65`,
   `rot_stage`) back to the RTL expression it implements before naming a
   remedy — on wide packed sidebands, map bit indexes to fields from the
   full trace; two SFU diagnoses were overturned by that step.

Two span heuristics from the 5,000-pair report: all pairs launching from
**one** node is a serial structural chain, not placement ("ALL 5,000 pairs
in both corners launch from `head_q`"); a slack span of ~3 ns across the
pairs is one broad cone. The launch census names the cone's head; the
latch census names which rank binds — "not one latches in the ACT rank"
is how a rank is declared comfortable.

A round's verdict is made on the **census first, the headline second**: the
question is "did the targeted family leave the top-100 (or the 5,000
pairs)?" A family that vanished while the headline moved 0.3 ns the wrong
way is a *retired class* (adopt); a family that survived while the headline
improved 0.2 ns is placement noise (do not credit the lever).

### 4.2 Loop or not

Define the unit's **recurrence** once — the one-cycle loop where the value
registered at N is a function of the value registered at N−1 through
combinational logic (for a scheduler: decision → correction → conjunction →
encode → capture). Write down its launch and endpoint register sets. Every
path with both ends in the sets is "the loop"; everything else is a
non-loop branch. The distinction decides the lever class:

- A **loop** cannot be pipelined without a behavioural divergence (a rank
  inserted in it changes what the machine decides). Loop levers move
  computation *across* a register while keeping values identical, shrink
  the width of what crosses the die per cycle, or change the data layout
  so the recurrence's head reads a flop instead of a mux.
- A **non-loop branch** can take a register-earlier (one cycle of
  staleness, conservative-only) or a rank — but those are ledger items.

### 4.3 Signatures worth recognizing

| What the path shows | What it means | Lever family (§5) |
|---|---|---|
| Interconnect ≥ 55–70 % of the data delay; one hop ≥ 1 ns | Placement / fanout, not depth | Replica bank, transpose the reduction to the register, narrow what crosses, then effort |
| Launch flop `\|q` row with fanout in the hundreds (f108, f231, f1082) | A broadcast node | `(* dont_merge *)` per-consumer copy, or delete the qualifier entirely |
| Consecutive `Add~N\|cout` rows; two chains in series; a `3:2 compress` after a late signal | Quartus CSE'd `a+b+K1/K2/K3` into one shared chain plus constant chains, or built `a+~b+inc` after the latest input | One narrow sum per class, LUT compares (`ge_const`), increment as carry-in or at the closing OR |
| `Mux17~21 → ~4 → ~16` (three levels) from a register file | A 32:1 indexed read is 3 ALM levels plus a die crossing | Retire the read: carry the bits with the consumer (buffer-slot pending bits), or per-owner decode |
| Rotate → encode → unrotate, or encode → decode round-trip | A barrel (2 × log N levels) doing the work of a mask | Pointer-mask double priority encode; one-hot ports end to end |
| Endpoint entered via `asdata` instead of `d` | The final LUT is shared (fanout > 1) so the flop could not pack; 0.5–1.0 ns hop | Private `(* keep *)` final LUT per capture; dedupe provably identical registers |
| `~DUPLICATE`, `_RESYN`, `WideOr` node names | The fitter duplicated / resynthesized / rebuilt a shared node inside a cone | Register the raw term and derive later; keep the shared node |
| Three consecutive rounds with different worst paths inside ±0.4 ns | The placement spread; logic levers are exhausted *at this shape* | Structural round (§7), not another peel |
| An observability register (diagnostic, outcome code) on the worst path | Diagnostics were folded into the loop cone | Capture raw verdicts, derive the code a cycle later (report N at N+2) |

Rules of thumb that held across units on this device and placement: one
LUT level ≈ 1.1 ns when interconnect-dominated (0.7–0.9 ns IC per hop);
a 32:1 mux = 3 levels; an 8-way AND-OR = 2 levels; every path carries
~−0.5 ns of clock skew; placement spread on a 4K-ALM unit ≈ ±0.3–0.4 ns;
raised effort buys +0.3–0.8 ns and is a *datapoint*, not a lever
(LogicLock is stripped on the Lite worker; `OPTIMIZATION_MODE` presets are
rejected; explicit `PLACEMENT_EFFORT_MULTIPLIER` / router / physical
synthesis knobs are accepted). Results differ per `--parallel=N`; compare
only at N=1.

---

## 5. Lever taxonomy

Ordered roughly by yield per round across the campaigns. The first tier is
schedule-free and cycle-identical by construction; try it in this order
before anything that touches the ledger.

### Tier 1 — schedule-free, cycle-identical

1. **Pre-decode at the quasi-static write path.** Per-op / per-descriptor
   constants decoded when the table or buffer entry is *written*, not when
   it is read (SFU descriptor records 32 → 169 b; issue-buffer pre-decoded
   class flags). The biggest single lever of any exec-unit campaign.
2. **Replace the network, not the node.** A rotate/encode/unrotate pick →
   mask + two priority encodes + select (scheduler r10 +1.8 ns; fetch r3).
   Encode → decode round trips → one-hot ports end to end (scheduler r27,
   fetch's `pend_oh_q`). A "structural cost of N-wide round-robin" verdict
   is usually the barrel, not the selection.
3. **Retire an indexed read by carrying the bits with the consumer.** The
   32:1 scoreboard read left the eligibility rank when each buffer slot
   carried its own pending bits, maintained incrementally from the one set
   and one clear port (r24). General form: a read done once per push
   instead of N times per cycle.
4. **Precomputed pair planes + AND-OR at the one-hot.** For any
   "does last cycle's winner block me" term, register the pairwise
   answer per (candidate, winner) and reduce against the winner one-hot;
   compute the reduction *beside the one-hot register* so bits, not the
   one-hot, cross to the consumers (r13/14/16/20/21). The same shape gave
   the SFU its one-hot AND-OR over candidate masks instead of encode+add.
5. **Work upstream of the rank.** Register the muxed operand / the partial
   reduction / the raw verdict at the face and do the select or reduce in
   the next rank (ALU r9/r10, scheduler r11's diagnostic). Try this
   before replication — the ALU's replication round measured worse, the
   work-upstream rounds took −1.83 → −1.09.
6. **Arithmetic in constant-offset form.** Compares against per-op
   constants as `base − (cap − k) ≥ 0`; thresholds with the increment as
   carry-in or as `gt || (inc && eq)`; one narrow sum per class instead of
   a CSE'd shared chain (r15, r26; SFU's threshold saturate).
7. **Qualifier removal.** A `run && valid && !flush` guard that is redundant
   because the guarded register is all-zero on no-decision cycles costs a
   LUT level plus a broadcast (r19). Prove the redundancy in the round
   report; the RTL names the invariant in one line.
8. **Observability out of the loop.** Diagnostic codes, outcome enums,
   trace fields: register raw and derive a cycle later (r11 +0.82 — more
   than predicted because the fitter had rebuilt the select inside the
   diagnostic cone).
9. **Replication (`dont_merge`) and private final LUTs.** Per-consumer
   copies of a broadcast control; keep'd fanout-1 final LUTs on loop
   captures. Last in the tier: it moves a crossing rather than removing it
   (r16 vs r17: the one-hot crossed the die once per cycle on the launch
   side or the capture side, and placement chose which), and a replica
   bank can drag its *source's* other consumers across the die (r23's
   negative: the replica honoured, the central set-decode chain stretched).

### Tier 2 — fitter datapoints (no RTL)

Raised effort (`SETUP_TCL=setup_effort.tcl`) on the current best shape.
Run it when the loop is at its logic floor and ≥ 60 % wire, to learn what
placement alone is worth, and again on the final shape for the number that
gets reported. Not a lever: a shape that only closes at raised effort is
still red at the gate posture.

### Tier 3 — ledger items (user decision, or pre-authorized budget)

- **Register-earlier on a non-loop branch** (one cycle of conservative
  staleness on a gate the sim reads from committed state).
- **Conservative margins** (one-entry occupancy margin, stale
  producer-freed gates) — conservative-only, no-deadlock argument required,
  TB census of which arms now refuse.
- **Rank insertion / anchor move** (decide/act split, a third rank, an
  EX-stage split). Spent from the pre-authorized budget; each one rewrites
  §4.7 offsets and is realigned once at convergence.
- **Geometry** (NUM_WARPS, lane count, face depth) — always the user's.

---

## 6. Verdict discipline

- **Attribute with sibling fits, not one.** A lever measured alone can be
  negative and still be positive in combination once the cone it burdens
  has slack (r25: −0.3 alone, +0.13 inside r28). When several levers land
  together, fit the combination *and* the combination-minus-one for any
  lever whose standalone result was negative or noisy.
- **Where a fold sits matters more than that it exists.** The identical
  merged predicate cost 0.3 ns placed after the eligibility verdict and
  gained 0.3 ns placed in the select cycle over registered inputs (r25 →
  r29). Before dropping a fold that measured negative, ask which cycle has
  slack for it.
- **Brackets beat single points.** When two opposite arrangements of the
  same content both measure red (reconcile-as-prefix −5.6 / resolve-as-
  suffix −6.3 / reconciliation deleted −6.7), the residual is *content and
  width*, not arrangement — that is a real verdict and the trigger for a
  structural round on the content itself.
- **A refuted direction can become right when the data layout changes.**
  "8-way AND-ORs at the eligibility heads" was refuted at round 3 and won
  at round 9 once the terms were per-warp planes indexed by warp. Record
  refutations *with the layout they were measured on*.
- **"At the floor" is a claim about a shape, never about the unit.** Write
  it as "logic levers exhausted at this shape; residual is placement of
  <net>" and name the structural alternatives. The scheduler's floor was
  declared at rounds 13, 17, 18 and 22 and was wrong every time — each
  time a structural round found ≥ 0.8 ns.
- **A measured negative is a verdict.** Keep the prose, revert the RTL,
  name the follow-on it points at (r23 → "the rows' tether is the set
  decode, not the read" → r27's per-warp set ports).
- **Never a headline from a mixed baseline.** Same tree, same N, same
  effort, same corner pair, or it is not a comparison.
- **Price late "narrow" logic as a network if it fans across the die.**
  Round 7 priced its late selects at ~1 ns and measured ~5: "fanned from a
  fanout-38 one-hot across the die is a network, not a gate." Anything
  keyed by a one-hot that reaches every warp cone is a network.
- **Test composition on two bases when a lever moves a structure.** The
  pick|record split won on the base that read the record through short
  branches (−4.4) and lost on the base that read it as a serial prefix
  (−7.2). A two-variant round (same lever, two bases) is cheaper than a
  wrong adoption.

---

## 7. The structural round

### 7.1 Triggers — run one when any of these is true

- The plateau signature: ≥ 3 rounds whose worst paths differ but sit
  within the placement spread.
- The agent's own report says "floor", "structural", "closure is a
  geometry/rank decision", or "no schedule-free lever left".
- The worst path is ≥ 60 % interconnect *and* a replica/transposition
  round has already been spent on it.
- The same family returns after being retired (the fix moved a crossing
  rather than removing it).
- A whole tier of the taxonomy has been walked without a > 0.5 ns round.
- Two consecutive rounds of < 0.3 ns levers on the same family — the
  "looping on micro optimizations" signature the user had to call out by
  hand at round 6.

Do **not** wait for the user to say "look bigger". The orchestrator (or the
single agent) schedules the structural round itself when a trigger fires,
and says so in the round record.

### 7.2 Procedure

1. **Declare prior verdicts non-binding**, explicitly, in the working
   notes: "prior 'at the floor' readings are inputs, not constraints."
2. **Re-derive from the report and the RTL, not from the campaign
   record.** Dump path #1 at both corners (standard *and* raised effort —
   the raised-effort path shows what survives placement), decompose it
   hop by hop, then open the RTL at every node named and write down what
   each hop computes and *why it is structured that way* (a CSE'd chain, a
   32:1 read, a barrel, a late qualifier).
3. **Describe the unit by its function, then map the cost onto it.** "This
   unit decides which candidates are eligible, priority-selects one, and
   packages it for the consumer — which of those three is paying?" The
   functional decomposition is what surfaced the pointer-mask idea for the
   scheduler (the pick was the cost, not the round-robin) and the
   precompute-everything reading of fetch.
4. **Ask the three structural questions of every hop:**
   - *Could this be state instead of a read?* (carry the bits with the
     consumer; per-owner planes; incremental maintenance from the write
     ports)
   - *Could this be a mask instead of a network?* (pointer masks,
     one-hots, AND-OR at the register)
   - *Is this arithmetic the width it needs to be, in the form the fitter
     will keep?* (narrow per-class sums, constant offsets, increment as
     carry-in)
5. **Enumerate candidate levers A…E** with, for each: what changes, the
   exactness argument (or the fact that it is a behaviour change — those
   go to the user), estimated ns and where in the cycle the gain lands,
   what it needs from neighbouring units (port shapes, buffer fields), and
   which prior verdict it contradicts.
6. **Rank and split.** Largest first; note which is the only lever of its
   kind (e.g. the only loop-shape change) and which pair naturally shares a
   round (one arithmetic/port round).
7. **Look across units — and across the tree.** The flat masked-priority
   pick that gave the scheduler +1.8 ns at round 10 had existed in
   `lsu_gather_file` and `fetch_unit` for the whole campaign; the barrel
   was declared "irreducible" twice while the better idiom sat two
   directories away. Before a structural round, grep `rtl/core/` and
   `rtl/common/` for how sibling units do the same job (priority pick,
   occupancy compare, indexed read), and read the other campaigns' keeper
   lists in `project_status.md`. The user has also supplied structural
   ideas that measured negative (round 7's speculative eligibility) — the
   value of those rounds was the bracket they completed, so run them as
   experiments with a pre-registered "what a negative means", not as
   adoptions.

### 7.3 Staffing a structural round

Parallel single-lever agents, one worktree each, all off the same base
commit, plus one integrator; the orchestrator runs every gate itself and
submits every fit. The dispatch prompt for a round agent carries, in this
order:

- Worktree, branch, base commit; the rules (do not commit, do not submit,
  do not ssh, do not edit tests; the exact file allow-list).
- CONTEXT: the rank timeline, the current code of every touched expression
  with line numbers, the relevant invariants (one set port / one clear
  port; what is zero on no-decision cycles).
- THE CHANGE: the target structure and the equivalence reasoning, to be
  returned in the round report (the RTL gets one line naming the invariant
  relied on); a mandatory exhaustive
  identity script where the rewrite is arithmetic or a folded predicate.
- VERIFY: the exact lint file-lists and the exact expected TB pass strings
  in both X modes; "if the design is not cycle-identical, STOP and report
  — do not invent a different design."
- DOCS: the `expected.json` pre-registration paragraph, the UNTESTED
  bullet, the status row, `rtl_arch.md` only where a paragraph becomes
  wrong.
- REPORT BACK: diff stat, the three-line RTL change, lint and TB output
  verbatim.

Expect the agents to catch the orchestrator's mistakes: two of the
scheduler's dispatch specs were wrong (a static reservation split that
over-blocked; a 12-bit `imm−1` edge) and both were caught by the
implementing agent because the prompt demanded a proof, not compliance.

Integrate with sequential `--no-ff` merges (octopus refuses on the shared
prose files); resolve `expected.json` by re-parsing and concatenating each
round's paragraph; then fit the combination, the combination-minus-any-
negative-standalone, and a raised-effort take of the best.

---

## 8. Staffing the peel rounds

- **One agent, sequential, pipelined**: submit round N, write round N+1
  while it fits, submit N+1 as soon as its gates pass. Ten peel rounds a
  day is the demonstrated pace on a ~1-hour fit.
- **Rotate the implementer near ~500K tokens** (one ran to ~900K before
  the user noticed); rotation is clean only because the campaign history
  lives in `expected.json` prose, not in the agent's context. Keep it that
  way, and give the successor the round record plus a one-paragraph state
  dump, nothing more.
- **Use the strongest model for the design-heavy rounds** (structural
  reviews, the two-variant composition experiments) and cheaper ones for
  the mechanical single-lever rounds whose dispatch prompt already carries
  the equivalence argument.
- **The orchestrator reviews the non-comment diff of every round** (`git
  diff | grep '^[+-]' | grep -v '^[+-]\s*//'`) and greps the comments for
  history phrasing ("previously", "round N", plan codenames) before the
  gates run, and rejects a round that grew any file's comment line count.
- **Cross-document consistency is the parallel-doc risk.** When several
  agents write about one design, one wrong copied sentence propagates
  into the spec; review the docs as a set.
- **Ask what a failing arm still covers.** A conservative divergence can
  make a TB arm abort at a harness precondition — a red that is testing
  nothing. Triage every red arm into "wrong", "sanctioned divergence
  class", or "no longer exercises anything" before calling the census.

---

## 9. Failure-mode checklist

Worker and harvest:
- Harvesting on a `fit.summary` sighting destroyed rounds; the launcher's
  `.flow.done` and the lock-guarded `harvest.sh` now prevent it — do not
  work around a refusal by hand-rsyncing or deleting `db/` over ssh.
- A worktree's committed launcher may predate the marker convention:
  poll `run.log`'s *last* "Timing Analyzer was successful" (the
  `report_paths` pass is a second STA run), and `scp` the `paths_*.rpt`
  files before any harvest that could delete them.
- Never `pkill -f <job-name>` (it matches your own shell); kill by PID with
  `$$`/`$PPID` excluded, and find orphaned flows by `readlink
  /proc/<pid>/cwd`.
- Concurrent ssh sessions saw time-shifted filesystem views and produced
  a phantom-complete harvest; poll and harvest in one session.
- `harvest.sh` keeps one `prev-*` set locally; copy an older set elsewhere
  if it still matters.
- Probe source-sets drift (a missing `pipe_delay.sv` killed a cluster
  refit at synthesis) — lint the probe's `.f` list in every round.
- A background completion monitor can die silently; a fit can be killed by
  its own submit timeout during STA (zero-length `sta.summary`). Verify
  completion from the flow's own final log lines, never from a directory
  listing.
- Variant sources live in the gitignored `results/` tree unless committed
  on the round branch; one round's RTL had to be recovered from the worker
  job dir. Commit the round on its branch before submitting.
- A stale Verilator build graph after an attribute-only change
  (`no_inline_module`) cost three rounds' worth of confusion — reconfigure
  when the `.f` list or module attributes change.

Comparison hygiene:
- Stale baselines; unharvested result sets on disk; `--parallel≠1`; a
  "clustering" fit that was silently a plain fit (LogicLock stripped).
- Crediting a lever for a headline move inside the placement spread.

Verdict hygiene:
- "At the floor" written as a property of the unit.
- Refutations recorded without the layout they were measured on.
- A negative standalone dropped without a combination fit.
- A diagnostic register accepted on the worst path.
- A divergence's margin constant applied at some threshold sites but not
  all, so the "perturbing it fails N cases" sensitivity proof was weaker
  than claimed.

Tree hygiene:
- `rtl_arch.md` dirty in two trees at landing (stash the shared file,
  fast-forward, pop, verify byte-identical).
- Per-tree compliance ELFs.
- Leftover background wait loops firing repeat notifications.

---

## 10. Endgame and escalation

The campaign ends in one of three ways, and the agent should name which
one it is heading for as soon as the evidence supports it:

1. **Closed** at the gate posture (standard effort, N=1): harvest, refit
   every composed probe whose port shapes changed, close the window per
   `rtl/CLAUDE.md`, schedule the ladder rebuild and the one-time sim
   realignment.
2. **Structure decision** — the loop is at its logic floor at this
   geometry, the residual is wire scaling with the fan (≥ 60 % IC at
   raised effort), and every Tier-1 lever and at least one structural
   round have been spent. Hand the user a priced menu: the next rank (which
   anchors move, what the face depth must be), the geometry alternative
   (NUM_WARPS=4 and its measured workload cost), and the informational
   posture with the composed number. Do not pick.
3. **Physically bound** — a primitive's clock-to-out plus setup consumes
   the period with no logic in between (fetch's M10K→M10K bypass arm: 4.5
   of 5.4 ns). Say so with the numbers; the remedy is an architectural
   interlock or an output register, both user decisions.

The handover record for any of the three is the same: the census at both
corners standard and raised, the recurrence definition, the lever ledger
(keepers / refuted-with-layout / unspent-named), the pre-authorized budget
spent vs remaining, and the composed probe's informational number.

---

## 11. The area campaign — the same loop, the other metric

The DE-10 Nano target (5CSEBA6: 41,910 ALM / 112 DSP / 553 M10K) is the
project's physical contract, and the composed SM's first fits on the A9 sit
at ~76K ALM and 270 DSP (126 at the pressure-forced packing). An area
campaign runs the loop of §3 with the census of §4 read for resources
first and timing second. Everything above still binds — one lever per fit,
same-tree same-N baselines, the census-first verdict, the worktree idiom,
the doc-churn rule — with the following differences.

### 11.1 The contract additions

Settle these per target beside §2's list:

1. **Two baselines, not one.** The unit's *standalone* probe number and
   its *in-context* number from the composed fit's entity table
   (`tools/quartus_compare.py entity <sm_top results> --match <inst>`).
   They differ — synthesis merges across boundaries and the fitter
   duplicates under pressure — and the campaign is scored on the composed
   number; the standalone probe is the per-round instrument.
2. **An area goal for the unit**, as a number derived from its share of the
   device gap, written into `expected.json` as `"alm": {"le": N}` once the
   first harvest has calibrated the standalone/in-context ratio; before
   that, `"alm": {"expect": ...}` with the bottom-up arithmetic.
3. **A timing floor the unit may give back.** Closed units at +0.1 have no
   margin; a unit parked at a signed floor (the scratchpad's −1.2) keeps
   it. Write the floor into `worst_setup_slack_ns.ge`; an area lever that
   breaks the floor is a user decision, not an adoption.
4. **The cycle-identity posture per lever class** (§11.2): Tier A is
   cycle-identical by construction; Tier B changes throughput and is
   priced in the simulator *before* any RTL is written.
5. **The DSP line is settled first.** 126 > 112 at the forced packing is a
   spec-level question (multiply unit sharing the array's blocks, or a
   different array population) that no unit round answers; an area
   campaign that ignores it lands an SM that still does not fit.

### 11.2 Lever taxonomy for area

- **Tier A — schedule-free, cycle-identical.**
  1. *Flop storage → LUTRAM / block RAM.* Any `fifo_reg` or register file
     whose DEPTH × WIDTH is in the thousands of bits is an MLAB ring
     (`common/fifo_mlab`, `prim/prim_ram_mlab`) or an M10K structure
     (`common/fifo_ram`, `prim/prim_ram_sdp`); the three FIFOs are
     port-compatible by contract so the re-point is one identifier. The
     MSHR/WRITE_Q conversion paid −4,826 composed ALM. Price the target
     form honestly: an MLAB ring at DEPTH ≤ 32 costs ⌈WIDTH/20⌉ memory
     LABs (10 ALMs each) plus a WIDTH-bit head register and its bypass
     mux; a `fifo_ram` keeps three flopped slots outside the RAM and
     saves nothing at DEPTH ≤ 4.
  2. *Replication deletion.* `dont_merge` banks, `STALL_REPL`, kept
     per-consumer copies and keep'd selects were bought for nanoseconds
     during closure; where the family they served is no longer in the
     worst-100, delete them and read the timing half of the census.
  3. *Width trimming and encoding.* Fields carried wider than their range,
     one-hots on non-critical paths, verdict registers that duplicate a
     rank, shared decode across lanes.
  4. *Fitter-duplication audits.* The composed fit's `~DUPLICATE` and
     "Routing optimization registers" counts name structures the fitter
     copies under pressure; a source-side `keep` on the one node it
     wanted usually costs less than its copies.
- **Tier B — throughput-changing (ledger items).** Lane narrowing with
  sequential groups (the divide unit's 4 × 8 shape paid −61 %; the SFU's
  2 × 16), phase-count changes in the scratchpad, beat-width changes in the
  L1, streamer-width changes in the tensor stage. **Sim price first**: the
  simulator is parameterized; `bench_compare.py` on the narrowed shape
  answers "what does −N K ALM cost in IPC" in minutes. No RTL round starts
  on a Tier-B lever without that number in the plan doc.
- **Tier C — architectural parameters (the user's).** Resident warps, MSHR
  count, `IB_DEPTH`, SIMT FIFO depth, gather-file entries — every one a
  config knob with an existing sim price. The campaign implements a
  decision; it does not make one.

### 11.3 The census for area

`tools/quartus_compare.py` is the instrument (rtl/CLAUDE.md rule 6):

```
tools/quartus_compare.py summary <results-dir>                 # totals + the A6 gap line
tools/quartus_compare.py entity  <results-dir> --depth 3 --sort alm
tools/quartus_compare.py diff    <base-results-dir> <new-results-dir>
tools/quartus_compare.py census  <results-dir>                 # §4.1's family census, both corners
```

Read, in this order: the headline (ALM needed, memory ALMs, registers,
MLAB/M10K/DSP, and the slack from the sibling STA summary); the entity
tree sorted by ALM to name the structure the round targets; after a fit,
the entity diff, which keys on instance path so a re-pointed module shows
as one row. A round's verdict is made on the *targeted entity's* delta
first and the headline second — the same rule as §4.1, because the fitter
moves a few hundred ALMs between untouched entities from fit to fit
(placement spread on the resource axis), and a headline that moved −300
while the target moved 0 is noise, not a lever.

### 11.4 Adoption and ordering

- **Adopt** when the targeted entity's ALM fell by the pre-registered
  amount (or its structure left the fabric as predicted — an MLAB count,
  a register count), the timing floor held at N=1, and every Tier-1 gate
  is green. Headline-only adoption is refused for the same reason as in
  timing: the fitter's own spread is ±300 ALM on a 10K unit.
- **Composed re-fit at milestones.** Every ~5K ALM saved, or whenever a
  lever touches a cluster boundary, refit the enclosing cluster probe and
  eventually `sm_top`. Standalone savings can vanish in composition (the
  reconv stack's replicas were re-merged by synthesis in context) or grow
  (a deleted structure no longer forces duplication elsewhere).
- **Order targets by ALM × plausibility, not ALM alone**, and put the
  just-closed units last — they have no timing margin to give back.
- **Parallelism**: units with no shared boundary run as independent
  campaigns in separate worktrees with distinct job dirs; the worker's
  cores set the ceiling at about three concurrent fits before harvests
  start queuing.

### 11.5 The honest ceiling

A Tier-A-only campaign on the current SM is worth on the order of −10 to
−15K ALM. The gap is −34K. If Tier B is off the table, say so at the
contract stage and hand the user the Tier-C menu (fewer resident warps
with its measured workload cost) rather than running peel rounds toward a
number they cannot reach.

---

## Appendix — where the scheduler's nanoseconds came from

The walk, with the origin of each lever, as the evidence for §1's claim that
both speeds are needed (m40c slack, standard effort, N=1 unless noted):

| Rounds | Slack | What moved it | Speed | Origin |
|---|---|---|---|---|
| 1–2 | −19.5 → −11.7 | shifting writeback bitmap (constant-index taps for a 278:1 read); decide/act rank (pre-authorized) | structural | agent (bitmap); user (rank budget) |
| 3–5 | → −5.6 | barrel-rotate pick; SHLD countdown; three-rank ELIG→SELECT→ACT with a 2-deep head face (second pre-authorized rank) | structural | agent; implementer's refusal of the 1-deep face; user's rank budget |
| 6 | −7.6, reverted | `dont_merge` banding + committed-plane release, bundled | peel | agent — "looping on micro optimizations", user paused the campaign |
| 7–8 | −6.3 / −6.7, both reverted | speculative eligibility (user's idea); stale shared-resource terms — together the three-way bracket that reframed the loop as width and wire | structural experiment | user; agent |
| 9B | −4.4, adopted | pick\|record split into per-warp planes — the direction refuted at round 3, right once the layout was per-warp | structural | agent, on the bracket's reading |
| 10 | −3.4 | mask + two priority encodes replacing the barrel (the idiom already in `fetch_unit` / `lsu_gather_file`) | structural | user (cross-unit transfer) |
| 11–17 | → −2.2 (best −2.19) | diagnostic out of the loop; pair planes; per-warp captures; inc-as-carry-in; replica banks; qualifier drops | peel | agent, user choosing among proposals each round |
| 18 | −1.84 raised | effort datapoint; "floor" declared | — | — |
| 19–22 | −1.9 | three parallel single-lever rounds (qualifier off, blocking plane + registered eligible bit, AND-ORs at the one-hot) + integrator; loop off the worst-100 | structural (parallel) | user asked for a recurrence review; agent enumerated |
| 23 | −2.6, reverted | pending-row read replica — moved the set decode instead | peel | agent |
| 24–29 | −0.88 / −0.69 raised | buffer-carried pending bits; narrow sums + LUT compares; per-warp scoreboard ports; the eligible-under-winner fold, negative at ELIG and positive relocated to SELECT | structural (parallel) | user declared floors non-binding; agent re-derived from the raised-effort path |

Composed effect (P44, informational): −18.6 → −2.0 over the same span, the
scheduler leaving the cold-corner binder position entirely.
