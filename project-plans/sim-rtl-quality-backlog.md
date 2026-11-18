# Simulator and RTL quality backlog: comments, code size, structure, process

**Status:** candidates from a read-only review and five read-only surveys on
2026-11-16, at commit `02f2cdc6` plus the uncommitted functional-model and
divergence-pass fixes. Nothing here is implemented. Line numbers are anchors
at that tree and will drift. Items marked ✔ were re-checked by a second
reader; the rest come from one reader, and whoever picks an item up confirms
it against the code before acting. Sizes are estimates.

**Scope.** `sim/`, `runner/`, `rtl/`, and the build, lint and documentation
process around them. Left out on the owner's direction: building out
verification (new testbenches, SVA, coverage, random stimulus, formal, the
pending re-fits), the fixed-point reference's fidelity to float GPT-2, and
kernels. The shelved Cyclone V / Quartus flow is a frozen record by standing
decision: nothing here deletes it, and anything that would move or fence it
is listed as an owner decision (§ 3).

**Progress (2026-11-17).** Owner decisions 1 to 3 are taken as recommended:
design notes under `resources/rtl_units/`, a 60 / 30-line header budget, and
the comment pass before any source or area work on a unit. Done and
committed:

- Enablers P-01 (the rule, in both standards, the operating manual and the
  playbook), P-03, P-04 (the guard; the review-trigger exemption is still an
  owner decision), P-05, P-06 and P-10. The history and budget lints and the
  reference lint are gates; `rtl/prim` is outside the history lint's roots.
- The comment pass: RC-01 to RC-04, RC-06, RC-07, SC-01 to SC-03 and every
  statement in § 5.3 and § 5.5, over `rtl/core`, `rtl/common`, `sim/` and
  `runner/` (187 files, proven comment-only). `rtl/core` went from 24,293
  comment lines to about 8,350 and the simulator from about 12,400 to about
  4,700; 25 design notes hold the arguments that left the source.
  `rtl/prim` (RC-05) waits on owner decision 5, and `config.h` keeps its
  per-field prose until SS-40.
- B-01, B-02, B-04, B-07: `rtl/CMakeLists.txt` is a 75-line driver over
  `rtl/cmake/` (791 lines in all), with the registered tests unchanged.
- G-04: `tools/check_sim_rtl_constants.py` compares 84 constant pairs.

Source-level wave (2026-11-17), each item proven by `tools/rtl_equiv.sh` or
by byte-identical benchmark output in an isolated build, then by the gate:

- RTL: RS-08, RS-09 (the `IFT_W` half), RS-11 (the package-side guards),
  RS-13, RS-14, RS-16, RS-20, RS-23, RS-24, RS-35 (the counters), RS-38,
  RS-39, RS-45.
- Simulator: SB-02, SB-07, SB-08, SB-09, SS-01 (the dead branch; the table
  stays because the constants check reads it), SS-03, SS-04, SS-05, SS-06,
  SS-07, SS-08, SS-12, SS-16 to SS-18, SS-20 to SS-28, SS-30, SS-33, SS-40
  to SS-42, SS-50, SS-52, SS-53.
- Held on the local branch `hbm-f2-time-base-fix` for an owner decision:
  SB-01 with SS-15. It moves the three six-SM `hbm_f2` sweep entries by
  about half a percent and its agreement with the Verilated CL core is
  mixed.
- Withdrawn, on the local branch `build-warnings-and-presets`: P-07. An
  assertions-on build exposes two problems that have to be settled first
  (see the findings file).
- Not done because the item's premise or scope was wrong, each explained
  in the findings file: RS-07, RS-33, RS-37, SS-02, SS-10, SS-11, SS-14,
  SS-32, SB-06, and the rename half of RS-35.

Source-comment corrections (2026-11-17): the design-note verification
reported statements in source comments that the code contradicts; 104 of
them are corrected in 35 files, proven comment-only. What those reports
found in the code itself is in the findings file.

Third wave (2026-11-18), each item proven on the merged tree as before:

- RTL: RS-02 and RS-03 (the replica bank is one struct view per level; the
  ports stay bit vectors, see the findings file), RS-05, RS-06 (the sink
  plumbing), RS-17, RS-18 (the listed sites), RS-19 (the pointer half),
  RS-21, RS-22, RS-31, RS-36 (the AXI3 half), RS-42, RS-43 (the
  shape-preserving sites).
- Simulator: SB-04, SB-05 (the bug was real; a directed test fails without
  the fix), SB-10, SS-13, SS-19, SS-34, SS-35, SS-36, SS-37, SS-51.
- Build and tools: B-05, B-09, P-08 (the two points that pass), P-11, P-12.
- Fit scripts: F-01, F-02, F-03, F-05.
- Documents: the three mechanical cuts of D-02.
- Tried and not done, each explained in the findings file: RS-30, SB-03,
  SS-43.

Still open after three waves, by what each waits for:

- An owner decision: every RX and SX item, RS-04 and RS-41, B-03, B-06,
  B-08, P-02, P-09, D-04, D-05, F-04, RC-05, and SB-01 with SS-15 (held on
  a branch). D-01 and D-03 belong here too: D-01 removes the per-unit
  Cyclone V fit figures from `rtl_arch.md`, which touches the frozen
  record, and D-03 cuts `UNTESTED.md` to two tables with the detail left to
  git history.
- The area list landing first on the same logic: RS-01, RS-12, RS-15,
  RS-25, RS-44.
- A Vivado fit: every RR item.
- A serial pass of its own, because it touches every package or every
  unit: G-03 with RS-32, RS-40 and the `WARP_W` half of RS-09; G-01 with
  G-02 and the rest of D-02; SS-31 with SS-56; SS-58; RS-10.
- A prerequisite inside this list: P-07 (two assertion and build failures
  to settle first), then SS-54 and SS-55; SS-57 after SB-01; SB-03 with
  the diagram extractor; SS-43 with the fetch stage; SS-59 (a new checker
  and a new fault class); RS-26 (optional).
- Tools the container lacks: P-13, P-14, P-15.

Line numbers below are from before the comment pass (commit `983dba63`); use
`git show 983dba63:<path>` to see what an anchor pointed at. Points the pass
could not settle are in `project-plans/sim-rtl-comment-pass-findings.md`.

**Companion list.** `project-plans/sm-area-reduction-candidates.md` cuts LUTs
per SM in the same RTL files. Where an item here touches logic that list
reshapes, the item names the area-list id (for example "area S1"). § 13 has
the sequencing.

---

## 1. Where things stand

Comment and code lines (blank lines excluded), measured by script:

| Tree | Files | Code | Comment | Comment share | Notes |
|---|---|---|---|---|---|
| `rtl/core` | 72 | 21,320 | 24,293 | 53% | 12,657 comment lines (52%) sit above the `module` keyword |
| `rtl/common` | 9 | 675 | 773 | 53% | |
| `rtl/prim` | 8 | 383 | 1,177 | 75% | `prim_ram_mlab.sv` is 30 code lines under a 353-line header |
| `sim/include` | 60 | 5,441 | 6,892 | 56% | no file headers; about 1,500 per-member paragraphs |
| `sim/src` | 44 | 12,192 | 5,476 | 31% | |
| `runner` | 15 | 1,286 | 377 | 23% | |
| `rtl/CMakeLists.txt` | 1 | 2,311 | 1,181 | 34% | 3,492 lines for 161 units and their tests |

What the comments are, from block-by-block sampling of sixteen of the largest
files:

- **History is not the bulk.** Round numbers, probe ids, ledger ids, dates and
  fit figures match on about 231 lines in 57 files, 0.6% of the comment lines.
  With the paragraphs around them that is 1,000 to 1,500 lines.
- **The bulk is design-document prose in the present tense:** cycle-by-cycle
  walkthroughs and derivations (20 to 45% of a large file's comments) and
  soundness arguments (20 to 40%), frequently stated twice, once in the header
  and again at the declaration. The project's "timeless comments" rule allows
  all of it and no vocabulary lint can see it.
- **Why it grew.** The operating rules tell agents to "state needed rationale
  in place" (`.claude/CLAUDE.md:263`) and to put each equivalence argument "in
  the RTL comment above the change" (`resources/rtl_timing_closure_playbook.md:147-148,
  304, 461-462`). Source may not cite a plan document, so there is nowhere
  else for a derivation to go. No rule gives a size, and the playbook has the
  orchestrator review only "the non-comment diff" (`:499-500`). The
  consolidation reviewer is told to trust a comment that says code is kept on
  purpose (`.claude/agents/consolidation-reviewer.md:111-114`).
  `resources/rtl_coding_standard.md:469-472` already asks for "a short header
  comment"; nothing checks it.
- **Expected result of § 5:** RTL comments from about 26,200 lines to about
  14,500 (headers from about 14,200 to about 5,000); simulator comments from
  about 12,400 to about 7,500. Roughly a third of what leaves is deleted
  outright and two thirds are arguments that either move to a per-unit design
  note or are dropped, which is the first owner decision in § 3.

Code, in round numbers: the items in §§ 6 to 9 remove on the order of 2,000
RTL source lines (3,000 if the vendor pin lists are generated), 2,500
simulator lines, 2,300 lines of `rtl/CMakeLists.txt` and 500 lines of submit
scripts, and they replace hand-copied constants,
record layouts and index maps with single definitions. The larger gain is
that the two biggest hazards the review found in the code itself, contracts
that live only in prose and constants synchronized by hand, get elaboration
guards or one generated source.

---

## 2. Item classes and what each must prove

| Class | Meaning | Proof the implementer owes |
|---|---|---|
| **C** | Comment-only | The comment-only checker (P-03) passes: the preprocessed token stream is identical and the tool-read tag lines are unchanged. Plus the lints, and `rtl_mutant_drift_*` for the seven units with mutant copies |
| **S** | Source change, no behaviour change. RTL: netlist- and cycle-identical. Simulator: cycle-identical | RTL: the equivalence script (P-06) old against new on the unit top, plus `ctest -R '^rtl_.*<unit>'`. Simulator: `check` green and the benchmark sweep's `RESULT` lines byte-identical to the baseline |
| **R** | RTL change that is cycle-identical but changes the netlist | As S for behaviour, then a Vivado fit through the `vivado-fit` skill; a `SYNTH-PENDING` entry until it is harvested |
| **X** | Changes cycle counts, an output format, a contract, or a standing decision | The owner decides first. Do not realign the simulator or change the spec on your own |
| **B** | Bug or modelling defect | The fix plus a targeted test that fails without it |
| **P** | Process or tooling | The stated check |
| **D** | Documentation | Review against the code |

Rules for everyone:

- One implementer owns a file at a time. Comment work and code work on the
  same file never run concurrently.
- Every S, R and B item stays behind the regression gate
  (`cmake --build build --target check`). A class-S item that turns out to
  move a cycle count stops and escalates.
- Deleting a comment needs no justification. Keeping a paragraph does: it
  must say something the code cannot.
- Do not move text from a source file into another tracked file unless § 3
  decision 1 says where. Relocating an essay is not a reduction.
- Report the net line delta per file, code and comment separately.

---

## 3. Decisions the owner makes before the fan-out

1. **Where derivations go.** The arguments and walkthroughs now in headers
   either move to one design note per unit or are deleted and left to the
   spec and git history. Recommendation: a note only for units whose
   correctness rests on a non-obvious argument (about 25 of the 89 RTL
   files), capped at 200 lines with four fixed sections (Contract, Schedule,
   Invariants and what checks them, Why this shape), under
   `resources/rtl_units/<unit>.md`. These replace the per-file prose in
   `resources/rtl_arch.md`, which becomes a generated index (D-01), so the
   total goes down rather than sideways.
2. **The header budget.** The three RTL surveys proposed 25, 80 and 60 to 100
   lines. Recommendation: 60 lines for a unit, 30 for `rtl/common`,
   `rtl/prim` and packages, enforced as a never-grow ratchet (P-05). The
   number is baked into the lint, so it is fixed before the comment pass
   starts.
3. **Order against the area list.** Recommendation: land the comment pass on
   a unit before any area or source item touches it. It is mechanical to
   prove, it makes every later diff smaller, and it removes the stale
   schedule numbers implementers would otherwise trust.
4. **Quartus-origin rules.** `resources/rtl_coding_standard.md` still states
   Cyclone V and Quartus rationale as binding (`:120, 148, 218, 310-313,
   329-333, 377, 452, 483-490`), and newer files already ignore several of
   those rules (`rtl/common/ctrl_pipe.sv:64-67, 83`). Decide which survive
   now that the frontends are Verilator, Yosys and Vivado: the two
   static-assert idioms (RS-41), the ban on `$error`, inline `genvar` and
   generate-less `if`, block-comment pragmas.
5. **Fencing the shelved flow.** Three independent proposals, none of which
   deletes anything: move the 40 `rtl/synth_probe_*.f` lists to
   `rtl/synth/probes/flists/` (B-08); put the 41 Quartus probe-top
   registrations, 81 of the 288 lint-rung tests, behind a CMake option
   (B-03); move the `altsyncram` branch of `prim_ram_sdp_be.sv` and the
   Cyclone V handbook text of the prim headers to files only the shelved
   flow reads (RC-05, RR-05).
6. **`fl_flush`.** It is tied to 0 in the control plane
   (`rtl/core/soc_csr.sv:679`) ✔, so every `|| fl_flush` reset arm in the SM
   is dead logic behind a five-level port chain, and the scheduler's own
   header says an inhibit without a flush re-presents the held instruction
   (see L-01 in § 12). Wire it or delete the chain.
7. **The scratchpad-load writeback reservation.** `issue_pkg.sv:148, 160`
   (14 / 9) are two cycles early against the spec's E+16 / E+11, so every
   reserved load lands late by design and the simulator mirrors that. Fix
   the constants on both sides or delete the reservation machinery on both
   sides (RX-02, SX-03).
8. **Simulator A/B arms with no hardware counterpart** (SX-01): keep as
   study tools or delete with their statistics.
9. **Simulator defaults.** `SimConfig` and the benchmark script still default
   to the shelved board's DDR3 memory at 150 MHz. Switching the defaults to
   `hbm_f2` at 250 MHz changes every quoted number (SX-05).
10. **Process rule changes** that touch the operating manual: the comment
    rules (P-01), exempting proven comment-only diffs from the consolidation
    review trigger (P-04), and a reviewer finding class for comment growth
    (P-02).
11. **Top-level fit thresholds.** The `sm_top`, `soc_top` and `cl_core`
    `expected.json` files assert only that implementation succeeded
    (F-04). Thresholds are the owner's call.

---

## 4. Enablers: do these first, in this order

A small serial team. Everything in § 5 onward assumes these exist.

- **P-01 Adopt one comment rule.** Files: `resources/rtl_coding_standard.md`
  (§ around `:469`), `resources/cpp_coding_standard.md:325-350`,
  `.claude/CLAUDE.md:263` (shrinks to a pointer), `rtl/CLAUDE.md:123`,
  `.claude/agents/implement.md`, the playbook lines quoted in § 1. Proposed
  text, to be edited by the owner:

  ```
  ## Comments
  A comment states what the code cannot: intent, units, valid-when, the spec
  section. Nothing else.
  1. File header within budget: one-sentence purpose; spec sections; sim
     mirror or "no sim counterpart"; one line per port group (REGISTERED or
     COMBINATIONAL, who owes what); non-obvious parameter limits; a numbered
     list of invariants, one line each; "Design note: <path>" if one exists.
  2. Body comment at most 6 lines. Rank banner: one line, stage name and cycle
     offset. Signal: meaning and valid-when, not derivation. Invariant: one
     sentence and the guard or test that checks it.
  3. Never in source: how the code got here (rounds, probe ids, ledger ids,
     dates, authorizations, previously / now / no longer); measurements
     (slack, ns, MHz achieved, LUT / ALM / RAM counts); rejected alternatives;
     proofs longer than 6 lines; another module's internals; anything that
     does not exist yet ("until X lands", "the future Y", PROVISIONAL).
  4. Where those go: a measurement to the fit results index; why-this-shape
     and soundness arguments to the unit's design note; what a change did and
     why to the commit message; owed work to UNTESTED.md.
  5. Cite the spec by section number and another file by path and symbol,
     never by line number and never as "see X's header".
  6. An invariant has one home, at the declaration it protects. The header
     names it; it does not re-argue it.
  7. Tool tags stay one line: `// no-reset: <why>`, `verilator lint_off <ID>
     -- <why>`, `// timing-naming-allow: <why>`.
  8. A change may not raise a file's comment budget. Raising it is an owner
     decision.
  ```

  In the playbook, replace "the equivalence argument goes into the RTL
  comment" with "goes in the round report and the commit message; the RTL
  carries at most one line naming the invariant relied on", and have the
  orchestrator reject a round whose per-file comment delta is positive.
  Class P.
- **P-02 Reviewer and implementer prompts.** `.claude/agents/consolidation-reviewer.md`:
  add a finding class for comment and doc growth (a header over budget, a
  body block over 6 lines, a proof or measurement in source, a doc entry
  restating a header) and replace `:111-114` with "a comment is not evidence
  that code is needed; ask for the spec section or the test".
  `.claude/agents/implement.md`: comments follow the rule above, the argument
  for a change goes in the report, and the report carries the per-file
  comment delta. Class P.
- **P-03 `tools/check_comment_only.py <git-ref>`.** For SystemVerilog,
  `verilator -E -P` output identical before and after, and the
  `verilator lint_*` and `// no-reset:` lines identical. For C++,
  `g++ -fpreprocessed -E -P` identical and the `timing-naming-allow` tag
  lines identical. About 120 lines, with a self-test that a one-token change
  fails. Class P. This is the proof for every class-C item.
- **P-04 Mutant drift guard ignores comments.** `rtl/tb/mutant_drift_guard.py:21`
  compares body comments ("Comments count") ✔, so every body-comment edit to
  the seven guarded units would need the same hand edit in 4,325 lines of
  `rtl/tb/*/mutants/*_mut.sv`. Strip comments before the compare (headers are
  already exempt). Check: `rtl_mutant_drift_*` green before and after a
  comment-only edit, and still red for a one-token code change. Class P.
  Also the owner decision to exempt diffs that pass P-03 from the
  200-line / 5-file consolidation-review trigger (`.claude/CLAUDE.md:147`).
- **P-05 Two comment lints.**
  - `tools/lint_history_vocab.py`, failing tier. Comment text only, in
    `.sv .svh .h .hpp .cpp`. Patterns and today's hit counts (lines, in
    `rtl/core` / `rtl/common` / `rtl/prim` / `sim/src` / `sim/include`):
    rounds `\b[Rr]ounds?[ -]?\d+[a-z]?\b` (20/0/2/0/0); probe ids
    `(?<![\w.])P\d{1,2}[a-z]?\b(?!\s*[=\[\(:])` (56/0/23/0/0); ledger and
    defect ids `\b(ledger|defect|divergence|deliverable|finding|decision)\s+#?[A-Z]{0,2}\d+\b`
    and bare `D\d{1,2}` (58/0/0/6/4); dates `\b20[2-3]\d-[01]\d(-[0-3]\d)?\b`
    (5/1/7/0/0); fit figures (`fit-(verified|confirmed|proven)`, `WNS`,
    signed `n.nn ns`, counts of ALM / M10K / MLAB / LUT, "measured … ns/MHz/%",
    `USER-AUTHORIZED`) (40/5/24/0/3); line citations
    `\b[\w/]+\.(sv|svh|h|hpp|cpp|md|py|f):\d+` (4/0/0/0/0); `Track [A-Z]\d?`
    and `Phase \d+ of`. Total 231 lines in 57 files; no false positive in the
    124 sampled. Allowlist: inline `// history-ok: <reason>` plus a
    `path:regex` file whose size the lint prints. Test trees need per-file
    allowlists first (51 hits in `sim/tests`, 60 in `rtl/tb`).
  - A report-only tier for reviewers: evolution words, "future / until X
    lands / does not exist / PROVISIONAL / TB-driven", shelved-device
    vocabulary outside `rtl/prim` (`Cyclone|Quartus|M10K|MLAB|\bALM\b|altsyncram|adaptive LUT|HPS`).
    About 367 further lines, with a 20 to 30% false-positive rate, so it
    never fails the gate. Exclude "module that does not exist", which is the
    elaboration-guard idiom, and do not match bare `retired`, `not yet`,
    `original` or `A/B`.
  - `tools/lint_comment_budget.py`, a ratchet. Per file: header lines,
    longest body block, comment words over total words (words, so packing
    lines to 120 columns does not help). A tracked `tools/comment_budget.json`
    records each file's current values as ceilings; exceeding one fails;
    `--tighten` only lowers. New files fail at the § 3 decision 2 header
    budget, a body block over 12 lines, or a ratio over 0.35 (`.sv`, `.h`)
    or 0.30 (`.cpp`). It is a never-grow guard, not the shrink: the shrink
    is § 5.
  - Widen the existing `tools/lint_no_plan_refs.py:30` ✔ to `.f`, `.tcl`,
    `.xdc`, `.json`, `.vlt`, `.cmake` (report-only first), and add
    `defect D\d+|contract (sec|§)`.
  Class P.
- **P-06 `tools/rtl_equiv.sh <filelist> <top> <git-ref>`.** Yosys
  `equiv_make; equiv_simple; equiv_induct; equiv_status -assert`, old tree
  against new, on a unit top. It turns "behaviour-identical" from a claim
  into a result for every class-S RTL item. Class P.
- **P-07 Build type, warnings, assertions.** Root `CMakeLists.txt:1-10`: no
  project file sets `CMAKE_BUILD_TYPE` ✔; Release arrives from DRAMSim3's own
  CMake file, so with `GPU_SIM_USE_DRAMSIM3=OFF` the simulator builds
  unoptimised, and the gate build defines `NDEBUG`, so all 69 `assert`s are
  compiled out ✔. Set the default explicitly; add `CMakePresets.json` with
  release, assertions-on and ASan+UBSan presets (a TSan preset that runs
  `test_multi_sm_threads`, `test_sim_thread_pool` and `test_hbm_dram_engine`
  at four threads); make the `check` target build before it tests (it has no
  dependency on the test targets today). Warnings: an interface target with
  `-Wall -Wextra -Wshadow -Wnon-virtual-dtor -Woverloaded-virtual
  -Wimplicit-fallthrough -Wmissing-declarations -Wduplicated-cond
  -Wlogical-op` and `-Werror`, on project targets only, with DRAMSim3 and
  Verilator includes marked SYSTEM. A syntax-only pass says the cost is
  small: one hit in the 51 simulator and runner translation units
  (`runner/src/backends/perf_sim_backend.cpp:427`), one missing anonymous
  namespace (`sim/src/sim_thread_pool.cpp:70`), three unused items under
  clang, and in the tests 47 missing field initialisers in seven files plus
  four unused names. `GPU_SIM_REG_VERIFY=ON` is inert in the default build
  today (`sim/CMakeLists.txt:74-83`). Check: `check` green under the
  assertions preset. Class P. Several § 7 items add debug assertions that
  only mean something once this exists.
- **P-08 Parameter-sweep lint.** A ctest that runs `verilator --lint-only -Wall`
  on `sm_top` at `NUM_WARPS` 4 and 16, `TENSOR_FIFO_DEPTH=8` and
  `STALL_REPL=1`. Two of those fail today (RS-09). Class P.
- **P-09 Prune agent worktrees.** `.claude/worktrees/` holds 13 directories,
  8.0 GB, 16 registered worktrees ✔; they pollute every `find` and `grep` an
  implementer runs. Owner decision, then `git worktree prune`.

---

## 5. Comment clean-up

### 5.1 What a file looks like afterwards

- **Header:** within budget, and only what P-01 rule 1 lists. The four
  things that leave are cycle walkthroughs, "why not X" and rank-split
  rationale (to the design note or deleted), measurements against the
  shelved part (deleted, with one line kept where a split is timing-driven:
  "timing-driven split; undoing it needs a fit"), and anything restated from
  another file.
- **One home per cross-unit contract.** Today the client-face protocol is in
  both `lsu_coalescer.sv:378-428` and `lsu_l1.sv:85-145`; the tag convention
  in `lsu_coalescer.sv:523-536` and `lsu_gather_file.sv`; the static-assert
  explanation in 13 files; the import-rule note in 19 files (49 lines).
- **Body:** the local why, at most six lines, no re-argument of the header.
- **Simulator headers:** one or two lines per member. "Null in unit tests"
  is said once per class, not at each of 63 setters and members. Reg / Wire
  mechanics are `reg.h`'s to explain, not each user's ("re-evaluated cycle
  would double-count" appears 22 times). A derivation lives once, at the
  constant or function that encodes it, in at most six lines.
- **`config.h` (80% comment) and `stats.h` (70%):** the per-field prose
  belongs in a generated reference built from a field table (SS-40, SS-41),
  not in the header.

### 5.2 RTL work table

One implementer per row group. Header lines are those above `module` or
`package`. Every file here is class C once P-03 and P-04 exist.

| File | Header | Comment | Code | Largest blocks to remove or move |
|---|---|---|---|---|
| `rtl/core/lsu_coalescer.sv` | 810 | 1,210 | 537 | `:599-697` 100 lines of 6.667 ns measurements ✔; `:699-742` repeats `:65-71` and `:205-289`; `:431-492` restates the state enum; `:378-428` duplicated in `lsu_l1.sv` |
| `rtl/core/l1_data_array.sv` | 672 | 1,146 | 626 | 30% walkthrough, 10% fitter rationale; `:574-580` contradicts area L3 |
| `rtl/core/lsu_l1.sv` | 656 | 1,341 | 869 | 40% soundness arguments; keep the numbered invariants, move the proofs |
| `rtl/core/tensor_stage.sv` | 500 | 878 | 558 | 30% walkthrough; `:367, 414-417, 466-468` stale |
| `rtl/core/warp_scheduler.sv` | 462 | 2,053 | 1,538 | Duplicate arguments `:398-420` vs `:1105-1153`, `:56-67` vs `:510-516`, `:286-350` vs the per-register flush comments (about 150 lines); about 450 lines move, 350 delete |
| `rtl/core/sfu_unit.sv` | 461 | 871 | 918 | 45% derivation (funnel and shift-select); about 300 lines move |
| `rtl/core/lsu_mem_if.sv` | 384 | 578 | 329 | `:189-195, 841-844` history |
| `rtl/core/fetch_unit.sv` | 376 | 701 | 338 | `:16-45` block-RAM clock-to-out rationale; `:347-348` stale |
| `rtl/core/copy_engine.sv` | 365 | 928 | 816 | `:298-365` the resolved-divergence record; 19 history lines |
| `rtl/core/lsu_gather_file.sv` | 359 | 631 | 337 | `:307-316, 430` stale; probe ids |
| `rtl/core/l1_mshr.sv` | 355 | 586 | 353 | Shelved-part pricing |
| `rtl/prim/prim_ram_mlab.sv` | 353 | 383 | 30 | 55% vendor text from the Cyclone V handbook; rewrite as a 40-line contract for the LUTRAM mapping (RC-05) |
| `rtl/core/smem_unit.sv` | 348 | 914 | 660 | |
| `rtl/core/decode_unit.sv` | 346 | 595 | 597 | `:47-91, 749-768` LUT-level and block-RAM rationale |
| `rtl/core/reconv_stack.sv` | 314 | 591 | 532 | `:81-109` shelved-part storage argument; `:7` cites a line range |
| `rtl/core/tensor_seq.sv` | 296 | 455 | 236 | |
| `rtl/prim/prim_ram_sdp_be.sv` | 269 | 352 | 173 | 63 Altera lines against 14 Xilinx (RC-05) |
| `rtl/core/l1_tag_array.sv` | 257 | 324 | 95 | |
| `rtl/core/sm_top.sv` | 253 | 510 | 705 | `:239-253` stale and shelved-part costs |
| `rtl/core/tensor_core_cluster.sv` | 250 | 400 | 287 | |
| `rtl/core/mem_port_splitter.sv` | 222 | 340 | 311 | Best header in the tree (35% contract, 45% invariants); only `:137-139, 191-193, 219-222, 357` stale |
| `rtl/core/tensor_drain.sv` | 207 | 308 | 179 | |
| `rtl/core/alu_unit.sv` | 189 | 462 | 591 | `:46-69, 93` the offset ledger (RC-03) ✔ |
| `rtl/core/lsu_agen.sv` | 185 | 295 | 200 | |
| `rtl/core/instr_buffer.sv` | 182 | 351 | 219 | |
| `rtl/core/lsu_cluster.sv` | 161 | 325 | 381 | |
| `rtl/core/soc_csr.sv` | 150 | 276 | 554 | |
| The other 62 files | under 150 each | | | 35 of them still exceed a 60-line header |

Named comment items beyond the per-file pass:

- **RC-01 Header pass, one implementer per file group** (the table). About
  −8,400 lines in `rtl/core`, −600 in `rtl/prim`. Check: P-03; lints;
  `ctest -R '^rtl_(lint|yosys|mutant_drift)'`.
- **RC-02 Duplicate arguments inside `warp_scheduler.sv`** (the three pairs
  above). −150.
- **RC-03 One schedule line per unit, written in terms of the package
  constants.** `alu_unit.sv:46-69, 93`; `multiply_unit.sv:49-60`;
  `divide_unit.sv:76-79`; `dispatch_pkg.sv:221-230, 284-293`. Each says
  "issue to arbiter is `issue_pkg::WB_OFF_<UNIT>`" instead of quoting a
  number that has since moved. −60. Pairs with RS-11.
- **RC-04 Remove every statement in § 5.3.** −120 in the pipeline core and
  about as many in the memory system. Check: the report-only lint's
  "future / does not exist" count goes to zero for the file.
- **RC-05 Prim wrapper headers** (owner decision 5): `prim_ram_mlab.sv:1-353`,
  `prim_ram_sdp_be.sv:1-263`, `prim_ram_sdp.sv:1-117` become contracts of at
  most 40 lines sourced from the AMD guides, as `rtl/CLAUDE.md` already
  requires; the handbook derivation and probe observations go to
  `rtl/synth/probes/README.md`. −700.
- **RC-06 De-vendor timing rationale in live code.** `fetch_unit.sv:16-45`,
  `decode_unit.sv:47-91, 749-768`, `warp_scheduler.sv:2995-3008, 3066-3071`,
  `rtl/common/pipe_delay.sv:31-36` ✔, `instr_mem.sv:64-90`, and shelved-part
  costs quoted as the unit's cost at `sm_top.sv:248-253`,
  `sm_outer_cluster.sv:132-136`, `dispatch_pkg.sv:51-53`, `gprf_file.sv:8-12`,
  `lsu_pkg.sv:82-89`, `lsu_mem_cluster.sv:4`, `l1_cluster.sv:3`,
  `mem_bus_wrapper.sv:2, 51-65`. One device-neutral line beside each
  attribute. −80 and up.
- **RC-07 Plan and defect ids in source.** `soc_csr.sv:2`, `load_bridge.sv:2`,
  `avl_axi3_bridge.sv:76` ("Track B1 / B2 / C"); `copy_engine.sv:298-365`
  (D1 to D6). The existing lint misses them (P-05 fixes that).

### 5.3 RTL statements that are false today

Fix or delete each; none needs a design decision.

Things that now exist but are described as absent or testbench-driven:

- The panic controller and its faces: `warp_scheduler.sv:326, 348, 442-447,
  499-500, 522-523, 631, 744, 785`; `sm_top.sv:245, 340, 438`;
  `sm_outer_cluster.sv:40-42, 257, 374` ✔; `issue_cluster.sv:38`;
  `reconv_stack.sv:443`. It is `soc_csr.sv:427-450, 674-679`.
- `wb_arbiter.sv:12-13, 21-22` ✔ ("until the scheduler exists", "the future
  scoreboard"); `warp_scheduler.sv:536` ("`opcol` has no such face yet");
  `alu_unit.sv:118-128, 202, 253` ("future reconvergence-stack unit");
  `sfu_unit.sv:399-402, 477`, `sm_top.sv:239-246, 298`,
  `sm_outer_cluster.sv:203-204` ("CSR / DMA RTL does not exist", "HPS
  bridge"); `dispatch_pkg.sv:389`, `issue_pkg.sv:38, 59`;
  `fetch_unit.sv:347-348`.
- `lsu_coalescer.sv:94-96, 775` (the outstanding counters "do not exist
  yet"; `scoreboard.sv:163, 210` consumes them); `lsu_gather_file.sv:307-316,
  430` (the arbiter "does not exist in RTL yet"); `tensor_array.sv:104`,
  `tensor_mem.sv:137-138`, `tensor_stage.sv:367, 414-417`;
  `mem_port_splitter.sv:137-139, 191-193, 219-222, 357` ("an AXI3 adapter
  would…", "a future persistent control plane").
- `lsu_l1.sv:624-627` ✔ (tag validity cleared "on reset and nowhere else";
  `l1_tag_array.sv:356` also clears on `flash_inv`). `l1_tag_array.sv:199`
  and `mem_port_splitter.sv:220` ("one launch per power-up"; `soc_csr`
  relaunches).

Numbers the code contradicts:

- `alu_unit.sv:48-51, 54, 60, 65-69, 93` ✔ (offset 5, then 6, results at
  N+7; the code is 8, `issue_pkg.sv:124`).
- `multiply_unit.sv:51, 53, 60` (12 then 13; the code is 15).
- `sfu_unit.sv:324` ("= 26"; the code is 28).
- `dispatch_pkg.sv:228` ("+ 5 = 277"; the code is + 7 = 279) and `:287-293`
  ("+ 2 = 26", "spec still 5-stage", a ledger in `sfu_unit.sv` that is not
  there).
- `dispatch_pkg.sv:384`, `issue_pkg.sv:268-269` (CPSHAPE "applied at issue";
  it is applied at dispatch).
- `decode_unit.sv:749, 759` ("31 terms"; there are 32).
- `issue_pkg.sv:135-141` (14 as where the result first reads high; the spec
  says E+16 and calls the constants an open item, which is owner decision 7).

Deployment shape and clocks:

- `hbm_port_mux.sv:2-3` ✔ and `rtl/cl/cl_gpu_soc/design/cl_gpu_soc_defines.vh:14`
  ("8 SMs × 4"; the shape is 6 SMs and 24 ports).
- `hbm_port_mux.sv:19-21` and `avl_axi3_bridge.sv:580-581`: the idle argument
  does not match the registered `idle_q` at `avl_axi3_bridge.sv:586-592`
  (see L-02).
- `avl_axi3_bridge.sv:127-129, 534-536`: says the splitter's gate bounds the
  ring; the bridge's own gate at `:367-368` does.
- `tensor_stage.sv:466-468` ("not routable at 150 MHz on this device").

References that no longer resolve:

- Simulator symbols with no match under `sim/` ✔: `complete_fill`
  (`lsu_l1.sv:25`, `l1_tag_array.sv:17`, `l1_mshr.sv:20`),
  `drain_secondary_chain_head` (`lsu_l1.sv:26`, `l1_mshr.sv:20, 218`),
  `current_entry_` (`lsu_coalescer.sv:12, 1045`).
- Line citations: `warp_scheduler.sv:53, 740` cite `opcol.sv:36-40`, now a
  different paragraph; `reconv_stack.sv:7` cites a `functional_model.cpp`
  range that has moved.
- `warp_scheduler.sv:1182, 1188` ("the reverse barrel"; none exists) and
  `:84, 1017, 1064, 2525` ("the two-rank stage"; it has three).
- `sm_outer_cluster.sv:132-133` ("no logic beyond three redirect-merge
  assignments"; `:497-500` adds the redirect veto).

Not opened, likely stale: `lsu_agen.sv:96, 212`; `lsu_cluster.sv:203, 237,
294`; `copy_mem_smem_cluster.sv:188`; `copy_engine.sv:483`;
`l1_fill_skid.sv:68`.

A cheap standing check for this class (P-10): every `` `symbol` `` a comment
attributes to the simulator exists under `sim/`, every spec section cited
exists (569 citations in the timing-model units alone), and any number
written beside `WB_OFF_*` or "offset" matches `issue_pkg`.

### 5.4 Simulator work table

There are no file headers here; the mass is per-member paragraphs in the
headers and banner essays in a few sources. Class C throughout, proof by
P-03. Targets are from block-by-block classification.

| File | Comment | Code | Target | What goes |
|---|---|---|---|---|
| `sim/src/timing/timing_model.cpp` | 758 | 1,380 | 340 | `tick()` is 407 comment lines over 205 code lines and the constructor 180 over 225; the wire-lifetime explanation appears three times (member doc, constructor wiring, top-of-tick reset); `:1020-1070` is a 51-line walkthrough. Mostly falls out of SS-30 |
| `sim/src/timing/warp_scheduler.cpp` | 732 | 733 | 440 | The seven issue-consumed arms (`:620-743`) carry about 95 comment lines saying the same thing (SS-17) |
| `sim/include/gpu_sim/config.h` | 486 | 122 | 140 | 67% of the comment lines are blocks of eight or more; per-field prose moves to a reference generated from the field table (SS-40); shelved-part fit numbers at `:199-201, 334-337, 392-394, 486-490` |
| `sim/include/gpu_sim/timing/warp_scheduler.h` | 480 | 214 | 265 | "Null in unit tests" at 12 sites; the walk at `:310-333`; comments about absent things at `:640-648` |
| `sim/src/timing/tensor_unit.cpp` | 477 | 511 | 335 | Derivations at `:14-62, 173-213` |
| `sim/src/timing/cache.cpp` | 457 | 824 | 320 | |
| `sim/include/gpu_sim/stats.h` | 451 | 191 | 110 | Per-counter prose duplicates `resources/trace_and_perf_counters.md` § 6, which already names 150 of the 151 members; keep one line each (unit and increment site) |
| `sim/include/gpu_sim/timing/cache.h` | 406 | 283 | 285 | The twelve-constant walk at `:68-142` |
| `sim/include/gpu_sim/timing/tensor_unit.h` | 338 | 184 | 200 | `:58-92` describes a census the code no longer computes |
| `sim/src/functional/functional_model.cpp` | 316 | 650 | 190 | |
| `sim/include/gpu_sim/timing/execution_unit.h` | 311 | 175 | 170 | `:24-57` walk; multi-line trailing comments inside initialiser tables at `:133-166, 186-213` |
| `sim/src/decoder.cpp` + `sim/include/gpu_sim/isa.h` | 303 | 554 | 120 | 43% restates the instruction table, which also lives in `types.h` and the functional model |
| `sim/include/gpu_sim/timing/timing_model.h` | 237 | 149 | 130 | |
| `sim/include/gpu_sim/timing/shared_memory_unit.h`, `dramsim3_memory.h`, `copy_engine.h`, `load_gather_buffer.h`, `ldst_unit.h`, `reg.h` | 185 to 257 each | | about −35% | `divide_unit.h:112-135` walk |
| The other 85 files | under 180 each | | | |

Named comment items:

- **SC-01 The per-file pass over the table above**, one implementer per
  named row, to the stated targets (about 2,550 lines to 1,030 in the six
  core files, 2,740 to 1,700 in the six largest unit files).
- **SC-02 Simulator-wide repetition.** "Null in unit tests /
  nullptr-tolerant" at 63 sites; "re-evaluated cycle would double-count" 22
  times; inventory row numbers used as cross-references
  (`tensor_unit.cpp:162, 664, 857`; `copy_engine.cpp:85, 452`;
  `cache.cpp:1273`; `shared_memory_unit.cpp:567`).
- **SC-03 History vocabulary the current lint misses.** 85 lines in the
  timing units, and 82 "defect D / contract §" lines across `sim/`,
  `runner/`, `tests/` and `tools/`: `warp_scheduler.h:218, 509`;
  `warp_scheduler.cpp:349, 713, 732`; `panic_controller.h:35, 61`;
  `panic_controller.cpp:21, 52, 81`; `decode_stage.cpp:88`;
  `timing_model.h:308`.

### 5.5 Simulator statements that are false today

Numbers the code contradicts:

- `execution_unit.h:31` ("default 3"; it is 4, `:71`); `:110-111` ("+ 2 …
  26"; the code gives occupancy + 4 = 28, `:243`); `:290-291`,
  `divide_unit.h:17`, `divide_unit.cpp:108` ("+ 5"; the code is + 7,
  `execution_unit.h:256`); `divide_unit.h:126-129` contradicts its own
  `:119-124`.
- `warp_scheduler.cpp:201-202` ✔ ("ALU 3, MUL 12, SFU 23"; the offsets are 8,
  15, 28); `:97` ("5-stage"; the SFU depth is 8); `:559` and
  `alu_unit.cpp:137` ("1-cycle" ALU; it has four stages).
- `tensor_unit.h:270-272`, `tensor_unit.cpp:251` ("2-cycle lookahead";
  `kTmemrdExecuteLookahead` is 3), `tensor_unit.cpp:247` (names
  `WarpScheduler::evaluate()`; the gate is in `select_rank()`),
  `tensor_unit.h:405-406` ("2 … at the default geometry"; it is 4 at 16
  banks).
- `stats.h:75-80` ✔ ("seven real ExecUnit values"; there are eight);
  `:101-102` ("v1: always 0"); `:131-137` ("zero on a single-SM run"; the
  self node counts); `:313` ("write-allocate compose"; the store path is
  no-write-allocate).
- `timing_model.cpp:1030, 1063` ("the six units"; eight are seeded);
  `:1034-1046` (the order list omits the copy engine, tensor unit and
  scratchpad unit); `:1058, 1090-1092` ("kept contiguous"; not in the panic
  branch).

Mechanisms described that are not what the code does:

- `timing_model.cpp:656-667` says the load/store unit gates its push on the
  registered stall; it is outside the freeze domain
  (`ldst_unit.cpp:157-158`), and `timing_model.cpp:1325-1327` says the
  opposite of the earlier comment.
- `timing_model.cpp:1029-1032` ("seed … the cross-stage RegFifo peers";
  `tick()` seeds none); `reg.h:356-359` ("seed() is a no-op", against its
  own body at `:405-420`).
- `multiply_unit.h:129` ("reset at the top of evaluate()"; it is at the end
  of commit); `cache.h:646-650` (a REGISTERED pair that is a `Wire<bool>`);
  `cache.cpp:1058-1063` (the stated reason for not using `seed_all()` does
  not hold, SS-52).
- `timing_model.h:383-385` ("set by enable_*_trace() helpers"; none exist);
  `:64-80` (a `GbarReady` hand-back no caller consumes, SS-07).
- `config.h:36-38`, `config.cpp:31-34` ("RTL replay capture fixtures pin
  32"; nothing sets the variable and the RTL is 16 banks); `config.h:505-508`
  (the backend list omits `hbm_f2`).
- `isa.h:27-28`, `decoder.cpp:253` ("0x5–0x7 reserved"; 0x5 is SETRPC and
  0x6 is JOIN); `isa.h:65-67` (custom-2 is fully allocated).
- Retired names: `operand_collector.cpp:11-12`, `sfu_unit.cpp:13`,
  `writeback_arbiter.cpp:106` (VDOT8, the "accumulator file");
  `divide_unit.cpp:96`, `shared_memory_unit.h:201` (a "TLOOKUP" unit).
- `runner/include/runner/backends/perf_sim_backend.h:10-17` ("epoch
  rotation"; the timing path is lockstep); `runner/src/main.cpp:10-44` (the
  usage text omits `--issue-boundary-trace`, `--memory-backend` and every
  config key, and hard-codes "1-8").
- `functional/memory.h:259-260` (`write_byte` "test convenience"; CPASYNC
  uses it); `functional_model.h:103-104` ("above"; it is below).
- `resources/cpp_coding_standard.md:273` ("No `shared_ptr`"; 19 uses),
  `:17` (UPPER_SNAKE constants; the code has 49 `kCamel`), `:285-296` and
  `:553` (stale examples).

---

## 6. RTL source

Paths are under `rtl/core/` unless they start with `common/`, `prim/` or
`cl/` (`rtl/cl/cl_gpu_soc/design/`).

### 6.1 Pipeline and control core

- **RS-01 One writeback skid face.** The registered-stall skid rank and its
  selected face are copied in `alu_unit.sv:1084-1131`,
  `multiply_unit.sv:460-509` ✔, `sfu_unit.sv:1831-1880`. New
  `common/wb_skid_face.sv`: `clk, rst_n, in_valid_q, in_warp_q, in_dest_q,
  in_mask_q, in_data_q, stall_q, stall_band_q[WB_SKID_REPL]` to `out_valid,
  out_warp, out_dest, out_mask, out_data`; it absorbs
  `dispatch_pkg.sv:87-107`. Class S. −90. Check: equivalence per unit.
  Overlap: area M4 and S10 (decide M4 first; if it lands there is one
  instance, not three).
- **RS-02 Named stall-replica map.** Absolute index literals are spread over
  `issue_cluster.sv:111, 408-417, 426-436`, `sm_outer_cluster.sv:165,
  424-430, 439-448`, `sm_top.sv:289-292, 670-675, 690-697`, and
  `stall_idx()` is defined three times. One `WB_STALL_*` list and one
  `stall_idx(repl, idx)` in `dispatch_pkg`; derive the 13 / 17 / 25 floors
  and the `13 + 3*WB_SKID_REPL` default from it. Class S. −40. Check:
  equivalence on `sm_top` at `STALL_REPL` 1 and default.
- **RS-03 Contain the replica vector.** `issue_cluster.sv:337`, the cluster
  ports above it, the unit pins at `alu_unit.sv:276-283`,
  `multiply_unit.sv:133-140`, `sfu_unit.sv:499-506`, and the 26-wide port at
  `tensor_core_cluster.sv:358-377`. A `wb_stall_bank_t` packed struct with a
  named field per consumer, built by one small map module at `sm_top`, so no
  level knows another level's indices. Class S. Medium. After RS-02.
- **RS-04 Remove the dead scratchpad deadline and logical clock.**
  `warp_scheduler.sv:493, 771-782, 1057, 1068-1069, 3699-3705, 3769-3783`
  ("NO CONSUMER EXISTS"); `LC_W` at `issue_cluster.sv:104, 360-362`,
  `sm_outer_cluster.sv:159`, `sm_top.sv:276, 757-759, 964-966`. Class S
  (already trimmed at `sm_top`). −60. Depends on owner decision 7.
- **RS-05 `sfu_unit`'s unused `dp_rs2_q`** (1,024 bits): `sfu_unit.sv:475,
  1893`. Class S. −5.
- **RS-06 `sm_top` sink plumbing.** 43 `unused_*` nets at
  `sm_top.sv:754-793, 954-1001, 1171-1190, 1253-1283`. Bundle each cluster's
  observation-only outputs into one vector, or drop those no testbench
  reads. Class S. −100. See also RS-42.
- **RS-07 Verdict structs in the scheduler.** `warp_scheduler.sv:1728-1747,
  2280-2374, 2550-2581, 1233-1241, 3442-3454`: about twenty parallel
  per-entry vectors become two packed structs (reset control, no-reset
  data) and one pair mux. Class S. −70. Overlap: area M5.
- **RS-08 `P1M_*` / `P2M_*` tables** (`warp_scheduler.sv:971-1000`) as one
  constant function over an offset array. Class S. −22.
- **RS-09 Make the geometry parameters honest.** `warp_scheduler.sv:464` vs
  `:826`: `WARP_W` is not derived, and lint fails at `NUM_WARPS=16`
  (`:3311`, reproduced). `:898`: `IFT_W` is sized from the tensor FIFO depth
  alone, and lint fails at `TENSOR_FIFO_DEPTH=8` (`:1604`, reproduced).
  Independent `NUM_WARPS` / `WARP_W` pairs also at `scoreboard.sv:70-71`,
  `fetch_unit.sv:378-379`, `decode_unit.sv:348-349`,
  `instr_buffer.sv:184-185`, `sm_top.sv:257-258`. Derive
  `WARP_W = $clog2(NUM_WARPS)` and size `IFT_W` from the largest cap. Class S
  at the default geometry. Check: P-08. Pairs with G-03.
- **RS-10 Merge `issue_pkg` into `dispatch_pkg`**, or keep both and do RS-11.
  The merge removes `issue_pkg.sv:76-81` and makes `WB_OFF_SFU`,
  `WB_OFF_DIVIDE`, `SPACING_SFU` and `BITMAP_LEN` derived; it touches 403
  references in 29 files and 17 file lists. Class S. Large.
- **RS-11 Elaboration guards for the hand-synchronized constants.** None
  exist today. In `issue_cluster`: `OP_W`, `UNIT_W`, `NUM_REGS`;
  `$bits(ib_entry_t)` against `issue_pkg.sv:307` ("+ 17");
  `$bits(dispatch_bundle_t)` against `dispatch_pkg.sv:415` (a literal 3);
  `reconv_stack.sv:477`; `sfu_unit.sv:764`;
  `WB_OFF_SFU == SFU_OCCUPANCY + 4`; `WB_OFF_DIVIDE == DIV_WC_COMPUTE + 7`;
  `BITMAP_LEN`; `SPACING_LDST` against `sm_top.sv:280`; the multiply offset
  against its `NUM_LANES`. This is the cheapest protection for the
  writeback arbiter's one-hot merge (`wb_arbiter.sv:285-304`), which today
  rests on those numbers being right. Class S. +40 lines.
- **RS-12 `wb_face_t {warp, dest, mask, data}`.** `issue_cluster.sv:283-307,
  400-404, 445-469, 604-613`; `wb_arbiter.sv:113-135`;
  `sm_outer_cluster.sv:458-467`; unit ports. Class S. −80. Overlap: area S1
  and S2 (land before or after, not interleaved).
- **RS-13 Sideband structs and loops.** ALU e0 / e1 / e2 control
  (`alu_unit.sv:455-470, 501-518, 683-706, 725-749, 822-844, 856-879`);
  multiply `cs1..cs3` / `s1..s3` (`multiply_unit.sv:311-385`); SFU `v0..v6`
  (`sfu_unit.sv:1209-1234`); reconvergence `s0..s2`
  (`reconv_stack.sv:505-544`). Class S. −110. Overlap: area S5 and S6.
- **RS-14 SFU descriptor record struct.** `sfu_unit.sv:559-576, 763-772,
  855-917, 994-1061`; removes two hand-ordered concatenations (`:768-772`,
  `:880-884`) that must match each other. Class S. −90. Overlap: area M7.
- **RS-15 `common/group_feed.sv`.** The group-serial feed in
  `multiply_unit.sv:155, 183-201, 238-274` and `sfu_unit.sv:527, 1118-1136,
  1167-1192`: `clk, rst_n, en, take, in_data[GROUPS*GRP_W]` to `feed_v,
  feed_last, feed_data[GRP_W], active_q`. Class S. −60. After area M7.
- **RS-16 Decode term vector.** `decode_unit.sv:569-575, 643-649` and its
  register block as `t_d / t_q[T_N]` with enum indices. Class S. −50.
- **RS-17 `rv_pkg`.** Opcodes, B and J immediates and branch-funct3 legality
  are duplicated at `fetch_unit.sv:585-586, 622-626, 666-669` and
  `decode_unit.sv:430-444, 545, 739-743`. Class S. −25. Generated by G-01
  once that exists.
- **RS-18 Field accessors in `dispatch_pkg`.** Literal op-field slices at
  `alu_unit.sv:326-335`, `reconv_stack.sv:501-503`,
  `warp_scheduler.sv:3522-3523`, `decode_unit.sv:873-892`; a `writes_rd()`
  for six copies (`alu_unit.sv:505`, `divide_unit.sv:208`,
  `multiply_unit.sv:177`, `sfu_unit.sv:825`, `warp_scheduler.sv:1837,
  2205`); branch-condition codes at `alu_unit.sv:791-796`. Class S.
- **RS-19 `common/rr_ptr.sv` and a one-hot decode function.** The
  round-robin pointer at `warp_scheduler.sv:946-949, 3305-3311` and
  `fetch_unit.sv:530-532, 1053-1061`; `en ? (ONE << i) : 0` nine times
  (`scoreboard.sv:196-210`, `instr_buffer.sv:423-425, 455-457`,
  `warp_scheduler.sv:3081`, `sm_outer_cluster.sv:497`). Class S. −30.
- **RS-20 Magic numbers.** `66` at `multiply_unit.sv:283-304, 396-397, 519`;
  fixed-point constants at `sfu_unit.sv:631-662, 1311-1352`; hand-computed
  `$clog2` at `sfu_unit.sv:519, 521`, `alu_unit.sv:1012`,
  `dispatch_pkg.sv:235`, `issue_pkg.sv:77`; the `[11:0]` tensor-memory row
  at `warp_scheduler.sv:763, 1158, 3538` and `issue_cluster.sv:255, 353,
  734`; cause codes at `warp_scheduler.sv:3816`. Class S.
- **RS-21 Package constants nothing references** (a testbench `import` would
  not show; confirm): `GPRF_DEPTH` (recomputed at `gprf_file.sv:100`),
  `SFU_GROUPS` (recomputed at `sfu_unit.sv:516`), `FIXED_MUL`, `FIXED_SFU`
  (`issue_cluster.sv:465-469` relies on concatenation order instead),
  `SPACING_ALU`, `LS_SZ_*`, `COPY_OP_CPASYNC`, `ALU_CSR_WARP_ID`,
  `DIV_V_DIVU`, `MUL_V_MULHSU`, `SFU_V_TLOOKUP`. Use or delete. Class S.
- **RS-22 One home for the FIFO-cap defaults.** Literals at
  `warp_scheduler.sv:481-484`, `issue_cluster.sv:99-103`,
  `sm_outer_cluster.sv:154-158` beside `sm_top.sv:271-275`. Class S.
- **RS-23 Small.** `opcol.sv:99-104` drives two identical read enables and
  warp selects; `instr_buffer.sv:341-347` are pure aliases;
  `instr_buffer.sv:497-508` is a triple that wants a function. Class S. −20.
- **RS-24 Use-before-declaration.** `warp_scheduler.sv:2340` uses `pk_d`,
  declared at `:2862` ✔; also `:2642, 2668, 2681`; `copy_engine.sv:1109-1113`
  uses `row_pop`, declared at `:1493`. Eleven sites; fixing them is what
  lets slang be the style lint (P-11). Class S.

Structure:

- **RS-25 Split `sfu_unit.sv`** (1,896 lines) at three seams:
  `sfu_desc_predecode` (combinational, `:554-772`), `sfu_lane`
  (`:1290-1768`; `clk, stall, v2, x[32]`, the record struct and the table
  write face in, `res[32]` out), and the face through RS-01 and RS-15.
  Class S. Medium. After RS-14.
- **RS-26 Split `warp_scheduler.sv`** by rank: `ws_elig` (`:1300-2374`),
  `ws_select` (`:2376-3072`), `ws_act` with the state (`:3074-3818`). The
  cost is the verdict structs (RS-07) plus about 15 committed-state vectors
  as ports. Class S. Large. Only after RS-07 and its comment pass; the
  module is one three-rank machine, so this is optional.
- **RX-01 `opcol_wb_cluster.sv`** (188 lines) is instantiated by no design
  module ✔; only its testbench and two shelved probes use it. Retire or mark
  test-only.
- **RX-02 The scratchpad-load reservation constants** (owner decision 7).
  `issue_pkg.sv:148, 160` hold 14 and 9 against the spec's E+16 and E+11, so
  the reserved slot is always missed. Either correct both constants (and the
  simulator's mirror, SX-03) or remove the reservation, its deadline stamp
  (RS-04) and the bitmap arm. Class X.
- **RX-10 Two residency planes with different launch semantics.**
  `fetch_unit.sv:338-357` and `warp_scheduler.sv:3078-3155` each keep a
  per-warp residency bit; `fetch_unit.sv:347-348` says the duplication
  "collapses when the control plane lands", which it has. Class X.

### 6.2 Memory system

- **RS-30 Dead read-response address.** `lsu_mem_if.sv:865-914`:
  `rd_resp_addr_q` is sunk by both consumers (`lsu_l1.sv:2315`,
  `copy_mem_smem_cluster.sv:351`). The issued-read FIFO (20 × 32) becomes an
  occupancy counter, the metadata FIFO narrows from 37 to 5 bits, and the
  port leaves `lsu_mem_cluster` and `l1_cluster`. Class S (synthesis trims
  it today). Check: the replay schema, `ctest -R 'rtl_.*lsu'`; confirm no
  testbench observes it.
- **RS-31 The address-generator metadata record, defined once.** LSB tables
  at `lsu_agen.sv:260-265`, `lsu_addr_fifo.sv:187-192`,
  `smem_front.sv:148-153`; the `META_W` formula restated at `lsu_agen.sv:207`,
  `lsu_addr_fifo.sv:120`, `lsu_cluster.sv:190, 388`,
  `copy_mem_smem_cluster.sv:137`, `smem_front.sv:108`, `sm_top.sv:509`. One
  packed struct with `$bits`. Class S. −40 and four guards.
- **RS-32 Line geometry in one place.** `OFF_W`, `LADR_W`, `TAG_W`, `SET_W`,
  `BEATS` are re-derived in 12 files in two spellings (`lsu_l1.sv:909` vs
  `l1_tag_array.sv:320`). Part of G-03.
- **RS-33 Dead outputs.** `lu_rtag_q` (`l1_tag_array.sv:306`);
  `ms_alloc_done_q`, `ms_alloc_secondary_q`, `ms_alloc_idx_q`,
  `ms_erd_is_store_q`, `ms_erd_secondary_q` (sunk at `lsu_l1.sv:2312-2316`).
  Class S.
- **RS-34 Drop the constant burst count.** `lsu_pkg.sv:93, 97` ✔:
  `BURSTCOUNT_W = 11` is the shelved board's bridge pin width; it rides
  every link rank, FIFO and skid and is sunk at `avl_axi3_bridge.sv:650`.
  Drive `LINE_BEATS` at the Avalon harness edge; the command entry narrows
  from 332 to 321 bits. Class S on the F2 netlist. Check: `soc_top` probe FF
  count unchanged.
- **RR-01 Write-through record state.** `lsu_l1.sv:1175-1284, 2130-2260`:
  the ledger, pending bit, shadow slot and hold flags all encode "at most
  two in-order records". One two-deep record queue owned with the transport,
  exposing reserved lines to the screen. Class R. Sequence with area L1,
  which moves the same boundary.
- **RR-02 Drain suppression.** `lsu_l1.sv:1152-1172`: three overlapping terms
  plus `rel_prev_*`, each "covering one" case; a per-entry draining bit in
  `l1_mshr` would say it once. Class R; wants a second reader.
- **RX-03 Install-race mechanisms.** The tag array's `cmd_stall`, `stale_q`
  and the same-row interlock (`lsu_l1.sv:1299-1310`) are three covers for
  one hazard with contiguous one-cycle seams. A single set-match bounce is
  simpler but shifts retry cycles. Class X.

### 6.3 Tensor core

- **RS-35 Counters from the parameter.** `tensor_array.sv:184-197, 336` uses
  4-bit counters "sized by DIM == 16"; derive from `$clog2(DIM)` with a
  guard. Rename `str_ready_next3` (15 uses across `tensor_stage`,
  `tensor_seq`, `tensor_core_cluster`), which bakes the read lead into a
  name. Class S.
- **RX-04 The array's input stage.** `tensor_array.sv:44-58`,
  `tensor_pkg.sv:110`: one cycle per tile matmul and 256 flops, justified by
  the shelved fitter's lack of floorplan control. Removing it changes cycle
  counts; the simulator already has the knob. Class X.

### 6.4 SoC, control plane and F2 shell

- **RS-36 Bus bundles as packed structs.** `cl_core.sv:95-157, 229-334,
  419-641, 736-952`; `hbm_port_mux.sv:67-164, 217-266`; `load_router`; the
  three bridges' port lists; `soc_top.sv:493-501, 666-735`. A `bus_pkg` with
  `axi3_req_t / rsp_t`, `axi4_req_t / rsp_t`, `avl_req_t / rsp_t`, widths as
  package constants, unpacked once at the vendor seam. Use per-generate
  scalar struct variables, since the Yosys default frontend mishandles
  `arr[i].field`. Class S. About −700 code lines (`cl_core` −450,
  `hbm_port_mux` −120, `load_router` −110). Check: lint and the Yosys smoke,
  `rtl_cl_*` and `rtl_soc_*`, the `cl_core` probe census unchanged. Before
  RX-05.
- **RX-05 Give the host window its own HBM port.** At six SMs, ports 24 to
  31 are tied off (`cl/cl_gpu_hbm_wrapper.sv:526-544`), yet the host shares
  SM 0's channel 0 through `hbm_port_mux.sv` (268 lines, two synchronizers,
  a clock-ratio safety argument, and a 2:1 mux on a 450 MHz path). Keep the
  mux only under `NUM_SMS*NUM_CHANNELS == 32`. Class X. Check: the
  `--rtl-cl` gates and an on-request F2 build. Removes L-02.
- **RS-37 Split `ctl_out_t`** into status and harness-only planes:
  `soc_top.sv:337-375, 615-653`; `cl_core.sv:957-962` sinks nine fields.
  Class S. −40.
- **RS-38 Host register map as named constants.** `soc_csr.sv:723-727,
  757-786, 850-858`: 33 address literals, each written two or three times,
  mirrored by hand in `rtl/harness/cl_core/cl_core_harness_impl.h:28-33`.
  Class S; generated by G-02.
- **RS-39 One legality function** in `host_data_bridge.sv:289-325` (AW and AR
  twins) and `:526-542` (a duplicate decrement). Class S. −25.
- **RS-40 Remove one-value parameters.** `NUM_WARPS` / `WARP_W` on `cl_core`,
  `soc_top`, `soc_csr` and about ten load/store modules (37 hookups), all
  forced equal to package constants by `sm_top.sv:527-535`. Class S. With
  G-03.
- **RX-06 The vendor seam.** `cl/cl_gpu_soc.sv:99-178`: seven unrolled reset
  synchronizer and pipe pairs into a generate (−55);
  `cl/cl_gpu_hbm_wrapper.sv:360-447`: a dead `AXI4_INTERFACE == 1` branch;
  `:575-1649`: 32 named-pin blocks that only a macro or generator would
  shrink (−1,050), at the cost of diffability against the vendor's source;
  `CL_NUM_SMS` defaults to 8; `axi_wid`, `axi_arsize`, `axi_awsize` are
  dropped at the seam (`:581, 587`). Owner call per sub-item.
- **RX-07 A combinational path AXI forbids.** `host_data_bridge.sv:484-485`:
  `s_arready` depends on `s_awvalid` through shell `awvalid` to `aw_take` to
  `arready`. Functionally false because the router's states are exclusive,
  but timing analysis sees it. Drop `!aw_take` under a stated exclusivity
  contract, or use a registered turn bit. Host plane only. Class X.

### 6.5 `rtl/common` and `rtl/prim`

- **RS-41 One static-assert idiom** (owner decision 4). 110 phantom-module
  asserts against 29 `$error` ✔; `$error` already passes Verilator, the
  Yosys smoke and the F2 flow, and the phantom form exists for Quartus.
  Class S. −13 boilerplate paragraphs.
- **RS-42 Unused-output sinks.** 57 sink assigns plus declarations in the
  memory and SoC files, mostly FIFO `size_q` / `pushes_q`. Leave the pins
  open under one waiver file. Class S. −120.
- **RS-43 The missing shared blocks.** The coding standard names skids and
  counters as `rtl/common` material; neither exists. Inline skids at
  `mem_port_splitter.sv:377-531` and in `mem_port_link_far.sv`; wrap
  counters at `avl_axi3_bridge.sv:380, 411-417`, `mem_port_splitter.sv:537,
  652`, `mem_bus_wrapper.sv:205, 300`. Proposed `skid_reg(clk, rst_n,
  in_valid, in_data, in_stop_q, out_valid_q, out_data_q, out_stall)`.
  Class S if shape-preserving.
- **RS-44 `common/fifo_occ.sv`.** The occupancy core is written three times:
  `common/fifo_reg.sv:120-195`, `fifo_ram.sv:145-256`,
  `fifo_mlab.sv:126-189`. `clk, rst_n, tick_en, push_fire, pop_fire` to
  `size_q, size_d, full_q, pushes_q`. Class S. −50. Overlap: area S3, S14.
- **RX-08 `prim/prim_mult8_s.sv`** is built and tested in the gate
  (`rtl/CMakeLists.txt:54, 258-263`) for shelved probes only; `prim_ram_mlab`
  and `fifo_mlab` carry the shelved vendor's names for what is LUTRAM on the
  target. Rename or fence. Owner decision 5.

### 6.6 Fitter residue in live code (class R unless marked)

Each of these exists because of the shelved fitter. The repository's own
later finding (`rtl/CLAUDE.md:209-216`, `common/fifo_mlab.sv:243-248`) is
that Vivado merges such copies and re-derives them through buffers, so they
may be costing LUTs and readability for nothing. Each needs a refit to
decide; batch them with the area list's fits.

- **RR-03 Select-recurrence copies.** `warp_scheduler.sv:2995-3064`: 13 kept
  nets repeating one expression so a fanout-1 LUT packs with each flop. One
  shared pick. −45. Refit `warp_scheduler` and `sm_top`.
- **RR-04 Kept mux topology on the writeback path.** `alu_unit.sv:1115-1119`,
  `multiply_unit.sv:493-497`, `sfu_unit.sv:1864-1868`, `wb_arbiter.sv:276-279`:
  `keep` / `dont_touch` on about 4,100 bits pins skid-select, fixed OR and
  winner mux as three separate levels. These attributes will block the LUT
  merging that area S1 and S2 count on; decide together with area M4.
- **RR-05 The `altsyncram` branch.** `prim/prim_ram_sdp_be.sv:264-268,
  306-438, 536-538`, the tree's only preprocessor use, about 135 lines. Move
  to a file only the shelved file list selects. Class S for Vivado; owner
  decision 5.
- **RR-06 Hand-grouped LUT trees.** `decode_unit.sv:769-786` (`legal_part`),
  `fetch_unit.sv:880-914` (`addr_part`) as plain reductions. −30.
- **RR-07 `common/pipe_delay.sv:37`** carries only an Altera attribute ✔, so
  Vivado is free to infer shift-register LUTs for the deeper instances
  (`sfu_unit.sv:1242, 1445, 1500, 1524, 1577`). Add an explicit style
  parameter, or state that SRLs are intended (then it is class C).
- **RR-08 Net-level `keep` replicas in the copy engine.**
  `copy_engine.sv:1005-1006, 1269` (`LOAD_REPL = 4`). Try `LOAD_REPL = 1`.
  Overlap: area M1, M2.
- **RR-09 Freeze replica vector** in `tensor_stage.sv:464-481` and the
  26-bit port; try `STALL_REPL = 1` after RS-03.
- **RR-10 Dual line pins and duplicated alias compares.**
  `lsu_l1.sv:1267-1284`, and the one-edge-late ledger push at `:1182-1192`:
  three extra 25-bit compares and extra state.
- **RR-11 Remove idle-lane parking.** `mem_port_splitter.sv:502-503` and the
  `dn_writedata` / `dn_byteenable` gating in `mem_port_link_far.sv` force an
  AND/OR per bit in front of the bridge write FIFO's RAM pins, 288 bits × 4
  channels per SM, about 0.6 to 1.2K LUTs per SM in the congested die.
  Confirm no testbench relies on parked zeros.
- **RX-09 Ranks that exist for the shelved block RAM's clock-to-out.** The
  fetch raw-capture rank and the decode `dq` split (`fetch_unit.sv:16-45`,
  `decode_unit.sv:47-91`); the address-generator rank (`lsu_agen.sv:42-45`);
  the array command rank (`lsu_l1.sv:50-61`). Removing any of them changes
  the schedule. Class X; note them, do not start.
- Leave alone: the ALU's `e0_*_x_q` bands and the FIFO enable replicas
  (`common/fifo_reg.sv:148-150`), which the area list already examined and
  rejected.

### 6.7 Cheap structural safety (code, not test collateral)

- **RS-45 Elaboration guards for couplings that live in comments.** In
  `cl_core`: `SLICE_REMAP != 0` requires `CH_SEL_LSB == 29` and
  `CH_SEL_LSB + $clog2(NUM_CHANNELS) == 31` (today only
  `avl_axi3_bridge.sv:83-84, 231` and `cl_core.sv:160` say so);
  `RST_HOLD_CYCLES >= LINK_STAGES + 2` (`soc_csr.sv:162` is a bare 8),
  passed from `cl_core` the way `ZERO_GUARD_CYCLES` already is (`:349`);
  `SETTLE_CYCLES` against the pipe depth; the slice identity reset fits
  `BASE_W` (`soc_csr.sv:806-808`). Class S. Zero cost.
- **RR-12 Overflow observability with no new plumbing.**
  `avl_axi3_bridge.sv:622-630`: OR `axi_rvalid && resp_full` and
  `axi_bvalid && b_full` into `err_axi_q`, which already reaches STATUS
  bit 7. The R and B crossings push with `full` ignored ✔
  (`:513-554`). Two LUTs.
- **RR-13 Self-bounding gates instead of prose.** Bridge: a registered "room
  for one more line" from `rd_beats_d` into `rd_block`
  (`avl_axi3_bridge.sv:363`). Splitter: `!tk_full_q` into `bh_admit` for
  reads (`mem_port_splitter.sv:461`). Neither asserts under conforming
  traffic. Check the wait-request timing family.
- **RR-14 One sticky violation bit per SM.** Unguarded pushes at
  `mem_port_splitter.sv:575, 612`, `mem_port_link_far.sv:148`,
  `mem_bus_wrapper.sv:278`, `lsu_mem_if.sv:959-963` (three queues),
  `l1_fill_skid.sv:201`, `lsu_addr_fifo.sv:328`, and the splitter's
  write-counter underflow (`mem_port_splitter.sv:693`). One bit through
  `ctl_out_t` to a new STATUS bit and a per-SM map. About 12 flops per SM.
- **RR-15 A per-port AXI error map register.** `soc_csr.sv:750`: 24 flags OR
  to one bit today.
- **RR-16 Both synchronizer flops marked.** `common/sync_2ff.sv:42` puts
  `ASYNC_REG` on the first stage only ✔.

### 6.8 Standard drift, mechanical

Counts are from scripts. Whether to fix or exempt is owner decision 4.

- Registers without `_q`: `fetch_unit.sv:555-556`; `warp_scheduler.sv:1177-1178,
  1275-1278`; `sm_top.sv:727`; `common/ctrl_pipe.sv:75, 81`; `mem_port_link`
  (`bwd`, `rsp_valid`, `rsp_data`); eight `load_bridge` outputs (`:277-292`).
- Combinational signals named `_q`, about 25: `gbar_sync_node.sv:146`,
  `copy_engine.sv:1500`, `l1_cluster.sv:771-774`, `lsu_dispatch.sv:221-230`,
  `smem_unit.sv:1676-1678`.
- `always_ff` blocks with neither a reset branch nor a `// no-reset:` tag:
  `decode_unit.sv:1266`, `warp_scheduler.sv:2890`, `divide_unit.sv:426, 543`,
  `sfu_unit.sv:801, 1025`, `sm_top.sv:737`, `common/ctrl_pipe.sv:89`,
  `common/fifo_mlab.sv:278`, `common/pipe_delay.sv:39`; non-canonical tags at
  `divide_unit.sv:600`, `common/butterfly_net.sv:154`. A tag often covers two
  blocks, so the check must read the nearest comment paragraph.
- Size casts outside constants: `sfu_unit.sv:1333`; `reconv_stack.sv:624,
  625, 714, 809, 823, 827, 837, 855`; `soc_csr.sv:449, 654, 807`;
  `soc_top.sv:517-518`; `smem_unit.sv:526, 528`.
- Inline `genvar` (5), generate constructs outside a `generate` region (6),
  `$error` and generate-less `if` in `common/ctrl_pipe.sv:64-67`,
  block-comment lint pragmas (52 lines in 16 files), `for (int i …)` loop
  variables (69).
- Every `keep`, `dont_touch` and `dont_merge` (71 attribute lines) should
  carry an adjacent line naming a reason that holds on the target part.

---

## 7. Simulator source

Paths are under `sim/src/timing/` or `sim/include/gpu_sim/timing/` unless
they say otherwise. Every class-S item here is cycle-identical; the check is
`check` plus byte-identical benchmark `RESULT` lines unless stated.

### 7.1 Bugs and modelling defects

- **SB-01 Multi-SM `hbm_f2` time bases are offset.** Each `HbmF2Channel`
  counts its own `sm_cycle_` from the SM's first tick (`hbm_f2.cpp:976`) ✔
  while the shared `HbmFabric` counts machine cycles from cycle 1 (`:748`)
  ✔; in `MultiSmMachine` the SMs first tick after the launch pipe
  (`multi_sm_machine.cpp:35, 99-124, 152`), three cycles later at the
  default link depth. Commands are stamped in the fabric's past, so the
  synchroniser wait in `issue_cdc` has already elapsed, and responses are
  compared against a lagging counter and arrive three cycles late. Fix:
  delete the channel's counter (`hbm_f2.h:665`), add
  `HbmFabric::current_sm_cycle()`, use `X = fabric_->current_sm_cycle() + 1`,
  and assert `sm_cycle == sm_cycle_ + 1` in `push_cdc`. Class B. Single-SM
  runs are unchanged (the splitter steps its fabric after its channels,
  `mem_port_splitter.cpp:387-395`); multi-SM `hbm_f2` cycle counts move, so
  the multi-SM `hbm_f2` figures are re-measured afterwards. Small.
- **SB-02 `WritebackEntry::active_mask` is never set on three sources** ✔:
  `divide_unit.cpp:92-105`, `shared_memory_unit.cpp:337-350`,
  `load_gather_buffer.cpp:345-353`. The writeback boundary record then
  carries the default `0xFFFFFFFF` (`writeback_arbiter.cpp:236-238`), and
  `mask` is a compared field in `tools/issue_stream_diff.py:47`. Set it from
  `trace.active_mask` / `buf.expected_mask`. Class B. Check: the
  issue-stream comparison on a divergent divide or load kernel. With SS-12.
- **SB-03 The operand collector's `busy_` and `instr_` are vestigial** ✔.
  `operand_collector.cpp:14, 66` set and clear `busy_` within one
  `evaluate()`, so it never commits true: `current_busy()`,
  `resident_warp()` and `current_instruction()` are constant in production,
  the `OPERAND_COLLECT` trace state is unreachable (`timing_model.cpp:1633`),
  `opcoll_busy` is always false (`:1520`) and the drain terms at `:639,
  1395` are vacuous. Delete both registers and derive occupancy from
  `output_.current()`. −40. Trace output changes; check the snapshot tests.
- **SB-04 Two tensor counters are never written** ✔:
  `tensor_stream_interstream_violations` and
  `tensor_stream_bank_conflict_cycles` (`tensor_unit.h:93-112`,
  `tensor_unit.cpp:985, 999, 1006`). Delete the fields, the counters and the
  35-line header comment. −70. Removes two report keys.
- **SB-05 The panic branch seeds far fewer registers than the normal
  branch** (suspected; not executed). `timing_model.cpp:779-810` seeds the
  gather file, coalescer, warps, panic controller and scoreboard ✔; the
  normal branch also seeds the scheduler, operand collector and all eight
  units (`:939-948`) ✔. After a frozen trigger tick the tensor and copy
  FIFOs may keep staged pushes that the first panic tick stages again. A
  directed test (a fault latched the cycle before a writeback-stall tick
  with a tensor fill in flight) decides it. Falls out of SS-30.
- **SB-06 Fatal checker exceptions escape `main`.** The store-collision and
  pending-row-read checkers throw (`functional_model.cpp:213`,
  `warp_scheduler.cpp:268`) and nothing catches (`runner/src/main.cpp:109`,
  `perf_sim_backend.cpp:415-420, 430, 448`), so the process aborts with no
  statistics and an unfinished trace. `--trace-file` to an unwritable path
  (`timing_trace.cpp:74`) and a single-SM `dramsim3` run without an ini
  (`dramsim3_memory.cpp:29-32`) die the same way. Catch in `main` with a
  distinct exit code and around the run to print statistics. Class B. Check:
  a store-collision kernel exits cleanly with valid trace JSON.
- **SB-07 Number and boolean parsing.** `config.cpp:689, 925` ✔ use
  `stoul` in base 10 with no full-consumption check: `--start-pc=0x100`
  becomes 0, `4x` becomes 4, and values at or above 2³² truncate. Reuse
  `parse_u32_field` (`runner/src/memory_dump.cpp:15-28`). Booleans accept
  `"true"` only in JSON (`:650-654`) but `true|1` on the command line
  (`:804-808`), and anything else is silently false. Class B.
- **SB-08 `validate()` lacks the DRAMSim3-path rule** (`config.cpp:589-604`).
  Class B.
- **SB-09 ELF loader.** `sim/src/elf_loader.cpp:103` drops segments silently
  on a truncated header table; `e_phentsize` and read failures (`:68-71`)
  are unchecked; `:229` reads the file a second time for its size. Class B.
- **SB-10 `copy_inflight_histogram`** (`stats.h:605`) is in neither report.
  Class B. With SS-41.

### 7.2 Dead and vestigial

- **SS-01 `kUnitIterationLatency`** ✔ is an all-zero table feeding a branch
  that can never fire: `execution_unit.h:116-167`, `warp_scheduler.cpp:932-935`.
  −60.
- **SS-02 `kIssueToWritebackOffset` and `kWritebackBitmapLen`**
  (`execution_unit.h:184-215, 307-311`) have no source users; five tests
  call them and should call `compute_*`. −40.
- **SS-03 `QueuedWritebackSource`** (`execution_unit.h:437-512`) is test-only
  (11 test files). Move to a test support header. −75 from the production
  header.
- **SS-04 Eight constants no model code reads:** `cache.h:108, 119`;
  `coalescing_unit.h:103, 104, 125, 127`; `ldst_unit.h:35, 38`. Use them
  where the model hard-codes the same numbers
  (`timing_model.cpp:431`: `2 + (agen_beats + 1) + 1 + 1`; the magic 3 and 2
  in `LdStUnit::current_fifo_entries_opening`), or move them to the tests.
- **SS-05 `has_selected_entry`** always equals `issued`
  (`warp_scheduler.cpp:457, 601, 620-744`). −10.
- **SS-06 Aliases and one-field wrappers.** `DivideDrainRequest`
  (`divide_unit.h:35-37`); `post_cnt_`, only ever 0 or 1;
  `kMaxGroupIterations`; `LdStUnit::busy()` and `current_addr_gen_latency()`;
  `flush()` identical to `reset()` in the arbiter and the collector;
  `ExternalMemoryInterface::next_has_response()` (wrong prefix, 14 users,
  a lint exemption); the dual reset at `cache.cpp:1282-1286`. −40.
- **SS-07 `RunStatus::GbarReady`** ✔ (`timing_model.h:64-73`,
  `timing_model.cpp:1471-1480`) has no consumer. −25.
- **SS-08 Unused symbols.** `fill_from_writeback` (`timing_model.cpp:77`);
  `trace_metadata_written_` and the `trace_enabled_` copy
  (`timing_model.h:386-387`); `timed_out` (`perf_sim_backend.cpp:427`);
  `Backend::name()` (five declarations); `FunctionalModel::set_warp_active`;
  `ChromeTraceWriter::is_open` / `path`; `FUNCT3_CSRRC`;
  `PerfSimBackend::load_image` (`perf_sim_backend.cpp:83`); `cache_size_`
  (`cache.h:568`); `func_model_` (`panic_controller.h:82`).

Owner decisions:

- **SX-01 A/B arms with no hardware counterpart.** `L1BankMap::INTERLEAVED`,
  `L1BankPacking::DYNAMIC`, `l1_banked_line_port=false` with
  `line_port_beat_lanes=32`, `shared_mem_fixed_mapping=false`
  (`shared_memory_unit.cpp:523`), `shared_mem_dual_port=false`,
  `tensor_stage_pair_slots=1`, and the both-mappings would-cost recorder
  (`coalescing_unit.cpp:105-142`, four classifier passes per accepted
  request) with its statistics (`stats.h:337-366, 390-406`) and the ten
  environment seeds (`config.cpp:22-152`), of which only `GPU_SIM_THREADS`
  has a user in the tree. About 250 lines with their tests.
- **SX-02 `IdealLdstPath`** (`ideal_ldst_path.{h,cpp}`, 228 lines, six
  branches in `tick()`): wired into the model but no test references it.
  Delete or give it a smoke test.
- **SX-03 The scratchpad-load reservation that every load misses by design**
  (owner decision 7): `warp_scheduler.h:189-208, 711-723`;
  `warp_scheduler.cpp:134-161, 832-854, 1304-1329`;
  `timing_model.cpp:418-441`; `shared_memory_unit.cpp:351-372`;
  `smem_wb_deadline` carried through three structs. About 150 lines.
  Mirrors RX-02.
- **SX-04 Knobs pinned to one value.** `cache_line_size_bytes`
  (`config.cpp:242`), `tensor_array_dim` (`:279`, duplicating
  `TENSOR_ARRAY_DIM`), and `dramsim3_write_commit_latency_tck`, which only
  pads a queue bound (`dramsim3_memory.cpp:24-27`) and has no test.
- **SX-05 Defaults for the only target** (owner decision 9):
  `config.h:491, 511-512` and `tests/run_workload_benchmarks.sh:15, 25`.
- **SX-06 Unknown keys are accepted silently.** Command line:
  `config.cpp:918-922`, `runner/src/main.cpp:57-69`,
  `perf_sim_backend.cpp:180-213`, `rtl_backend_common.h:59-82`; a typo such
  as `--memory-backed=hbm_f2` runs the default backend. JSON:
  `config.cpp:616-773` is line-based ✔, so a one-line `{...}` file is
  skipped whole and unknown keys are ignored. Rejecting them is a contract
  change (`sim/tests/test_config.cpp:160` pins the tolerance). No JSON
  config exists in the tree and no script passes `--config`, so deleting
  the JSON path is also on the table.
- **SX-07 `--json` with `--num-sms > 1` is not JSON**
  (`perf_sim_backend.cpp:463-498`: banners plus N concatenated documents).
- **SX-08 Constructors do not validate.** Call `validate()` in the
  `TimingModel` constructor (`timing_model.cpp:151`); `check` then shows
  which tests rely on invalid configurations.
- **SX-09 Unused flags.** `--trace-text` and `--rtl-mem-delay` have no
  script users.

### 7.3 Duplication

- **SS-10 One base for the fixed-latency units.** The result and skid ranks,
  `selected_face()`, `current_has_result()` and `consume_result()` are
  repeated in `alu_unit.cpp:38-50, 442-468`, `multiply_unit.cpp:65-78,
  124-144`, `sfu_unit.cpp:49-57, 99-116` and their headers. −150. This is
  the simulator twin of RS-01.
- **SS-11 Dispatch pull and freeze sample in `ExecutionUnit`.** Nine
  `frozen_this_cycle_.drive` sites, 15 `opcoll_->current_output()` lines,
  13 `sim_cycle_ != nullptr ? …`, and 7 / 9 / 9 identical setters. −70.
- **SS-12 `make_writeback_entry(input, unit, cycle)`** for
  `alu_unit.cpp:141-154`, `multiply_unit.cpp:16-28`, `sfu_unit.cpp:15-25`,
  `divide_unit.cpp:98-105`. −30. Fixes SB-02 on the way.
- **SS-13 `IssueOutput` and `DispatchInput` are the same six fields**
  (`warp_scheduler.h:37-51`, `operand_collector.h`, the copy at
  `operand_collector.cpp:58-64`). −20.
- **SS-14 Scoreboard counters indexed by an enum** instead of three kinds
  times three methods (`scoreboard.h`). −25.
- **SS-15 Hoist the response and acknowledgement queues into
  `ExternalMemoryInterface`.** The pointers and nine accessors are identical
  in five backends: `memory_interface.h:242-300`,
  `dramsim3_memory.h:77-143`, `hbm_f2.h:578-610`, `mem_port_link.cpp:53-170`,
  the splitter. −130.
- **SS-16 Scheduler verdict plumbing.** 17 sites of
  `v.outcome = …; verdicts[w] = v; continue;` and three cloned FIFO gates
  (`warp_scheduler.cpp:1276-1303, 1376-1389, 1428-1441`). A
  `judge_candidate()` returning the verdict and one
  `fifo_over(size, in_flight, margin, depth)`. −60.
- **SS-17 Seven issue-consumed arms** (`warp_scheduler.cpp:620-743`) as one
  `consume_at_issue()` with a per-type effect. −110, mostly comments.
- **SS-18 Lane decode.** Word, bank, row and phase are computed three times
  (`shared_memory_unit.cpp:50-77, 118-147, 187-208`); the L1 bank of an
  address twice (`coalescing_unit.cpp:55-57, 76-78`); four cache trace
  structs share five fields (`cache.h:252-293`). −50.
- **SS-19 Enum name tables.** `ExecUnit` names exist four times
  (`timing_model.cpp:31`, `issue_boundary_trace.cpp:14`,
  `runner/src/backends/rtl_backend.cpp:88` with magic indices,
  `sim/src/stats.cpp:12`), and seven `default:` arms defeat `-Wswitch`. One
  X-macro list in `types.h`.
- **SS-20 Runner flag parsing.** 19 `substr(0, N) == "--flag="` parses with
  magic lengths become one `flag_value()` helper; `--data`, `--dump-mem`,
  `--max-cycles` and `--lookup-table` are parsed twice
  (`perf_sim_backend.cpp:180-282`, `rtl_backend_common.h:56-171`).

### 7.4 Long functions

All class S and order-preserving: cut at the comment banners that already
name the steps, and pass the state named.

- **SS-21 `WarpScheduler::select_rank()`** (630 lines,
  `warp_scheduler.cpp:409`): `release_barrier()`, `scan()` returning
  `Pick{warp, entry, shld}`, `count_idle()`, `consume_at_issue()` (SS-17),
  `book_issue(pick)` returning `PickEffects`, with per-unit `book_ldst`,
  `book_divide`, `book_tensor`, `book_copy`, `book_fixed`.
- **SS-22 `WarpScheduler::elig_rank()`** (394 lines, `:1088`): a per-warp
  `judge_candidate()` (SS-16) plus `judge_ldst / divide / tensor / copy /
  fixed`, passing `own` and `picked`.
- **SS-23 `ALUUnit::evaluate()`** (348 lines): `advance_pipe()`,
  `advance_walks(frozen, WalkState&)`, `resolve_branch()`, `resolve_join()`,
  `present_redirect_slot()`. `WalkState` is the five local arrays at
  `alu_unit.cpp:95-99`; a `drive_redirect(w, pc)` helper replaces three
  copies.
- **SS-24 `CopyEngine::evaluate()`** (317 lines): `drain_response()`,
  `step_write_grant()`, `step_formatter()` returning `row_popped`,
  `walk_rows()`, `stage_row_ready()`, `stage_util_flags()`.
- **SS-25 `SharedMemoryUnit::evaluate()`** (286): `finish_service()`,
  `pop_blocked(front)`, `start_service(front)`, `count_pop(...)`.
- **SS-26 `TensorUnit::evaluate()`** (280): `step_smem_grant(now)`,
  `decide_fill(now)` returning an optional fill, `schedule_next(now, fill)`,
  `detect_completion(now)`, and four `capture_*` helpers for about 70
  interleaved boundary-trace lines.
- **SS-27 `CoalescingUnit::evaluate()`** (258): the six banner passes over a
  `CycleView{state_at_start, warp_at_start, freeing, sen}`.
- **SS-28 `FunctionalModel::execute()`** (810 lines,
  `sim/src/functional/functional_model.cpp:230`): pre-checks, a warp-uniform
  executor (the tile matmul at `:500-568`, the copy at `:666-784` and five
  more sit under `if (lane == 0)` inside the lane loop), a per-lane
  executor, and control resolution. Removable on the way: four copies of
  the effective-row expression (`:557, 593, 608, 621`), the six type
  exclusions at `:907-910` (the decoder already clears `has_rd`), and the
  zeroing at `:410-417` (`TraceEvent` arrays are value-initialised).

### 7.5 Top-level tick, constructor, trace

- **SS-30 A declared sweep.** `TimingModel::tick()` (650 lines,
  `timing_model.cpp:727-1376`) lists the seed, evaluate and commit order by
  hand, and the panic branch lists it again in a different order. An
  `enum class Stage` and six `constexpr` arrays (seed, evaluate, commit, for
  the normal and panic sweeps) that `tick()` loops over, with one line of
  rationale per entry. Class S if transcribed verbatim. Large; removes about
  300 comment lines and the hand-copied panic sweep. Check: `check`,
  zero-delta benchmark comparison, byte-identical issue-boundary trace.
- **P-12 The lint reads the real order.** `tools/pipeline_order.py:37-77`
  holds a dataflow order that is not the reverse of the tick order, so a
  fetch read of `decode->next_*` passes as "backward" although fetch
  evaluates first. Parse the SS-30 arrays and check producer-before-consumer
  on real positions. Class P.
- **SX-10 Panic and normal sweeps differ in order** (the memory interface
  and write-buffer drain run after the units instead of after the cache,
  `:845-847`; the scratchpad unit after load/store, `:834`; fewer seeds,
  SB-05). Unifying them is a behaviour decision.
- **SS-31 Constructor wiring.** `timing_model.cpp:151-563`: 70 setter calls
  (9 `set_writeback_arbiter`, 9 `set_sim_cycle`, 7 `set_operand_collector`)
  over 65 nullable back-pointers. A `UnitContext` constructor argument
  removes about 30 calls and one checked `wire(Peers)` per unit covers the
  cyclic peers. `tools/diagram_extract_ast.py` parses this constructor, so
  its pass B and the snapshot test change with it. Class S. Medium to large.
  With SS-56.
- **SS-32 Boundary-trace configuration copies.** `timing_model.cpp:464-542`
  copies 22 `SimConfig` fields into four structs; pass `const SimConfig&`.
  −45.
- **SS-33 Per-tick heap allocation** at `timing_model.cpp:1456`, on every
  default single-SM tick; use member scratch. Three lines.
- **SS-34 Snapshot.** `timing_model.cpp:1576-1819`: four identical
  `result_entry` blocks (`:1782-1805`), the stall-reason mapping twice
  (`:1693-1703, 1726-1735`), a 12-positional-argument `set_warp`. −70.
  Check: `test_cycle_snapshot` and a byte-identical `--trace-file`.
- **SS-35 Emission.** `timing_model.cpp:1857-2193`: nine identical
  empty-slice else-branches, twelve `write_counter` calls, track ids listed
  three times (`:590-601, 1868-2066, 2246-2250`). A track table and
  `clear_track`. −90.
- **SS-36 Break the `TimingModel` ↔ `MultiSmMachine` include cycle**
  (`timing_model.cpp:2-3, 1494-1514`) by moving `run_in_soc` to a free
  function.
- **SS-37 Header fan-out.** `timing_model.h` includes 35 project headers and
  75 translation units include it; forward-declare the `unique_ptr`
  members. Build-time only.

### 7.6 Table-driven code

- **SS-40 One configuration field table.** `sim/src/config.cpp:616-932` and
  `config.h`: a descriptor array (key, pointer-to-member, range, flags,
  environment name) drives JSON, the command line, environment seeding,
  simple validation and a generated reference. What does not fit the table:
  `kernel_args[i]`, the latency list, the derived
  `dramsim3_request_fifo_depth` default, the `hbm_f2` clock rule, and about
  40 cross-field rules. It also fixes drift already present:
  `cache_line_size_bytes` is settable from JSON only, and
  `shared_mem_fixed_mapping` has no key at all. Class S where behaviour is
  kept, X where unknown-key handling changes (SX-06). `config.cpp` from 934
  lines to about 470, plus −200 for the ten near-identical environment-seed
  functions (`config.cpp:17-157`, `config.h:25-97`).
- **SS-41 One statistics table.** `sim/src/stats.cpp:397-720`: 115 of the
  132 JSON emits are plain scalars. A pointer-to-member array for the
  scalars and a generic array emitter; composite text lines stay by hand.
  Class S if key order is kept. JSON from 324 lines to about 90, text from
  356 to about 230. Check: byte-identical reports over the benchmark sweep.
- **SX-11 `Stats::merge`.** `tests/common/launch_sequencer.h:147-155` sums 7
  of 119 counters when folding peer SMs. An aggregation column (sum, max,
  first) in the SS-41 table gives a real merge; multi-SM reported numbers
  change.
- **SS-42 Decoder table.** `Decoder::decode()` is 530 lines of nested
  switch (`sim/src/decoder.cpp:6-535`). About 67 mask / match rows and a
  70-line driver; the same table can emit the RTL decode package and the
  Python tables (G-01). From 537 lines to about 170. Check: old against new
  over all 2³² words, or `test_decoder` plus 10⁸ random words.
- **SS-43 Decode once.** `decode()` runs three times per instruction
  (`branch_predictor.cpp:8`, `decode_stage.cpp:85`,
  `functional_model.cpp:258`) ✔. Decode at image load in
  `InstructionMemory`. Class S.

### 7.7 The Reg / Wire discipline

- **SS-50 Statistics in `evaluate()`.** The only unit that both does it and
  re-evaluates under a freeze is the ALU (`alu_unit.cpp:202-243, 301-327`),
  which needs an ad-hoc `repeat_evaluation` guard. Stage a
  `Wire<ResolveCounts>` and apply it in `commit()` above the freeze gate.
  The arbiter (`writeback_arbiter.cpp:177, 200, 205, 257`), scratchpad unit,
  coalescer and `hbm_f2` never re-evaluate: amend the standard with a
  class-level `// stats-in-evaluate: never frozen` tag the lint checks.
- **SS-51 An ungated register group.** `alu_unit.h:247-251` (five allow
  annotations), `tensor_unit.cpp:909`, `divide_unit.cpp:198-201`,
  `warp_scheduler.cpp:1488-1489` all hand-commit ahead of the freeze. Add
  `register_ungated_state()` / `commit_ungated()` to `RegisteredStage`.
- **SS-52 Cache hand-seeding.** `cache.cpp:1052-1131` seeds about twenty
  registers by hand; `seed_all()` plus `PulseReg` for the four trace events
  does the same. −60. Check: the cache tests and the trace snapshot.
- **SS-53 ALU rank copies.** `alu_unit.cpp:58-64` copies about 0.8 KB of
  rank payload every tick; gate on `valid` and make `seed_next()` call
  `seed_all()`. Performance only.
- **SS-54 `Wire` checks under the verify build.** `reg.h:457-477`: stamp
  drive and reset with a tick id; assert on a double drive with a different
  value and on a stale read. Units that reset at the end of commit skip the
  reset on frozen commits (`multiply_unit.cpp:98-119`, `sfu_unit.cpp:75-94`,
  `divide_unit.cpp:209-223`, `tensor_unit.cpp:908-917`); unify on a
  top-of-evaluate reset. Needs P-07.
- **SS-55 Cheap debug assertions.** `RegFifo` over-pop clamp and empty
  `current_front()` (`reg.h:387, 424-426`); `InstructionBuffer::stage_push`
  drops silently when full; `uint8_t` scoreboard increments can wrap;
  `__builtin_ctz(0)` at `coalescing_unit.cpp:30`. Needs P-07.
- **SS-56 Null back-pointers that change behaviour.** 97 `_ != nullptr`
  sites in the unit sources; the ALU's dedup "fires always" when the arbiter
  is null (`alu_unit.cpp:175-177`), so unit tests exercise a different
  machine. Constructor references, or fixture stubs for the arbiter and
  collector. Large. With SS-31.
- **SS-57 `hbm_f2` annotations.** 29 of the 68 `timing-naming-allow`
  annotations are in `hbm_f2.h`, whose event-timestamped classes hold no
  `Reg` or `Wire`. A class-level lint exemption leaves about three. Class P.
- **SS-58 Enumerations as strings.** 36 comparisons in the core;
  `timing_model.cpp:271-273` maps any string other than "phased" to DYNAMIC
  on an unvalidated configuration. Typed enums behind accessors. Small in
  accessor form; medium to retype (76 test sites).
- **SS-59 An owned-write checker.** SMs execute functionally on worker
  threads over one `FlatMemory` (`multi_sm_machine.cpp:90-94`,
  `sim/include/gpu_sim/functional/memory.h:50-63`) with nothing checking the
  per-epoch ownership rule, so a kernel that breaks it is a C++ data race
  whose result depends on the thread count. A per-line last-writer and
  epoch shadow, bumped at `release_gbarrier`, turns it into a named fault,
  as the two other hardware-undefined rules already are. Medium.

### 7.8 Hygiene, mechanical

- No `[[nodiscard]]` anywhere; about 15 boolean "attempt" functions want it
  (`try_write`, `process_load`, `queue_write_through`, `submit_*`).
- 16 elaborated `class X*` parameters; seven missing direct includes
  (`<optional>` in `divide_unit.h`, `sfu_unit.h`, `shared_memory_unit.h`;
  `<vector>` in `multiply_unit.h`; `<array>` in `cache.h`,
  `shared_memory_unit.h`; `<utility>` in `mem_port_splitter.h`,
  `panic_controller.h`).
- 49 `kCamel` against 21 `UPPER_SNAKE` constants; 84 `size_t` against 17
  `std::size_t`; three structs with uninitialised `warp_id` / `pc`
  (`IssueOutput`, `DispatchInput`, `BufferEntry`). Pick one and fix the
  standard to match (D-05).
- Seven bare `busy()` and about 48 unprefixed public const accessors
  (`is_idle`, `active_warp`, `pending_entry`, …) against the
  accessor-naming rule.
- `std::shared_ptr<HbmFabric>` at 19 sites against the standard's ban;
  three `dynamic_cast<DRAMSim3Memory*>`.
- 98 namespace-scope `static constexpr` in `isa.h` and `types.h` become
  `inline constexpr`; `NUM_REAL_EXEC_UNITS` derived from the enum; 22
  `0xFFF` literals get a name; magic `32` in `perf_sim_backend.cpp:41, 56`
  and `stats.cpp:234, 240, 500`.
- The boundary-trace writers warn and continue when a file cannot be opened
  (four files) while `ChromeTraceWriter` throws; the panic branch skips the
  `--trace` text line (`timing_model.cpp:903` against `:1359`). Pick one
  behaviour for each (class X).

---

## 8. One source of truth for shared constants

Opcodes, register maps, latency offsets and geometry are typed by hand in
the spec, the simulator, the RTL packages, the kernel header and two Python
tools. The comment drift in § 5.3 and § 5.5 is what that produces.

- **G-01 `resources/isa.yaml`** generating `sim/include/gpu_sim/isa_gen.h`,
  `rtl/core/isa_pkg.sv`, a kernel header and a Python module, with a ctest
  that regenerates and diffs. First movers: opcodes (`isa.h:9-25`,
  `rtl/core/decode_unit.sv:430-444`, `kernel_cc/include/gpu.h:250-335`,
  `tools/divergence_pass.py:185-186`), funct3 values (`isa.h:33-124`), panic
  causes (`isa.h:239-258`), user CSRs (`isa.h:326-330`,
  `rtl/core/dispatch_pkg.sv:172-176`). Class P, then S. Check:
  `rtl_tb_decode_equiv_*` and `check`. Feeds RS-17 and SS-42.
- **G-02 The host register map** from the same generator:
  `rtl/core/soc_csr.sv:723-780`, the harness copy at
  `rtl/harness/cl_core/cl_core_harness_impl.h:28-33`, spec § 6.1.1. Class S.
- **G-03 A root `gpu_pkg`** for geometry, which three packages already
  promise in comments (`tensor_pkg.sv:161`, `smem_pkg.sv:178`,
  `lsu_pkg.sv:76`). The warp count sits in five packages; hand-computed
  logs at `lsu_pkg.sv:79`, `tensor_pkg.sv:163, 165`, `smem_pkg.sv:136, 179`,
  `issue_pkg.sv:77`, `dispatch_pkg.sv:65, 235`, although `$clog2` already
  works in a package (`lsu_pkg.sv:53`). Retires most of
  `sm_top.sv:527-557` and enables RS-09, RS-32, RS-40. Class S. One
  implementer, before the unit owners start.
- **G-04 Check the simulator against the RTL packages.** Until the constants
  are generated, a ctest that parses the RTL `localparam`s and compares
  them with the simulator's values catches the next drift. The pairs:

  | Quantity | Simulator | RTL |
  |---|---|---|
  | Writeback offsets 8 / 15 / 28 / 279 | `execution_unit.h:228, 235, 243, 256` | `issue_pkg.sv:124, 127, 129, 131` |
  | Bitmap length 280 | `execution_unit.h:287-311` | `issue_pkg.sv:103` |
  | Scratchpad-load writeback / pop offset 14 / 9 | `timing_model.cpp:431-440` | `issue_pkg.sv:148, 160` |
  | Spacing: multiply 8, SFU 24, load/store 4 | `execution_unit.h:94, 112`; `ldst_unit.h` | `issue_pkg.sv:171, 172, 174` |
  | Divide travel window 5 | `warp_scheduler.h:334` | `issue_pkg.sv:196` |
  | Outstanding counter width 8 | `scoreboard.h` | `issue_pkg.sv:90` |
  | Issue outcome encoding | `warp_scheduler.h:53-90` | `issue_pkg.sv:374` |
  | Divide lanes 4, iterations 32, worst compute | `execution_unit.h:62, 58, 70` | `dispatch_pkg.sv:231, 233, 234` |
  | SFU lanes 2, pipe depth 8, occupancy | `execution_unit.h:75, 112`; `sfu_descriptor.h:42` | `dispatch_pkg.sv:301, 303, 304` |
  | Warps 8, lanes 32, registers | `types.h:14, 18, 19` | `issue_pkg.sv:76, 79`; `dispatch_pkg.sv:62, 64` |
  | Array 16, MAC pipe 3, input stage 1, read-modify-write 3 | `config.h:327, 342, 356, 389`; `tensor_unit.h:149-151` | `tensor_pkg.sv:14, 109, 110, 64` |
  | Tile completion (S + 55) | `tensor_unit.cpp:214-220` | `tensor_pkg.sv:111, 113` |
  | Move latency | `tensor_unit.cpp:63` (2, a different anchor) | `tensor_pkg.sv:115` (1) |
  | Read-out lead 3, pair slots 2, FIFO 128 | `config.h:370, 417, 408` | `tensor_pkg.sv:116, 184, 207` |
  | Scratchpad banks 16, size 8,192, FIFO 4 | `config.h:461, 450, 453` | `smem_pkg.sv:137, 135, 183` |
  | Line 128 B, miss buffers 4, copy in flight 16, write queue 4, line beats 4 | `config.h:251, 252, 435, 253, 526` | `lsu_pkg.sv:25, 50, 51, 67, 92` |
  | Link stages 2 | `config.h:177` | `soc_top.sv` `LINK_STAGES` |

  Not paired with a named RTL constant because the hardware is structural
  there: the twelve `L1_*` delays (`cache.h:83-142`), the `LSU_*` values,
  `kFormatterPrimeCycles`, `kTmemrdExecuteLookahead`, the `hbm_f2` periods
  and crossing latency (`hbm_f2.h:230-233`).

---

## 9. Build, file lists, lints, formatting

- **B-01 Restructure `rtl/CMakeLists.txt`.** 3,492 lines: 1,181 of comment,
  1,098 inside 64 identical `foreach(xmode IN ITEMS 0 unique)` bodies ✔, 264
  in 161 `add_rtl_unit` calls, of which the 122 default calls have name,
  top and file-list basename all equal. Helpers: `rtl_units(<names>)`, a
  one-line `rtl_unit_variant(name suffix flags)` (39 uses),
  `add_rtl_tb(NAME SRC FLIST SVA INCLUDES LIBS VARIANTS)`,
  `add_rtl_mutation_gate(UNIT ARMS "MUT|scenario")` (seven gates, 67 arms),
  split into `rtl/cmake/<cluster>.cmake`. To about 1,100 to 1,250 lines.
  Class S. Check: `ctest -N | sort` identical before and after, and
  `build/rtl/CTestTestfile.cmake` identical after stripping the backtrace
  fields.
- **B-02 One file-list reader.** Six copies: `rtl/CMakeLists.txt:17`,
  `rtl/tb/replay/CMakeLists.txt:43`, `rtl/tb/lockstep/CMakeLists.txt:43`,
  `rtl/harness/{sm_top:26, soc_top:25, cl_core:26}/CMakeLists.txt`. −60.
- **B-03 Shelved probe gates behind an option** (owner decision 5). 41
  registrations (`rtl/CMakeLists.txt:161-212` and the per-unit "fit-probe
  top" blocks) produce 81 of the 288 lint-rung tests; only
  `synth_probe_alu_unit` and `sm_top_synth.sv` are read by the Vivado flow.
  Move the rest to `rtl/synth/probes/CMakeLists.txt` under
  `GPU_RTL_SHELVED_GATES`. −130 lines and −79 tests when off. Check: the
  test-name diff is exactly the probe set.
- **B-04 The shared mutant script** `rtl/tb/tensor_cmd_fe/expect_tb_failure.sh`
  is used by all seven gates; move it to `rtl/tb/common/`.
- **B-05 CTest labels.** Only `real_long` exists. The helpers set
  `rtl_l0 / l1 / mut / l2 / l3`, `lint`, `sim_unit`, `shelved`. Names
  unchanged.
- **B-06 Halve the Verilated testbench builds** (owner decision). Rule 5 of
  `rtl/CLAUDE.md` builds every testbench twice (the 64 loops). One
  `--x-assign unique --x-initial unique` build run with
  `+verilator+rand+reset+0` and `+2` may be equivalent; that is unverified
  on the installed Verilator. Check: both test names still registered and a
  seeded X bug still trips.
- **B-07 Stale header.** `rtl/CMakeLists.txt:1-4` says the fit rung runs on
  "the remote Quartus worker".
- **B-08 Move `rtl/synth_probe_*.f`** (40 files, 448 lines) to
  `rtl/synth/probes/flists/` and the two live tops to `rtl/synth/vivado/`
  (owner decision 5). The Quartus submit scripts' paths change with it.
- **B-09 Generate or check the file lists.** 122 lists hold 896 hand-typed
  entries for 129 distinct files; 52 file pairs appear in both orders across
  lists; 23 of the 40 probe lists are exactly `<unit>.f` plus one top.
  `tools/gen_rtl_filelists.py --check` computes the closure from
  instantiations and imports in a canonical order and runs as a ctest; the
  lists stay checked in. (Nesting with `-f` would cut the entries to about
  343 but needs nine readers changed.) Class P.
- **P-10 Reference checker** (from § 5.3): simulator symbols named in RTL
  comments exist, cited spec sections exist, numbers beside `WB_OFF_*`
  match the package. Class P.
- **P-11 The style lint the RTL standard calls "planned".**
  `/opt/oss-cad-suite/bin/slang-tidy` 11.0 is already installed ✔. A trial
  was clean on `fifo_reg`, `wb_arbiter` and `alu_unit` with 11 checks; on
  `sm_top.f` it reports 18 errors, eleven of them the use-before-declaration
  sites in RS-24 and seven `initial` plus `always_ff` in the prim RAMs
  (waive). Fix the eleven and register `rtl_slang_<unit>`. A small
  `tools/lint_rtl_style.py` covers only what slang does not: the `_q`
  suffix, the `// no-reset:` tag, no macros. Then drop the "(planned)" tags
  in the standard.
- **P-13 clang-format** as one mechanical commit after the comment pass:
  4 spaces, K&R, 100 columns, `AllowShortFunctionsOnASingleLine: Inline`,
  `ReflowComments: false`, `SortIncludes: false`. The tree is already
  regular (40 lines over 100 columns in `sim/src`, no tabs); measure the
  first diff with `--dry-run`. Proof: token identity, as P-03.
- **P-14 clang-tidy**, starting with `bugprone-*`, `performance-*`,
  `readability-redundant-*`, `misc-unused-*`, `readability-function-size`,
  on the compile database the build already exports.
- **P-15 Tools in the container.** It has `clang-18` but no `clang-tidy`,
  `clang-format`, `ccache` or `gcovr`; there is no SystemVerilog formatter
  (the tree has no tabs or trailing whitespace and 14 lines over 100
  columns, so P-11 is enough).

---

## 10. Reference documents

These mirror the code, so they inherit its comment problem and would absorb
it if the comment pass moved text into them.

- **D-01 `resources/rtl_arch.md`** (917 KB, 6,140 lines): per-file entries
  for the core are 509 KB (`warp_scheduler.sv` has a 414-line header and a
  46.8 KB entry here), the testbench section 140 KB (one entry is 99.7 KB),
  the shelved Quartus flow 92 KB, formal and SoC 60 KB, prim and common
  38 KB, harness 32 KB. It says of itself that "the module header is the
  authority and is not restated here" (`:21-24`) and then restates the
  headers; it carries probe ids 324 times and shelved-part resource counts
  391 times. Replace with a generated index (file, first header sentence,
  spec section, sim mirror, file list, ctest names, Vivado probe; about
  30 KB) plus the design notes of owner decision 1, and drop the Quartus
  section, which `rtl/synth/probes/README.md` (280 KB) already holds. About
  −850 KB. Class D. Also remove "fit status" from this document's
  registered contents (`.claude/CLAUDE.md:210`), which gives fit figures a
  second home.
- **D-02 `resources/perf_sim_arch.md`:** `:49-63` retypes every `isa.h`
  constant with its value, `:1480` is one 48.5 KB bullet of benchmark
  names, `:1332-1435` lists the test files. Generate those three and keep
  purpose and relationships. Target about 120 KB. Class D. With G-01.
- **D-03 `UNTESTED.md`** (385 KB): 83 entries, median 3.3 KB, one of
  49.7 KB; headings have a median of 130 characters and one of 542; 74 of
  83 say "Commit: (this change)". Two tables, "Untested" (id, unit, one-line
  gap, commit, priority) and "Fit pending" (unit, probe, commit), with the
  detail in the commit message. Under 30 KB. Class D. With F-02.
- **D-04 `tools/signal_diagram.{png,svg,drawio,dot,mmd}`:** five tracked
  renders of one diagram (the PNG is 433 KB). Keep one. Owner decision.
- **D-05 Stale standard text.** `resources/cpp_coding_standard.md:17, 273,
  285-296, 553`; `resources/rtl_coding_standard.md:120, 148, 218, 310-313,
  329-333, 377, 452, 483-490` (owner decision 4).

---

## 11. Fit bookkeeping

Not test collateral: these make an existing result attributable.

- **F-01 Record the commit.** `rtl/synth/vivado/submit_common.sh:106-121`
  (`vv_stage`) writes a `provenance.txt` (commit, dirty flag, sha256 of the
  staged sources, constraint file, UTC), added to the tar set at
  `common/harvest_remote.sh:41`. About 15 lines. Today results are
  git-ignored and carry no commit.
- **F-02 A tracked index.** `common/parse_vivado.py:144` prints its summary
  to stdout only. Write `results/<job>/summary.json` and upsert a row in a
  tracked `rtl/synth/vivado/results_index.tsv`; refuse to update the index
  from a dirty tree without an override. About 40 lines.
- **F-03 Trim `expected.json`.** Twelve files, 83 KB, four to six machine
  checks each. `parse_vivado.py:119-123` compares each prose `expect` string
  to a number, so every harvest prints one warning carrying that prose per
  key. Reduce to `{checks, note}` with the note at most 200 characters.
  −75 KB.
- **F-04 Assert the gate period** (owner decision 11). No `expected.json`
  checks `clock_period_ns`; `submit_sm_top.sh`, `submit_alu_unit.sh` and
  `submit_mem_port_splitter.sh` still default to 6.667 ns; the three
  top-level probes assert no slack ✔ (the local `cl_core` result is
  −0.683 ns at 4.000 ns and passes). Add `clock_period_ns` equality, a
  slack floor or a recorded waiver, and a LUT ceiling; default to the F2
  constraint file.
- **F-05 One `submit.sh <probe>` and a `probes.tsv`.** The twelve
  `submit_*.sh` scripts hold about 160 code lines that differ in six fields
  and 481 comment lines. −500. Check: a `bash -x` dry run shows identical
  ssh and rsync commands.

---

## 12. Leads to check before relying on the code

The comment pass of 2026-11-17 raised a further 111 open points, file by
file, in `project-plans/sim-rtl-comment-pass-findings.md`.

Found in passing. None is confirmed by a test, and none is clean-up; each
wants a directed check or a second reader before anyone builds on the
behaviour.

- **L-01 Panic inhibit without a flush.** `warp_scheduler.sv:312-327` states
  the contract: a controller that asserts the inhibit without a same-cycle
  `fl_flush` lets the held instruction present once more. The control plane
  holds `panic_issue_inhibit` through its quiesce and panicked states and
  ties `fl_flush` to 0 (`soc_csr.sv:674-679`) ✔. Under the inhibit
  `is_valid_q` holds (`run = adv && !panic_issue_inhibit`,
  `warp_scheduler.sv:1083, 3732-3737`) ✔ and `opcol` reloads its dispatch
  valid from it on every unfrozen cycle (`opcol.sv:109-118`) ✔. So a bundle
  standing on the issue face when the inhibit lands appears to re-dispatch
  every cycle of the halt, outside the scheduler's occupancy accounting. If
  it is a global load or store, the quiesce state's wait for
  `mem_transport_idle` (`soc_csr.sv:513`) may never end. A reset from the
  panicked state is tested and passes (`rtl/tb/cl_core/tb_cl_core.cpp:1058`);
  the case to try is an abort or panic that lands with a load or store on
  the issue face. Owner decision 6 removes it either way.
- **L-02 Host and SM handover on the shared HBM port.** The header's
  argument in `hbm_port_mux.sv:16-24` does not match the registered idle in
  `avl_axi3_bridge.sv:586-592`. By one reader's edge count the design is
  still safe (the FIFO head goes valid five AXI edges after the push,
  against one SM cycle plus two AXI edges for the crossed idle), but only
  while the SM clock period is under about four AXI periods, a bound stated
  nowhere and one a slower SM clock would break. RX-05 deletes the mux.
- **L-03 Clock-domain crossing constraints.** The only constraint is
  `set_clock_groups -asynchronous`
  (`rtl/synth/vivado/common/clocks_f2.xdc:37` and the shell constraint
  files) ✔: no `set_max_delay -datapath_only` or `set_bus_skew` on the Gray
  pointers of some 120 asynchronous FIFOs, and no `report_cdc` step. Skew
  between pointer bits above one source period breaks the Gray assumption,
  and it fails only on hardware.
- **L-04 The simulator's panic sweep** (SB-05).
- **L-05 Owned-write is a software convention on both sides.** Nothing in
  the RTL enforces or detects a violation (the slice map resets every SM
  onto the same 4 GB, `soc_csr.sv:804-809`), and the simulator turns one
  into a data race (SS-59).
- **L-06 The HBM IP must honour write strobes without a read-modify-write.**
  Every written-around store miss depends on it; the code calls it "a
  board-level litmus at bring-up" (`avl_axi3_bridge.sv:46-50`), and the IP
  configuration is not in the repository.

---

## 13. Staffing and order

**Wave 0, serial, two or three implementers.** The § 3 decisions, then § 4
in order: P-01 and P-02 (rules), P-03 and P-04 (the comment proof), P-05
(lints, in report mode), P-06 (equivalence), P-07 (build), G-03 (the root
package, because every RTL unit owner depends on it).

**Wave 1, wide, comment-only.** Every implementer owns a disjoint set of
files, so this runs fully in parallel.

| Owner | Files | Items |
|---|---|---|
| One per file | The 27 files in the § 5.2 table | RC-01 to RC-04 for that file |
| Six to eight groups | The other 62 RTL files, by cluster (front end, issue, execute, load/store, L1, scratchpad and copy, tensor, SoC) | RC-01, RC-04, RC-06, RC-07 |
| One | `rtl/prim` | RC-05, after owner decision 5 |
| One per file | The 13 named rows of § 5.4 | SC-01 (the per-file pass), § 5.5 |
| Four groups | The other simulator files | SC-01 to SC-03, § 5.5 |

When a wave-1 implementer finishes, the P-05 ratchet is tightened for those
files, and the failing tier of the history lint is switched on once its
count reaches zero.

**Wave 2, source-only, one owner per cluster, items in the order given.**

| Owner | Items |
|---|---|
| Packages | RS-11 (or RS-10), RS-21, RS-22, RS-18 |
| Scheduler | RS-24, RS-04, RS-07, RS-08, RS-09; RS-26 only if wanted |
| Writeback face and stall map | RS-02, RS-03, RS-12, then RS-01 once area M4 is decided |
| ALU, multiply, divide | RS-13, RS-20, RS-15 |
| SFU | RS-05, RS-14, RS-25 |
| Front end | RS-16, RS-17, RS-19, RS-23 |
| Load/store and L1 | RS-30, RS-31, RS-32, RS-33, RS-34 |
| Tensor | RS-35 |
| SoC and shell | RS-45, RS-36, RS-37, RS-38, RS-39, RS-40 |
| `rtl/common` | RS-41, RS-42, RS-43, RS-44 |
| Simulator scheduler | SS-01, SS-02, SS-05, SS-16, SS-17, SS-21, SS-22 |
| Simulator execution units | SB-02 with SS-12, SS-10, SS-11, SS-13, SS-23, SS-50, SS-51, SS-53 |
| Simulator memory and tensor | SB-01, SB-04, SS-15, SS-18, SS-24 to SS-27, SS-52 |
| Simulator top level | SB-03, SS-30, P-12, SS-31 to SS-37 |
| Simulator infrastructure | SB-06 to SB-10, SS-40, SS-41, SS-42, SS-43, SS-19, SS-20, SS-28 |
| Build | B-01, B-02, B-04, B-05, B-07, B-09, P-08, P-10, P-11 |
| Documents and fit scripts | D-01 to D-03, F-01 to F-03, F-05 |

**Wave 3, fits.** The class-R items (§ 6.6, § 6.7) are batched into Vivado
fits alongside the area list's fit allocation: RR-03 with the scheduler
items, RR-04 with area S1, S2 and M4, RR-08 with area M1 and M2, RR-01 with
area L1, RR-11 to RR-16 on one `soc_top` / `cl_core` fit.

**Where this list meets the area list.** Land one or the other on a piece of
logic, never both at once:

| Here | Area list |
|---|---|
| RS-01, RS-12, RR-04 | S1, S2, M4, S10 |
| RS-13 | S5, S6 |
| RS-14, RS-15 | M7 |
| RS-07 | M5 |
| RS-44 | S3, S14 |
| RR-01 | L1 |
| RR-08 | M1, M2 |
| The comment at `l1_data_array.sv:574-580` | L3 (they disagree; resolve one) |
| RR-11 | § 6 of that list ("not reviewed") |

Class-X items wait for their decision and are not assigned.

---

## 14. Not in this list

- Verification build-out: new testbenches, assertions, coverage, random
  stimulus, formal, and the pending re-fits. § 12 only records hazards
  noticed on the way.
- The fixed-point reference's fidelity to float GPT-2, kernels, and the
  assembly passes.
- Project-level housekeeping the earlier review raised that is not simulator
  or RTL work: the unpushed commits, the missing licence, continuous
  integration, the fresh-clone prerequisites, and the state of
  `resources/project_status.md`.
