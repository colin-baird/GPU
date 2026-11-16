---
name: doc-alignment-audit
description: Audit the project's documentation against the current codebase and report drift. Two modes — a comprehensive sweep of all registered docs, or a targeted scan scoped to the code that changed since a given git ref (the after-an-update mode). Dispatches read-only doc-auditor subagents, one per doc section, and synthesizes severity-tagged findings into audit_findings/. Invoke when the user asks to audit, validate, or check documentation alignment / doc drift, or to re-check docs after code changes.
---

# Documentation Alignment Audit

This skill orchestrates a fan-out of read-only `doc-auditor` subagents (`.claude/agents/doc-auditor.md`) that compare the project's docs against the current code and report misalignments. The orchestrator (you, the main conversation) determines scope, dispatches auditors, and synthesizes their reports — auditors never write files.

The methodology mirrors a sweep that has been run by hand: partition the docs into sections, give each section to one auditor along with the code it describes, collect severity-tagged findings, dedupe, and write a findings set.

## Two modes

### Comprehensive (full sweep)
Audit every registered doc. Use when the user asks for a full/complete audit, or on a periodic cadence. This is the higher-cost, higher-coverage mode.

**This is the default when the skill is invoked with no arguments.** A bare invocation means "audit everything" — run the comprehensive sweep, never a targeted scan. Also triggered by an explicit `--all` / "full" / "everything". When in doubt about scope and no ref was given, this is the intended mode.

### Targeted (after a code update)
Audit only the doc sections whose code changed since a git ref. Use after merging/pulling work, before a release, or to keep a feature branch's docs honest. Much cheaper — but used *only* when an explicit git ref is supplied; it is never the no-argument default.

Triggered by: a git ref argument — e.g. `HEAD~5`, `main`, a tag, `origin/main..`, or "since I started this branch".

## The deterministic surface (keep it thin)

Only two things are computed mechanically; everything else is judgment. Do **not** build or rely on a maintained "doc → code glob" mapping table — that rots silently and produces false coverage. The mapping from changed code to affected docs is a judgment call you make by reading the diff and the docs' own structure.

**1. What changed** (targeted mode only):
```bash
git diff --name-only <ref>...HEAD        # changed files since ref (use ... so it's vs. the merge-base)
git diff --stat <ref>...HEAD             # with line counts, to gauge magnitude
```
For uncommitted work, add a plain `git status --short` and include modified-but-unstaged files.

**2. Which docs name the changed files** — a *hint*, not the authority:
```bash
# for each changed file, find docs that mention it by basename or path
for f in $(git diff --name-only <ref>...HEAD); do
  grep -rl --include='*.md' -e "$(basename "$f")" -e "$f" resources/ README.md AGENTS.md 2>/dev/null
done | sort -u
```
Treat the result as "docs that definitely touch this." Then **expand by judgment**: a doc can describe code without naming the file (the whole point of the `gpu_architectural_spec.md` — it describes behavior, not files). Consult the **Document registry** and **Trigger table** in `CLAUDE.md` to reason about which docs own which kind of change.

## Procedure

### 1. Resolve scope

- **Targeted:** run the git commands above. Produce a list of `(doc, section, code files)` audit units covering every doc plausibly affected by the change. When uncertain whether a doc is affected, **include it** — over-selection costs an extra auditor; under-selection silently misses drift. State in your plan which docs you pulled in and why (e.g. "`timing_discipline.md` because `sim/src/timing/*.cpp` changed").
- **Comprehensive:** the audit units are every section of every doc in the `CLAUDE.md` Document registry (which includes the RTL docs, `rtl/CLAUDE.md`, and the agent and skill files), except the rows the registry marks as shelved-target records and the Quartus-specific body of `quartus_synthesis_worker.md`: those are not maintained and are audited only when the user asks.

Map code areas to docs using `CLAUDE.md`'s registry/trigger table. As a rule of thumb for this repo:

| Code area changed | Docs to audit |
|---|---|
| `sim/src/**`, `sim/include/**` (any) | `perf_sim_arch.md` (file-level), `gpu_architectural_spec.md` (behavior) |
| `sim/src/timing/**`, timing accessors | `timing_discipline.md`, `cpp_coding_standard.md` (accessor naming), `perf_sim_arch.md` |
| `sim/src/functional/**`, decoder, ISA | `gpu_architectural_spec.md` §2/§4/§7/§8 |
| `sim/src/timing/cache*`, mshr, coalescing, memory | `gpu_architectural_spec.md` §5, `perf_sim_arch.md` |
| trace / counters / `Stats` / CLI flags | `trace_and_perf_counters.md`, `README.md` |
| `runner/**`, new flags, new modes | `perf_sim_arch.md`, `README.md`, `resources/onboarding.md` |
| new/removed top-level dir, new tool | `AGENTS.md`, `README.md`, `resources/onboarding.md` |
| `sim/tests/**`, `tests/**` | `perf_sim_arch.md` (Tests table) |
| `rtl/**` (any file added/removed/renamed/re-scoped, `.f` lists, `rtl/CMakeLists.txt`) | `rtl_arch.md`, `rtl/CLAUDE.md` (layout, ladder, tiers) |
| `rtl/core/**` behavior or interfaces | `gpu_architectural_spec.md` (the section the unit implements — check its sim-only / RTL-only disclaimers), `timing_discipline.md` |
| `rtl/prim/**` | `rtl/synth/vivado/README.md` (the Xilinx census), `rtl_arch.md`, `rtl_coding_standard.md` (wrapper conventions) |
| `rtl/synth/probes/*/*.sv` (probe tops the Vivado probes read) | `rtl/synth/vivado/README.md` |
| the rest of `rtl/synth/probes/**`, `tools/quartus_compare.py` (the shelved Quartus flow: audit only when the user asks) | `quartus_synthesis_worker.md`, `rtl/synth/probes/README.md`, the `quartus-fit` skill |
| `rtl/synth/vivado/**` | `vivado_synthesis_worker.md`, `rtl/synth/vivado/README.md`, the `vivado-fit` skill |
| `rtl/cl/**`, the `hbm_f2` backend, multi-SM sim | `aws_f2_target.md`, `rtl/cl/cl_gpu_soc/README.md`, the `f2-build` skill, spec §5.6 / §9.3 |
| `kernel_cc/**`, `tests/*_cc/**`, toolchain passes in `tools/` | `kernel_cc_programming_model.md`, `README.md` (bench list) |
| any measured number, verdict or status claim touched | `resources/project_status.md`, `UNTESTED.md` |
| `.claude/agents/**`, `.claude/skills/**`, scripts or flags they cite | the agent/skill files themselves, `AGENTS.md` agent table |

### 2. Partition into audit units

Size each unit so one auditor can read the doc section **and** its code scope in a single context without skimming. Heuristics:

- One top-level doc section (e.g. spec §5) is usually one unit. Split a large section (the spec's §5 Memory or §6 Host Interface) into two if it spans many code files.
- A whole small doc (`cpp_coding_standard.md`, `onboarding.md`) is one unit.
- For a big reference like `perf_sim_arch.md`, split along its own structure (Core/Foundation, Timing Model pt 1, Timing Model pt 2, Tests/Flow) — that split has worked well.
- Aim for ~8–25 audit units for a comprehensive sweep; a targeted scan is usually 1–5.

### 3. Dispatch auditors (in parallel)

Spawn one `doc-auditor` per unit, in parallel where independent. Give each:
- the exact doc + section range,
- the explicit list of code files/dirs that section describes,
- (re-validation only) the prior findings file to check against.

**Model choice:** the auditor runs on `opus` (pinned in `doc-auditor.md` frontmatter) for every unit. A prior hand-run found a cheaper model missed documented carve-outs that a stronger model caught, so coverage is prioritized over cost here — do not downgrade per-unit. (If a future run is large enough that opus cost is a concern, override to `sonnet` on the Agent call only for low-stakes units — file-level reference checks — and keep opus for anything semantic.)

Do not dispatch more than ~10–12 auditors concurrently; queue the rest.

### 4. Synthesize

Collect every auditor's report and:
- **Dedupe** findings that multiple auditors raised (cross-cutting issues — e.g. an accessor rename — surface in several sections). Keep one canonical entry noting all sections that flagged it.
- **Re-sort** by severity, then by doc.
- **Sanity-check high-severity findings** yourself before promoting them — read the cited `file:line`. An auditor occasionally over-rates; the synthesis pass is where you correct that. Likewise, if a "no spec update needed" comes back, verify it against the trigger table.

### 5. Write findings

Write to `audit_findings/` (create if absent):
- `audit_findings/README.md` — methodology, the audit units, a consolidated severity-tagged summary table, and a cross-cutting "highest-impact" section.
- `audit_findings/<unit>.md` — one file per audit unit with that auditor's full findings.

**Comprehensive mode — wipe first.** A full sweep regenerates the entire findings set, so clear `audit_findings/` before writing the fresh output: delete the directory's contents (or the directory itself) and recreate it, then write. This guarantees a comprehensive run leaves nothing behind from a prior run — no orphaned `<unit>.md` for a doc or section that's no longer audited, no stale README. Do the wipe at the start of this step, after the auditors have returned, so an aborted dispatch doesn't destroy the previous findings before new ones exist.

**Targeted mode — do not wipe.** A targeted scan covers only the 1–5 units whose code changed; wiping would discard findings for every doc it didn't re-audit (including a prior comprehensive sweep). Overwrite just the `<unit>.md` files this run produced, and *update* (not replace) `audit_findings/README.md` so its summary reflects both the refreshed units and the still-valid prior ones. Note in your report which units were refreshed versus carried over. (Prior findings handed to a re-validation run per §3 also live here — another reason targeted runs leave the directory intact.)

This matches the existing `audit_findings/` layout.

### 6. Report and offer next step

Summarize to the user: counts by severity, the highest-impact items, and what's well-aligned. Then offer to either (a) draft resolutions (doc edits, or the rare code fix), or (b) stop at the report. **Do not edit docs as part of the audit** — finding and fixing are separate passes, and the user decides whether to proceed.

## Boundaries

- Auditors are **read-only**. All file writes (findings, and any later resolutions) are the orchestrator's.
- The audit **reports**; it does not fix. Resolutions are a separate, user-approved pass that follows the `CLAUDE.md` Documentation Sync rules.
- Keep the deterministic surface to the git one-liners above. Resist encoding the change→doc mapping into a script; that mapping is judgment and belongs to the model reading the diff.

## Not in scope (deferred)

CI gating, git hooks, and machine-readable (`findings.json`) output are intentionally **not** part of this skill. If unattended or very wide enforcement is ever wanted, the natural graduation is a Workflow tool script (it requires the user's explicit opt-in to multi-agent orchestration) that encodes this same partition→dispatch→synthesize shape with schema'd outputs — this skill is the spec it would implement. Until then, this is an on-demand, human-in-the-loop capability.
