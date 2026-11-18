# RTL Coding Standard

Style conventions for all SystemVerilog under `/rtl/`. This document is the
style-level companion to the tree contract in
[/rtl/CLAUDE.md](/rtl/CLAUDE.md) — the contract holds the load-bearing rules
(primitive-wrapper discipline, synthesizable subset, validation tiers, the
bring-up ladder); this document holds the conventions that make every module
in the tree read the same way. Where the two overlap, the contract wins.

Formatting and naming philosophy deliberately track the C++ standard
([/resources/cpp_coding_standard.md](/resources/cpp_coding_standard.md)):
one house style, two languages. The cross-stage signaling discipline in
[/resources/timing_discipline.md](/resources/timing_discipline.md) maps
one-to-one onto the port conventions here — the sim's `current_*()` accessor
is RTL's `*_q` port; the sim's `next_*()` backward control accessor is RTL's
combinational stall/redirect wire.

---

## The `rtl/common/` reuse rule

`rtl/common/` is the library of generic synthesizable building blocks —
FIFOs, skid buffers (`skid_reg`), round-robin arbiters and pointers (`rr_ptr`),
synchronizers, pipeline delay lines, counters (`wrap_counter`).
**Reinventing one of these inline is a review-blocking defect**, and the
rule has two halves:

1. **If a common module exists, use it.** Before writing any generic
   sequential or handshake idiom, check `rtl/common/`. A private copy of an
   existing idiom — even a "simpler" one — is forbidden. If the existing
   module almost fits, parameterize it; if the parameterization would
   contort it, discuss before forking.
2. **If it *ought* to exist, create it there first.** The test is: would an
   unrelated unit plausibly instantiate this? A FIFO, an arbiter, a
   two-flop synchronizer — yes: it goes in `rtl/common/` with its own
   testbench, then the unit instantiates it. A warp-scoreboard-specific
   structure — no: it lives with its unit in `rtl/core/`.

Boundaries with the neighboring directories:

- **`rtl/common/` is pure logic.** No inferred RAM, ROM, or wide multiply —
  those live only in `rtl/prim/` (contract rule 2). A common FIFO is
  flop-based at small depths; when a depth×width warrants block RAM (or
  would silently infer MLABs), the FIFO takes its storage as an
  `rtl/prim/` wrapper instance, selected by parameter.
- **`rtl/common/` is project-agnostic.** A common module's port list speaks
  in widths and depths, never in warps, tiles, or opcodes. Anything that
  imports a spec concept belongs in `rtl/core/`.

Common modules climb the same bring-up ladder as everything else. Their
L2/L3 reference is their own documented contract (like `rtl/prim/`
wrappers), not a timing-model stage — a generic FIFO has no sim counterpart;
its directed TB and SVA properties are authored against its stated
semantics.

---

## Naming

| Element | Convention | Examples |
|---------|-----------|----------|
| Modules / files | snake_case, filename = module name (contract rule 3) | `warp_scheduler.sv`, `fifo_sync.sv` |
| Parameters / localparams | UPPER_SNAKE_CASE | `WIDTH`, `DEPTH`, `NUM_WARPS` |
| Signals / ports | snake_case | `line_addr`, `dest_reg` |
| Registered signals (flop outputs) | `_q` suffix | `state_q`, `count_q`, `out_valid_q` |
| Next-state companion of a register | `_d` suffix | `state_d`, `count_d` |
| Active-low signals | `_n` suffix (expected: resets only) | `rst_n` |
| Handshake / control | `_valid`, `_ready`, `_stall`, `_en` | `in_valid_q`, `out_stall`, `count_en` |
| Enum types | snake_case + `_e`; values UPPER_SNAKE_CASE with a short prefix | `sched_state_e`, `SCHED_IDLE` |
| Typedef'd structs | snake_case + `_t` | `dispatch_bundle_t` |
| Packages | snake_case + `_pkg` | `gpu_core_pkg` |
| Instances | `u_<role>` (role over module name when they differ) | `u_issue_fifo`, `u_operand_collect` |
| Generate blocks | `g_<name>` (always labeled) | `g_lanes`, `g_bank` |
| Clocks | `clk` (qualified only if a second domain ever appears) | `clk` |
| Resets | `rst_n` | `rst_n` |

The `_q` suffix is mandatory on **every** signal assigned in an `always_ff`
block (outside `rtl/prim/` wrapper internals). This is the greppability
guarantee: the tree's state elements are enumerable by suffix, and a
registered output port carries its edge classification in its name (see
§ Cross-module interfaces). `_d` is used when the next-state value exists as
a distinct combinational signal (the FSM pattern); simple registers that
compute their next value inline in the `always_ff` need no `_d` twin.

---

## The registered process idiom

One canonical form for all state, tree-wide:

```systemverilog
always_ff @(posedge clk) begin
    if (!rst_n) begin
        state_q <= SCHED_IDLE;
        count_q <= '0;
    end else begin
        state_q <= state_d;
        if (count_en) begin
            count_q <= count_q + 5'd1;
        end
    end
end
```

- **`always_ff @(posedge clk)` only.** No `always @`, no negedge logic, no
  latches.
- **Synchronous, active-low reset (`rst_n`), reset branch first.** Reset is
  checked inside the clocked block (`if (!rst_n)`), never in the
  sensitivity list. Active-high or asynchronous reset is permitted only
  where a specific primitive or interface makes it critical, with a
  justification comment at the `always_ff` block — expect this to be rare.
- **One `always_ff` per logical state cluster.** State that updates together
  under one set of conditions (an FSM's registers, a stage's output
  bundle) belongs in one block, so the shared control is written once. Do
  not scatter one-register-per-block, and do not merge unrelated state into
  a grab-bag block.
- **A signal is assigned from exactly one `always_ff` block.**

### No-reset state

Resetting wide datapath registers costs fanout and packing on Cyclone V and
is often unnecessary. Contract rule 5 (every state element has an explicit
reset or a documented power-up value) is satisfied for datapath state by the
**qualified-by-valid pattern**: the datapath register carries no reset, and
a `// no-reset:` tag on its block names the reset-qualified control signal
that gates every consumer.

```systemverilog
// no-reset: out_data_q is only consumed when out_valid_q (reset) is set.
always_ff @(posedge clk) begin
    if (in_valid_q && !out_stall) begin
        out_data_q <= in_data_q;
    end
end
```

The tag is mandatory — an `always_ff` with neither a reset branch nor a
`// no-reset:` justification is a style violation, and the justification
must name the qualifying control signal, not just assert safety. State
whose power-up value is architecturally meaningful (rather than
qualified-out) belongs in an `rtl/prim/` wrapper, where power-up semantics
are a documented artifact.

### No flop macros

The tree deliberately does **not** define `` `FLOP ``-style declaration
macros. The enforcement and greppability a macro would buy are provided by
the `_q` suffix rule and the style lint instead, keeping source text
standard SystemVerilog: tool diagnostics (Verilator lint, Quartus synthesis
and STA reports) point at real lines, per-register synthesis attributes and
SVA binds stay natural, and multi-register FSM blocks stay together instead
of fragmenting into per-signal macro instantiations. More generally,
**preprocessor macros are forbidden in synthesizable code** — parameters
and packages express everything the design needs. (`` `ifdef `` guards for
tool workarounds require a comment naming the tool and version.)

---

## Combinational logic

- **`always_comb` only** for procedural combinational logic; simple
  single-expression signals use `assign`.
- **Default assignments first.** Every signal an `always_comb` block drives
  is assigned an unconditional default at the top of the block, before any
  conditional logic. This is the latch-prevention discipline — Verilator's
  `LATCH` warning is a hard error, but the defaults are the readable
  guarantee.
- **Every `case` has a `default` arm.** Correctness never relies on
  `unique` / `priority` pragmas; they may be added as checks, never as the
  thing preventing a latch.
- A signal is driven from exactly one `always_comb` block or `assign`.
- No combinational feedback, obviously; Verilator's `UNOPTFLAT` is treated
  as a design smell to fix, not to waiver.

```systemverilog
always_comb begin
    state_d    = state_q;      // defaults first
    grant_oh   = '0;
    case (state_q)
        SCHED_IDLE:   if (req_valid_q) state_d = SCHED_ARB;
        SCHED_ARB:    begin grant_oh = pick_oh; state_d = SCHED_IDLE; end
        default:      state_d = SCHED_IDLE;
    endcase
end
```

---

## Types and widths

- **`logic` everywhere.** No `wire`/`reg` split, no `bit` (2-state types
  hide X-propagation bugs the X policy is designed to surface), no `int` /
  `integer` in synthesizable signal declarations. `int unsigned` is fine
  for parameters, localparams, and `for`/`generate` loop variables.
- **Explicit widths on every literal** in expressions (`5'd1`, not `1`),
  with `'0` / `'1` for fill. Width truncation and expansion warnings are
  errors — make every width change explicit with a part-select or cast.
- **Signed datapaths declare signedness** (`logic signed [7:0]`) rather
  than sprinkling `$signed()` casts. Mixing signed and unsigned operands in
  one expression is forbidden — cast at the boundary, once, visibly. (The
  INT8×INT8→INT32 MAC path makes this rule load-bearing: one silently
  unsigned operand zero-extends and corrupts the accumulate.)
- **FSM states are typed enums** (`typedef enum logic [1:0] {...}
  sched_state_e;`), never bare localparam encodings.
- **Shared types, widths, and encodings live in packages** (`*_pkg.sv`),
  mirroring the sim's config parameters by name where a counterpart exists
  (`NUM_WARPS` here is `num_warps` there). No magic numbers: any width that
  appears twice is a parameter or package localparam. Package and import
  mechanics are governed by § Packages, imports, and compilation units.
- **No X literals in synthesizable code** — no `'x` default assignments,
  no X-based don't-cares (contract rule 5: no logic may depend on X).

---

## Packages, imports, and compilation units

The tree is consumed by deliberately many frontends — Verilator (lint,
sim), Vivado (synthesis, the gate), Yosys/SymbiYosys (formal),
text-level tooling (the style lint, future extractors), and Quartus Prime
for the shelved Cyclone V flow (the weakest SystemVerilog frontend of the
set, and the origin of several rules below, which stay in force). Every rule in this
section exists to keep one source tree legal for the *intersection* of
those tools, with no per-tool forks.

### Declarations

- **Every declaration lives in a module or a package.** Nothing at
  `$unit` / compilation-unit scope — global-scope declarations make
  elaboration depend on file order and differ across single-unit and
  per-file-unit tools.
- **No `` `include `` in synthesizable code.** Shared declarations travel
  in packages, never by textual inclusion (the companion of the macro
  ban). `` `include `` is a testbench-only convenience.
- **No compilation-unit directives**: no `` `default_nettype `` (it leaks
  across file boundaries in single-unit tools, so behavior would depend
  on compile order; Verilator's `IMPLICIT` warning is the guard against
  undeclared nets) and no `` `timescale `` in synthesizable files
  (simulation timescale is a harness setting, not a source property).

### Packages

- Filename = package name, `_pkg` suffix, one package per file — same
  rule as modules.
- Granularity: one root `gpu_pkg` for tree-wide widths and encodings;
  one package per cluster for cluster-local types (`sched_pkg`,
  `tensor_pkg`). Constants inside packages are written `localparam`
  explicitly.
- **The package layer is a forest, not a graph: a package may not
  reference another package at all.** (Empirically revised 2026-08-01: the
  yosys default frontend rejects a qualified `other_pkg::NAME` inside a
  *package body* — "Identifier `\other_pkg::NAME' is implicitly declared
  outside of a module" — while accepting the identical reference inside a
  *module* body or port list. Wildcard import, the only other way to write
  it, is out of the subset entirely and would silently re-export names
  besides.) A constant two packages both need is therefore either hoisted
  into one package both consumers reference, or restated in each with a
  header note naming the other home, the shared source of truth in the
  spec, and the merge point. Restatement is a drift risk taken
  deliberately, never a default: prefer hoisting, and put a mechanical
  equality check in a module that sees both packages.

### Imports

**No `import` statement in synthesizable code — reference packages fully
qualified.** (Empirically revised 2026-07-29: the yosys default frontend
rejects *every* import form — header-position and body alike — so no
import syntax is in the frontend-intersection subset. The original rule
here mandated header imports; the subset check refuted it on day one.)

```systemverilog
module tensor_pe (
    input  logic                                       clk,
    input  logic                                       rst_n,
    input  logic signed [tensor_pkg::TENSOR_ACT_W-1:0] act_in,
    ...
);

    // Body alias: qualify once, use the short name thereafter.
    localparam int ACT_W = tensor_pkg::TENSOR_ACT_W;
```

- **Port and parameter declarations** use fully-qualified references
  (`tensor_pkg::TENSOR_ACT_W`) — verified accepted by all three
  frontends.
- **Module bodies alias** the constants they use repeatedly via
  `localparam` right below the port list — qualified provenance once,
  short names everywhere else.
- **`rtl/tb/` and `rtl/formal/` files may use `import`** — they are
  consumed only by Verilator (and, later, the yosys `slang` plugin
  frontend, which parses full SystemVerilog), never by the default
  frontend or Quartus.

### Port-legal types

Cross-frontend compatibility is won or lost at the port list:

- **No SystemVerilog interfaces or modports.** Ports are plain `logic`
  vectors, packed structs, and enums. Interfaces are the single biggest
  frontend liability (Quartus Standard and Yosys both handle them
  poorly), and the timing-discipline port conventions already give the
  grouping an interface would.
- **Packed types only in ports** — no unpacked structs or unpacked
  arrays as ports.
- **No hierarchical references** (`u_top.u_x.sig`) in synthesizable
  code. Testbenches and `bind`-attached SVA may use them.

### One canonical file list

Compile order (packages first, then `prim` → `common` → `core`) and tree
membership have a **single source of truth**: a plain `.f`-style file list
per target under `rtl/`. The Verilator command line, the Quartus project
Tcl, and the SymbiYosys `[files]` sections are all generated from it
**(planned generator; until it lands, keep the lists textually identical
by hand and say so in the commit)**. The `rtl_filelists` CTest
(`tools/gen_rtl_filelists.py --check`) checks each list's membership against
its top's closure and its order against package use. Hand-maintained parallel file lists
are how one tool's view of the design silently diverges from another's.

### The subset is pinned empirically

What the intersection of frontends accepts is a fact, not folklore: a
construct all frontends accept is in the subset; one any frontend rejects
is out, whatever the LRM says. Tier 1 therefore carries a cheap parse
smoke through the weakest *local* frontend — `yosys -q -p 'read_verilog
-sv …'` over each canonical file list, registered as the
`rtl_yosys_smoke_<unit>` CTests by `add_rtl_unit` — alongside the
Verilator lint gate and the slang-tidy gate (`rtl_slang_<unit>`, § Enforcement),
so a formal-frontend incompatibility surfaces at
commit time, not months later when the first SymbiYosys run happens.
Vivado synthesis on the remote worker is the tier-2
check for the synthesis frontend. Findings to date: statement-position
attributes, **all import forms** (see § Imports), bare genvar for-loops
(**Quartus Lite requires explicit `generate`/`endgenerate` regions**),
**inline genvar declarations in the loop header** (`for (genvar i = …)` —
Quartus Lite error 10170 treats `genvar` there as a misplaced keyword;
declare `genvar i;` before the `generate` region, P20 finding),
and apostrophe casts in expression/datapath positions (`N'(…)`,
`signed'(…)` — use `$signed()`/`$unsigned()` and replication-concat
sign-extension there) are out, as is a
**package-to-package reference** (`pkg::name` inside another package's body
— see § Packages); `pkg::name` references from a module, packages, packed
structs with vector fields, and unpacked internal arrays are in.
**Apostrophe size casts in CONSTANT contexts — localparam initializers —
are permitted**: they pass both frontends (fit-confirmed by the divide
unit's P39 harvest) and Verilator `-Wall` makes width-explicit localparams
impossible without them (an uncast literal is implicit 32-bit and trips
WIDTHTRUNC); keep them out of every non-constant position.
**A struct-member select of an array element (`array[idx].field`, packed
or unpacked) is out**: the yosys default frontend does not resolve it and
**silently invents an implicitly-declared net** instead of erroring — a
wrong-netlist hazard, not a syntax error. Slice the element into a scalar
struct variable per generate block, or select from a flat vector, and let
the member select apply only to scalar struct names. The OSS CAD
Suite also ships the yosys `slang` plugin (a full SystemVerilog
frontend) — the escape hatch for `rtl/formal/` files, not a license to
widen the synthesizable subset.

---

## Cross-module interfaces

Module boundaries mirror the sim's stage boundaries (contract rule 4), and
ports carry their `timing_discipline.md` classification in their names:

- **REGISTERED forward** — forward data leaves a module as `*_q` ports:
  flop outputs, stable for the full cycle, consumed by the downstream
  module next edge. The sim's `current_*()` accessor. A registered output
  port keeps its `_q` suffix precisely so the classification is visible in
  the port list.
- **COMBINATIONAL backward** — stall / ready / redirect control flows
  backward as unregistered wires (`out_stall`, `flush_redirect`), computed
  by the downstream module same-cycle. The sim's `next_*()` accessor. Each
  such port carries a comment naming producer and consumer.
- **Combinational forward data is forbidden**, exactly as in the sim: it
  collapses pipeline depth and breaks the cycle-level A/B against the
  timing model. Before writing any new cross-module edge, sketch both the
  forward data wire and the backward control wire (root design principle 6).

Style mechanics:

- **Declare `genvar` outside the loop header.** Quartus 24.1std rejects the
  inline `for (genvar i = ...)` form that Verilator and yosys both accept —
  a three-frontend subset gap found twice at fit submission. Write
  `genvar i;` (name it distinctly from any procedural loop variable in the
  module — the shadowing warning is real) and `for (i = 0; ...)`.
- **ANSI-style port declarations**, one port per line, direction and type
  on every port. Port order: `clk`, `rst_n`, then forward inputs, forward
  outputs, backward control — grouped with comments.
- **Named port and parameter connections always**; `.*` and positional
  connections are forbidden.
- **Valid/ready polarity follows the sim's convention**: prefer `stall`
  (asserted = blocking) over `ready` for backward pressure, matching the
  asserted-= -blocking polarity rule of the C++ standard. A module exposes
  one polarity, never inverse twins.

### Canonical module skeleton

```systemverilog
module example_stage #(
    parameter int unsigned WIDTH = 32
) (
    input  logic             clk,
    input  logic             rst_n,

    // Upstream in (REGISTERED forward: producer's flop outputs)
    input  logic             in_valid_q,
    input  logic [WIDTH-1:0] in_data_q,

    // Downstream out (REGISTERED forward)
    output logic             out_valid_q,
    output logic [WIDTH-1:0] out_data_q,

    // Backward control (COMBINATIONAL: driven by downstream consumer)
    input  logic             out_stall
);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid_q <= 1'b0;
        end else if (!out_stall) begin
            out_valid_q <= in_valid_q;
        end
    end

    // no-reset: out_data_q is only consumed when out_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (in_valid_q && !out_stall) begin
            out_data_q <= in_data_q;
        end
    end

endmodule
```

---

## Clocking and reset distribution

- **Single clock domain** (`clk`, 250 MHz on the F2 shell clock) for the SM. Any future
  domain crossing (host interface, external memory) goes through
  synchronizer / async-FIFO modules from `rtl/common/` — never an ad-hoc
  two-flop inline.
- **No gated or derived clocks.** Rate control is always a clock enable
  into the canonical idiom's `if (en)` slot — the FPGA fabric gives the CE
  pin for free, and gated clocks wreck STA.
- `rst_n` is distributed as an ordinary synchronous signal; any needed
  reset synchronizer at the top level is an `rtl/common/` module.

---

## Assertions and testbench boundaries

- **Synthesizable sources stay clean.** SVA property files live in
  `rtl/formal/` and attach via `bind`; testbench-only constructs (delays,
  `initial`, string handling) stay in `rtl/tb/`. This keeps the
  Verilator-lint and Quartus views of `rtl/core/`/`rtl/common/`/`rtl/prim/`
  identical, with no `` `ifdef SIMULATION `` forks of the logic.
- Immediate assertions inside synthesizable modules are not used; a
  property worth checking is worth a named SVA in the unit's `rtl/formal/`
  file where SymbiYosys can also reach it.

---

## Formatting

- **Indentation: 4 spaces, no tabs** — matching the C++ standard. `begin`
  on the same line as its statement; `end` on its own line.
- **Line length:** aim for 100 characters, ~120 acceptable to avoid
  awkward breaks.
- **`begin`/`end` on every multi-line conditional body**; single-line
  bodies may omit them only when the whole statement fits on one line.
- **One module per file, filename = module name** (contract rule 3).
- **Comments:** `//` only; the rules and budgets are § Comments below.
- Blank lines separate port groups, logical sections within a block, and
  processes.

---

## Comments

The C++ standard's § Comments applies in full
(`resources/cpp_coding_standard.md`). On top of it:

- **File header budget: 60 lines for a unit or cluster, 30 for a package and
  for anything under `rtl/common/` or `rtl/prim/`.** The header holds a
  one-sentence purpose; the governing spec sections; the sim stage the unit
  mirrors, or "no sim counterpart"; one line per port group (REGISTERED or
  COMBINATIONAL, and who owes what); parameter limits that are not obvious;
  a numbered list of the unit's invariants, one line each; and
  `Design note: resources/rtl_units/<unit>.md` when one exists. Nothing
  else.
- **A rank banner is one line:** the stage name and its cycle offset.
- **Design notes.** A unit whose correctness rests on an argument that does
  not fit those budgets has one note, `resources/rtl_units/<unit>.md`, of at
  most 200 lines in four sections: Contract, Schedule, Invariants (each with
  what checks it), Why this shape. A note is present tense and carries no
  history and no measurements. Most units need none.
- **Vendor rationale is one device-neutral line beside the attribute it
  explains.** Figures for a part that is not the target do not appear in
  live RTL.
- **Tool-read comments** keep their form and position: `// no-reset: <why>`,
  `// verilator lint_off <ID>` and `lint_on`, synthesis pragmas.

---

## Enforcement

- `verilator --lint-only -Wall` clean is the per-commit gate (contract
  rule 3 / tier 1); warnings are errors, waivers (`verilator_config` /
  inline `lint_off`) require a comment justifying each one.
- The style lint `tools/lint_rtl_style.py` checks three rules: `q-suffix`
  (a nonblocking target in an `always_ff` block under `rtl/core/` or
  `rtl/common/` ends in `_q`, § Naming), `no-reset` (every `always_ff`
  block there opens with a reset branch or carries a `// no-reset:` tag,
  § No-reset state) and `macro` (no directive but the `ifdef` family and
  no macro use under `rtl/core/`, `rtl/common/` and `rtl/prim/`, and every
  `ifdef`/`ifndef` commented, § No flop macros). It is registered as the
  `rtl_style_lint` CTest (label `lint`) in report mode (`--report-only`):
  it prints its findings and does not fail.
- slang-tidy runs per canonical file list as the `rtl_slang_<unit>` CTests
  (`add_rtl_unit` in `rtl/cmake/RtlGates.cmake`, label `rtl_l0`), failing on
  any warning. Its check set, written to `build/rtl/slang-tidy.cfg`, covers
  no `always @`, named-connection instantiation (no `.*`, no implicit
  `.name`), the `u_` instance prefix, ANSI port declarations, blocking and
  nonblocking assignment by block kind, latches, and registers with no reset
  branch (`rst_n`, active low); slang's own elaboration rejects a variable
  driven from two procedural blocks. `RTL_SLANG_SKIP` excludes the tops that
  reach `warp_scheduler` (its `pk_q` fails the no-reset check), and
  parameter-override variants carry no slang test. Sync active-low reset
  polarity is enforced by review.
- The multi-frontend parse smoke (`yosys -q -p 'read_verilog -sv …'` per
  canonical file list, § The subset is pinned empirically) runs in tier 1
  beside the Verilator gate, registered as the `rtl_yosys_smoke_<unit>`
  CTests by `add_rtl_unit`.
